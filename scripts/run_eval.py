#!/usr/bin/env python3
"""Score replayed notes with the LLM judge and write a report.

    export MEDMEMORY_JUDGE_API_KEY=...
    python3 scripts/run_eval.py \
        --cases data/eval/aci_test1 data/eval/aci_test1_corr \
        --runs results/scribe/<run_id> \
        --judge openai --judge-base-url https://<pod>-8000.proxy.runpod.net/v1 \
        --judge-model openai/gpt-oss-120b

Offline check of the pipeline (labels are meaningless):
    python3 scripts/run_eval.py --cases ... --runs ... --judge fake

Per visit (case x strategy):
- original cases:   fact recall / contradiction (reference facts), ROUGE-1/2/L
- every case:       transcript support of each note sentence (unsupported, contradicted)
- correction cases: which value the note keeps (judge) plus a string check

Writes results/eval/<eval_id>/ with manifest.json, visits/*.json, scores.jsonl,
report.json and report.md. Reference facts are cached per judge model under
results/eval/reference_facts/ and reused by later evaluations.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.datasets import load_references, load_transcript  # noqa: E402
from app.eval.judge import (  # noqa: E402
    CORRECTION_LABELS, RECALL_LABELS, SUPPORT_LABELS, Judge, fake_judge_responder, render_note,
)
from app.eval.metrics import (  # noqa: E402
    bootstrap_ci, correction_heuristic, label_rates, mean, rouge_scores,
)
from app.scribe.episodic import render_segment_line  # noqa: E402
from app.scribe.llm import FakeLLM, OpenAICompatibleClient  # noqa: E402

SYSTEM_KEYS = ("note_ready_ms", "tick_wall_ms_p95", "draft_lag_s_p50", "kept_up_ratio",
               "llm_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "failed_ticks")
QUALITY_KEYS = ("fact_recall", "fact_contradiction", "unsupported_rate", "transcript_contradiction",
                "rouge1", "rouge2", "rougeL", "correction_ok", "correction_original_kept")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


class CaseIndex:
    """Reference and transcript for every case in the given case sets."""

    def __init__(self, roots: list[Path]) -> None:
        self.references: dict[str, dict[str, Any]] = {}
        self.transcripts: dict[str, Path] = {}
        self.sets: dict[str, str] = {}
        for root in roots:
            for case_id, reference in load_references(root).items():
                self.references[case_id] = reference
                self.transcripts[case_id] = root / "transcripts" / f"{case_id}.json"
                self.sets[case_id] = root.name

    def transcript_text(self, case_id: str) -> str:
        transcript = load_transcript(self.transcripts[case_id])
        return "\n".join(render_segment_line(segment) for segment in transcript.segments)


def reference_facts(judge: Judge, cache_dir: Path, case_id: str, note: str) -> dict[str, Any]:
    path = cache_dir / f"{case_id}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("reference_note") == note:
            return cached
    result = judge.reference_facts(note)
    value = {"case_id": case_id, "reference_note": note, "facts": result.value,
             "call": result.call, "error": result.error}
    if not result.error:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2))
    return value


def evaluate_visit(judge: Judge, cases: CaseIndex, facts_cache: Path, visit: dict[str, Any]) -> dict[str, Any]:
    case_id, strategy = visit["case_id"], visit["strategy"]
    reference = cases.references[case_id]
    note = visit.get("final_note") or {}
    out: dict[str, Any] = {"case_id": case_id, "strategy": strategy, "set": cases.sets[case_id],
                           "dataset": reference["dataset"], "errors": []}
    scores: dict[str, Any] = {}

    correction = reference.get("correction")
    if correction is None:
        facts = reference_facts(judge, facts_cache, case_id, reference["reference_note"])
        if facts["error"]:
            out["errors"].append(f"facts: {facts['error']}")
        else:
            recall = judge.recall(note, facts["facts"])
            out["recall"] = recall.value
            if recall.error:
                out["errors"].append(f"recall: {recall.error}")
            rates = label_rates(recall.value or [], RECALL_LABELS)
            grounding = Counter(row.get("grounding") for row in recall.value or [])
            rates["grounding"] = {k: v for k, v in grounding.items() if k}
            out["recall_counts"] = rates
            scores["fact_recall"] = rates["supported_rate"]
            scores["fact_contradiction"] = rates["contradicted_rate"]
        scores.update(rouge_scores(reference["reference_note"], render_note(note)))
    else:
        judged = judge.correction(note, correction)
        out["correction"] = {"spec": correction, "judge": judged.value,
                             "heuristic": correction_heuristic(note, correction)}
        if judged.error:
            out["errors"].append(f"correction: {judged.error}")
        else:
            scores["correction_ok"] = 1.0 if judged.value["label"] == "corrected" else 0.0
            scores["correction_original_kept"] = (
                1.0 if judged.value["label"] in ("original", "both") else 0.0
            )
            scores["correction_label"] = judged.value["label"]

    support = judge.support(note, cases.transcript_text(case_id))
    out["support"] = support.value
    if support.error:
        out["errors"].append(f"support: {support.error}")
    rates = label_rates(support.value or [], SUPPORT_LABELS)
    out["support_counts"] = rates
    scores["unsupported_rate"] = rates["unsupported_rate"]
    scores["transcript_contradiction"] = rates["contradicted_rate"]
    scores["sentences"] = rates["items"]

    summary = visit.get("summary", {})
    out["scores"] = scores
    out["system"] = {key: summary.get(key) for key in SYSTEM_KEYS}
    return out


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["set"], row["strategy"])].append(row)
    table = []
    for (case_set, strategy), items in sorted(groups.items()):
        entry: dict[str, Any] = {"set": case_set, "strategy": strategy, "visits": len(items),
                                 "visits_with_errors": sum(bool(item["errors"]) for item in items)}
        for key in QUALITY_KEYS:
            values = [item["scores"][key] for item in items if item["scores"].get(key) is not None]
            if values:
                entry[key] = mean(values)
                entry[f"{key}_ci95"] = bootstrap_ci(values)
        labels = [item["scores"].get("correction_label") for item in items]
        if any(labels):
            entry["correction_labels"] = {label: labels.count(label) for label in CORRECTION_LABELS}
        for key in SYSTEM_KEYS:
            values = [item["system"][key] for item in items if item["system"].get(key) is not None]
            if values:
                entry[key] = mean([float(value) for value in values])
        table.append(entry)
    return table


def fmt(value: Any, percent: bool = False) -> str:
    if value is None:
        return "–"
    if percent:
        return f"{100 * value:.1f}%"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.2f}"


def report_markdown(table: list[dict[str, Any]], manifest: dict[str, Any]) -> str:
    lines = [f"# Evaluation {manifest['eval_id']}", "",
             f"Judge: {manifest['judge']} {manifest.get('judge_model') or ''}  ",
             f"Runs: {', '.join(manifest['runs'])}", ""]
    for case_set in sorted({row["set"] for row in table}):
        rows = [row for row in table if row["set"] == case_set]
        lines += [f"## {case_set}", ""]
        if case_set.endswith("_corr"):
            header = ["strategy", "visits", "correction ok", "original kept", "unsupported",
                      "note ready ms", "tick p95 ms"]
            body = [[r["strategy"], str(r["visits"]), fmt(r.get("correction_ok"), True),
                     fmt(r.get("correction_original_kept"), True), fmt(r.get("unsupported_rate"), True),
                     fmt(r.get("note_ready_ms")), fmt(r.get("tick_wall_ms_p95"))] for r in rows]
        else:
            header = ["strategy", "visits", "fact recall", "contradicted", "unsupported", "ROUGE-L",
                      "note ready ms", "tick p95 ms", "prompt tok", "reasoning tok"]
            body = [[r["strategy"], str(r["visits"]), fmt(r.get("fact_recall"), True),
                     fmt(r.get("fact_contradiction"), True), fmt(r.get("unsupported_rate"), True),
                     fmt(r.get("rougeL")), fmt(r.get("note_ready_ms")), fmt(r.get("tick_wall_ms_p95")),
                     fmt(r.get("prompt_tokens")), fmt(r.get("reasoning_tokens"))] for r in rows]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        lines += ["| " + " | ".join(row) + " |" for row in body]
        errors = sum(r["visits_with_errors"] for r in rows)
        if errors:
            lines.append(f"\n{errors} visit(s) had judge errors; their missing labels are excluded.")
        lines.append("")
    lines.append("Rates are means over visits. 95% bootstrap intervals are in report.json.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", type=Path, required=True, help="case set directories")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="replay run directories")
    parser.add_argument("--strategies", default="", help="comma-separated filter")
    parser.add_argument("--judge", choices=["fake", "openai"], default="fake")
    parser.add_argument("--judge-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--judge-model", default="openai/gpt-oss-120b")
    parser.add_argument("--judge-api-key-env", default="MEDMEMORY_JUDGE_API_KEY")
    parser.add_argument("--judge-reasoning-effort", default="medium")
    parser.add_argument("--judge-max-tokens", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=25, help="items per recall/support call")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="evaluate at most this many visits")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "eval")
    args = parser.parse_args()

    if args.judge == "fake":
        llm = FakeLLM(fake_judge_responder)
        model_tag = "fake"
    else:
        llm = OpenAICompatibleClient(
            base_url=args.judge_base_url, model=args.judge_model,
            api_key=os.environ.get(args.judge_api_key_env, "EMPTY"),
            reasoning_effort=args.judge_reasoning_effort, temperature=0.0,
            timeout_seconds=args.timeout, reasoning_via="param", structured_output=True,
        )
        model_tag = slug(args.judge_model)
    judge = Judge(llm, max_tokens=args.judge_max_tokens, batch_size=args.batch_size)
    cases = CaseIndex(args.cases)
    wanted = {s.strip() for s in args.strategies.split(",") if s.strip()}

    visits, skipped = [], 0
    for run in args.runs:
        for path in sorted((run / "visits").glob("*.json")):
            visit = json.loads(path.read_text())
            if wanted and visit["strategy"] not in wanted:
                continue
            if visit["case_id"] not in cases.references:
                skipped += 1
                continue
            visits.append(visit)
    if args.limit:
        visits = visits[: args.limit]
    if not visits:
        parser.error("no replayed visit matches the given case sets")

    eval_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_root / eval_id
    (out_dir / "visits").mkdir(parents=True, exist_ok=True)
    facts_cache = args.output_root / "reference_facts" / model_tag
    manifest = {
        "eval_id": eval_id, "started_at": datetime.now(timezone.utc).isoformat(),
        "judge": args.judge, "judge_model": args.judge_model if args.judge == "openai" else None,
        "judge_reasoning_effort": args.judge_reasoning_effort if args.judge == "openai" else None,
        "cases": [str(path) for path in args.cases], "runs": [str(path) for path in args.runs],
        "visits": len(visits), "visits_without_reference": skipped, "batch_size": args.batch_size,
        "strategies": sorted(wanted) or None, "status": "running",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Reference facts first, once per case, so parallel visits do not extract twice.
    needed = sorted({v["case_id"] for v in visits if cases.references[v["case_id"]].get("correction") is None})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda cid: reference_facts(judge, facts_cache, cid,
                                                  cases.references[cid]["reference_note"]), needed))

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
            (out_dir / "scores.jsonl").open("w") as scores_file:
        for result in pool.map(lambda v: evaluate_visit(judge, cases, facts_cache, v), visits):
            name = f"{result['case_id']}__{result['strategy']}.json"
            (out_dir / "visits" / name).write_text(json.dumps(result, indent=2))
            row = {key: result[key] for key in ("case_id", "strategy", "set", "dataset", "errors",
                                                "scores", "system")}
            scores_file.write(json.dumps(row) + "\n")
            rows.append(row)
            print(f"{result['case_id']:40s} {result['strategy']:10s} "
                  + " ".join(f"{k}={v}" for k, v in result["scores"].items() if k in QUALITY_KEYS)
                  + (f" errors={len(result['errors'])}" if result["errors"] else ""))

    table = aggregate(rows)
    manifest.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat())
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "report.json").write_text(json.dumps(table, indent=2))
    (out_dir / "report.md").write_text(report_markdown(table, manifest))
    print(f"Report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Real-time metrics (freshness, stability, traceability) for replay runs.

No LLM is called: everything comes from the stored drafts, summaries and
fact snapshots. Example:

  python3 scripts/realtime_metrics.py \
    --cases data/eval/aci_test1 data/eval/aci_test1_corr \
    --runs results/scribe/<run_id>

Writes results/realtime/<run_id>/rows.jsonl, report.json and report.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.eval.metrics import bootstrap_ci, mean  # noqa: E402
from app.eval.realtime import visit_metrics  # noqa: E402

STRATEGY_ORDER = ("s0_post", "s0_full", "s1_rolling", "s2_facts", "s3_agent")
COLUMNS = (
    ("draft_lag_s_p50", "draft lag p50 s", "{:.0f}"),
    ("segments_never_in_draft_share", "never in draft", "{:.1%}"),
    ("sentence_churn", "sentence churn", "{:.1%}"),
    ("text_change", "text change", "{:.1%}"),
    ("segments_dropped_share", "dropped segments", "{:.1%}"),
    ("cited_sentence_share", "cited sentences", "{:.1%}"),
    ("wrong_speaker_citation_share", "wrong-speaker cites", "{:.1%}"),
    ("unresolved_citation_share", "unresolved cites", "{:.1%}"),
    ("transcript_coverage", "transcript cited", "{:.1%}"),
    ("superseded_facts", "superseded facts", "{:.1f}"),
)


def case_segments(case_dirs: list[Path]) -> dict[str, tuple[str, list[str]]]:
    found: dict[str, tuple[str, list[str]]] = {}
    for case_dir in case_dirs:
        for path in sorted((case_dir / "transcripts").glob("*.json")):
            data = json.loads(path.read_text())
            found[path.stem] = (case_dir.name, [s["segment_id"] for s in data["segments"]])
    return found


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["case_set"], row["strategy"])].append(row)
    table = []
    order = {name: i for i, name in enumerate(STRATEGY_ORDER)}
    for (case_set, strategy), items in sorted(
        groups.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 99), kv[0][1])
    ):
        entry: dict[str, Any] = {"case_set": case_set, "strategy": strategy, "visits": len(items)}
        for key, _, _ in COLUMNS:
            values = [r[key] for r in items if r.get(key) is not None]
            entry[key] = mean(values)
            entry[f"{key}_ci95"] = bootstrap_ci(values) if len(values) > 1 else None
        table.append(entry)
    return table


def report_markdown(table: list[dict[str, Any]], runs: list[str]) -> str:
    lines = ["# Real-time metrics", "", f"Runs: {', '.join(runs)}", ""]
    for case_set in sorted({row["case_set"] for row in table}):
        lines += [f"## {case_set}", "",
                  "| strategy | visits | " + " | ".join(label for _, label, _ in COLUMNS) + " |",
                  "|---|---|" + "---|" * len(COLUMNS)]
        for row in table:
            if row["case_set"] != case_set:
                continue
            cells = ["–" if row[key] is None else fmt.format(row[key]) for key, _, fmt in COLUMNS]
            lines.append(f"| {row['strategy']} | {row['visits']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "Draft lag: seconds from the end of a segment until a draft containing it is ready.",
        "Sentence churn: share of a draft's sentences the next draft does not keep word for word.",
        "Text change: 1 - word-sequence similarity of consecutive drafts.",
        "Dropped segments: transcript segments some draft cited that the final note no longer cites.",
        "Cited sentences: final-note sentences with at least one citation that resolves to a transcript segment.",
        "Wrong-speaker cites name a real line number with the other speaker's prefix (d058 for p058);",
        "they resolve by line number. Unresolved cites point to no line or fact.",
        "Means over visits; 95% bootstrap intervals are in report.json.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "realtime")
    args = parser.parse_args()

    segments = case_segments(args.cases)
    rows = []
    for run in args.runs:
        for path in sorted((run / "visits").glob("*.json")):
            visit = json.loads(path.read_text())
            if visit["case_id"] not in segments:
                continue
            case_set, ids = segments[visit["case_id"]]
            row = visit_metrics(visit, ids)
            row.update(case_set=case_set, run=run.name)
            rows.append(row)
    if not rows:
        parser.error("no replayed visit matches the given case sets")

    out_dir = args.output_root / "_".join(run.name for run in args.runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    table = summarize(rows)
    (out_dir / "report.json").write_text(json.dumps(table, indent=2))
    markdown = report_markdown(table, [str(run) for run in args.runs])
    (out_dir / "report.md").write_text(markdown)
    print(markdown)
    print(f"Report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()

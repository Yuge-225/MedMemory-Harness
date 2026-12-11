#!/usr/bin/env python3
"""M4 analysis: compare strategies on every metric, and plot the S3 step sweep.

No LLM is called. Inputs are files already on disk:

  python3 scripts/m4_analysis.py \
    --eval results/eval/<main eval_id> \
    --realtime results/realtime/<main run_id>/rows.jsonl \
    --latency results/scribe/<latency run_id> \
    --sweep 4=<eval_id>:<run_id> 6=<eval_id>:<run_id> ...

Method:
* every metric is compared per visit, paired on the same cases;
* for each metric the best strategy by mean is the reference; every other
  strategy gets a paired bootstrap of its difference to it (2,000 resamples)
  and a two-sided p-value; Holm corrects across all comparisons;
* a strategy is "worse" when the Holm-adjusted p < 0.05, else "tie";
* Pareto fronts pair fact recall with each cost or real-time metric.

Writes results/analysis/m4/{comparisons.json, report.md, step_sweep.png}.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STRATEGIES = ("s0_post", "s0_full", "s1_rolling", "s2_facts", "s3_agent")
# metric -> (dimension, label, higher is better, format)
METRICS = {
    "fact_recall": ("completeness", "fact recall", True, "{:.1%}"),
    "unsupported_rate": ("faithfulness", "unsupported sentences", False, "{:.1%}"),
    "transcript_contradiction": ("faithfulness", "contradicts transcript", False, "{:.2%}"),
    "fact_contradiction": ("faithfulness", "contradicts reference", False, "{:.1%}"),
    "correction_ok": ("corrections", "correction applied", True, "{:.0%}"),
    "draft_lag_s_p50": ("real time", "draft lag p50 (s)", False, "{:.0f}"),
    "note_ready_s": ("real time", "note ready, 1 worker (s)", False, "{:.1f}"),
    "sentence_churn": ("stability", "sentence churn", False, "{:.1%}"),
    "segments_dropped_share": ("stability", "dropped segments", False, "{:.1%}"),
    "wrong_speaker_citation_share": ("traceability", "wrong-speaker citations", False, "{:.1%}"),
    "prompt_tokens": ("cost", "prompt tokens / visit", False, "{:,.0f}"),
}
# Single-draft S0-post cannot churn or drop content; leave it out of those.
NOT_FOR_POST = {"sentence_churn", "segments_dropped_share"}
PARETO_WITH = ("prompt_tokens", "note_ready_s", "sentence_churn", "segments_dropped_share",
               "unsupported_rate")


def load_values(eval_dir: Path, realtime_rows: Path, latency_run: Path) -> dict[str, dict]:
    """metric -> {(case_id, strategy): value}"""
    values: dict[str, dict] = defaultdict(dict)
    for line in (eval_dir / "scores.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["case_id"], row["strategy"])
        scores = row["scores"]
        if "fact_recall" in scores:
            for name in ("fact_recall", "unsupported_rate", "transcript_contradiction",
                         "fact_contradiction"):
                if scores.get(name) is not None:
                    values[name][key] = scores[name]
            values["prompt_tokens"][key] = row["system"]["prompt_tokens"]
        if scores.get("correction_ok") is not None:
            values["correction_ok"][key] = scores["correction_ok"]
    for line in realtime_rows.read_text().splitlines():
        row = json.loads(line)
        if row["case_id"].endswith("__corr"):
            continue
        key = (row["case_id"], row["strategy"])
        for name in ("draft_lag_s_p50", "sentence_churn", "segments_dropped_share",
                     "wrong_speaker_citation_share"):
            if row.get(name) is None:
                continue
            if name in NOT_FOR_POST and row["strategy"] == "s0_post":
                continue
            values[name][key] = row[name]
    for line in (latency_run / "summary.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("note_ready_ms") is not None:
            values["note_ready_s"][(row["case_id"], row["strategy"])] = row["note_ready_ms"] / 1000
    return values


def paired_bootstrap(diffs: list[float], rng: random.Random, samples: int = 2000):
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(samples))
    lo, hi = means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
    below = sum(m <= 0 for m in means) / samples
    above = sum(m >= 0 for m in means) / samples
    return lo, hi, min(1.0, 2 * min(below, above))


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare(values: dict[str, dict], seed: int = 0,
            metrics: dict[str, tuple] | None = None) -> dict[str, Any]:
    rng = random.Random(seed)
    result: dict[str, Any] = {}
    tests = []
    for metric, (_, _, higher, _) in (metrics or METRICS).items():
        data = values.get(metric, {})
        present = [s for s in STRATEGIES if any(k[1] == s for k in data)]
        if not present:
            continue
        means = {s: sum(v for k, v in data.items() if k[1] == s) /
                 sum(1 for k in data if k[1] == s) for s in present}
        n = {s: sum(1 for k in data if k[1] == s) for s in present}
        best = max(present, key=lambda s: means[s] if higher else -means[s])
        entry = {"means": means, "n": n, "best": best, "vs_best": {}}
        for strategy in present:
            if strategy == best:
                continue
            cases = sorted({k[0] for k in data if k[1] == strategy} & {k[0] for k in data if k[1] == best})
            diffs = [data[(c, strategy)] - data[(c, best)] for c in cases]
            lo, hi, p = paired_bootstrap(diffs, rng)
            entry["vs_best"][strategy] = {"diff": sum(diffs) / len(diffs), "ci95": [lo, hi],
                                          "p": p, "cases": len(cases)}
            tests.append((metric, strategy, p))
        result[metric] = entry
    adjusted = holm([p for _, _, p in tests])
    for (metric, strategy, _), p_adj in zip(tests, adjusted):
        cell = result[metric]["vs_best"][strategy]
        cell["p_holm"] = p_adj
        cell["tier"] = "worse" if p_adj < 0.05 else "tie"
    return result


def pareto(result: dict[str, Any], cost: str) -> list[str]:
    recall, other = result["fact_recall"]["means"], result[cost]["means"]
    points = {s: (recall[s], other[s]) for s in STRATEGIES if s in recall and s in other}
    front = []
    for s, (r, c) in points.items():
        dominated = any(r2 >= r and c2 <= c and (r2 > r or c2 < c)
                        for t, (r2, c2) in points.items() if t != s)
        if not dominated:
            front.append(s)
    return front


def sweep_rows(specs: list[str]) -> list[dict[str, Any]]:
    rows = []
    for spec in specs:
        steps, ids = spec.split("=")
        eval_id, run_id = ids.split(":")
        report = json.loads((ROOT / "results" / "eval" / eval_id / "report.json").read_text())
        s3 = [r for r in report if r["strategy"] == "s3_agent"]
        quality = next(r for r in s3 if "fact_recall" in r)
        corr = next(r for r in s3 if "correction_ok" in r)
        summary = [json.loads(line) for line in
                   (ROOT / "results" / "scribe" / run_id / "summary.jsonl").read_text().splitlines()]
        summary = [r for r in summary if r["strategy"] == "s3_agent"]
        ended: dict[str, int] = defaultdict(int)
        for r in summary:
            for reason, count in (r.get("agent_ended_by") or {}).items():
                ended[reason] += count
        rows.append({
            "max_steps": int(steps),
            "fact_recall": quality["fact_recall"], "fact_recall_ci95": quality["fact_recall_ci95"],
            "unsupported_rate": quality["unsupported_rate"],
            "correction_ok": corr["correction_ok"], "correction_ok_ci95": corr["correction_ok_ci95"],
            "prompt_tokens": sum(r["prompt_tokens"] for r in summary) / len(summary),
            "steps_mean": sum(r["agent_steps_mean"] or 0 for r in summary) / len(summary),
            "step_cap_share": ended.get("step_cap", 0) / max(1, sum(ended.values())),
        })
    return sorted(rows, key=lambda r: r["max_steps"])


def plot_sweep(rows: list[dict[str, Any]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, series = "#191919", "#666666", "#257de0"
    steps = [r["max_steps"] for r in rows]
    panels = [
        ("Fact recall", [r["fact_recall"] for r in rows],
         [r["fact_recall_ci95"] for r in rows], lambda v: f"{v:.0%}"),
        ("Correction applied (17 visits)", [r["correction_ok"] for r in rows],
         [r["correction_ok_ci95"] for r in rows], lambda v: f"{v:.0%}"),
        ("Prompt tokens per visit", [r["prompt_tokens"] / 1000 for r in rows], None,
         lambda v: f"{v:.0f}k"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=200)
    for ax, (title, ys, cis, fmt) in zip(axes, panels):
        if cis:
            ax.fill_between(steps, [c[0] for c in cis], [c[1] for c in cis],
                            color=series, alpha=0.15, linewidth=0)
        ax.plot(steps, ys, color=series, linewidth=2, marker="o", markersize=5)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_xticks(steps)
        ax.set_xlabel("S3 max steps per update", fontsize=8, color=muted)
        ax.tick_params(colors=muted, labelsize=8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, f=fmt: f(v)))
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
        if title.startswith("Prompt"):
            ax.set_ylim(0, max(ys) * 1.15)
        else:
            ax.set_ylim(0, 1)
    fig.text(0.01, 0.01, "ACI-Bench test1, gpt-oss-20b scribe, gpt-oss-120b judge. "
             "Bands: 95% bootstrap intervals. Max steps 6 ran on a different GPU (latency not shown).",
             fontsize=7, color=muted)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def report_markdown(result: dict[str, Any], fronts: dict[str, list[str]],
                    sweep: list[dict[str, Any]]) -> str:
    lines = ["# M4 analysis", "",
             "Each cell: mean, then the tier against the best strategy for that metric "
             "(**best**, = no significant difference, ↓ significantly worse; paired bootstrap, "
             "Holm-corrected across all comparisons, alpha 0.05).", "",
             "| dimension | metric | " + " | ".join(STRATEGIES) + " |",
             "|---|---|" + "---|" * len(STRATEGIES)]
    for metric, (dimension, label, _, fmt) in METRICS.items():
        entry = result[metric]
        cells = []
        for s in STRATEGIES:
            if s not in entry["means"]:
                cells.append("–")
                continue
            value = fmt.format(entry["means"][s])
            if s == entry["best"]:
                cells.append(f"**{value}** best")
            else:
                tier = entry["vs_best"][s]["tier"]
                cells.append(f"{value} {'↓' if tier == 'worse' else '='}")
        lines.append(f"| {dimension} | {label} | " + " | ".join(cells) + " |")
    counts = {s: [0, 0] for s in STRATEGIES}
    for metric, entry in result.items():
        for s in entry["means"]:
            counts[s][1] += 1
            if s == entry["best"] or entry["vs_best"][s]["tier"] == "tie":
                counts[s][0] += 1
    lines += ["", "Best or tied: " + ", ".join(f"{s} {a}/{b}" for s, (a, b) in counts.items()), "",
              "## Pareto fronts (fact recall against each metric)", ""]
    for metric, front in fronts.items():
        lines.append(f"- recall vs {METRICS[metric][1]}: {', '.join(front)}")
    lines += ["", "## S3 step sweep", "",
              "| max steps | fact recall (95% CI) | unsupported | correction (17) | prompt tokens | steps used | hit step cap |",
              "|---|---|---|---|---|---|---|"]
    for r in sweep:
        lo, hi = r["fact_recall_ci95"]
        lines.append(f"| {r['max_steps']} | {r['fact_recall']:.1%} ({lo:.0%}–{hi:.0%}) | "
                     f"{r['unsupported_rate']:.1%} | {r['correction_ok']:.0%} | "
                     f"{r['prompt_tokens'] / 1000:.0f}k | {r['steps_mean']:.1f} | {r['step_cap_share']:.0%} |")
    lines += ["", "![S3 step sweep](step_sweep.png)", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--realtime", type=Path, required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--sweep", nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis" / "m4")
    args = parser.parse_args()

    values = load_values(args.eval, args.realtime, args.latency)
    result = compare(values)
    fronts = {metric: pareto(result, metric) for metric in PARETO_WITH}
    sweep = sweep_rows(args.sweep)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparisons.json").write_text(json.dumps(
        {"comparisons": result, "pareto": fronts, "sweep": sweep}, indent=2))
    if sweep:
        plot_sweep(sweep, args.out / "step_sweep.png")
    markdown = report_markdown(result, fronts, sweep)
    (args.out / "report.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""M6 analysis: compare strategies on ACI-Bench (test1-3) and PriMock57 separately.

No LLM is called. Each --group names a data set, its evaluations and its
real-time metric rows (ids under results/eval and results/realtime):

  python3 scripts/m6_analysis.py \
    --group aci=<eval_id>+<eval_id>:<run_id>+<run_id> \
    --group pm57=<eval_id>:<run_id>

The method is the M4 one (scripts/m4_analysis.py): per-visit metrics paired on
the same cases, paired bootstrap against the best strategy, Holm correction
across all comparisons within a group, Pareto fronts against fact recall.
Latency under one worker is not re-measured in M6 (replays ran 8 visits at a
time), so "note ready" is left out; the M4 latency run covers it.

Writes results/analysis/m6/{comparisons.json, report.md, recall_by_dataset.png}.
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
sys.path.insert(0, str(ROOT / "scripts"))

from m4_analysis import METRICS, NOT_FOR_POST, STRATEGIES, compare, pareto  # noqa: E402

M6_METRICS = {k: v for k, v in METRICS.items() if k != "note_ready_s"}
PARETO_WITH = ("prompt_tokens", "draft_lag_s_p50", "sentence_churn", "segments_dropped_share",
               "unsupported_rate")
LABELS = {"s0_post": "S0-post", "s0_full": "S0", "s1_rolling": "S1",
          "s2_facts": "S2", "s3_agent": "S3"}
DATASET_NAMES = {"aci": "ACI-Bench test1-3", "pm57": "PriMock57"}


def parse_group(spec: str) -> tuple[str, list[Path], list[Path]]:
    name, ids = spec.split("=", 1)
    evals, runs = ids.split(":")
    return (name,
            [ROOT / "results" / "eval" / e for e in evals.split("+")],
            [ROOT / "results" / "realtime" / r / "rows.jsonl" for r in runs.split("+")])


def subset(case_id: str) -> str:
    """aci_test2_D2N137__corr -> aci_test2; pm57_day1_... -> pm57"""
    parts = case_id.split("_")
    return "_".join(parts[:2]) if parts[0] == "aci" else parts[0]


def load_values(evals: list[Path], realtime: list[Path]) -> dict[str, dict]:
    """metric -> {(case_id, strategy): value}; correction cases only feed correction_ok."""
    values: dict[str, dict] = defaultdict(dict)
    for eval_dir in evals:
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
    for rows in realtime:
        for line in rows.read_text().splitlines():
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
    return values


def mean_ci(values: list[float], rng: random.Random, samples: int = 2000) -> tuple[float, float, float]:
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(samples))
    return sum(values) / len(values), means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def by_subset(values: dict[str, dict], metric: str) -> dict[str, dict[str, tuple[float, int]]]:
    """subset -> strategy -> (mean, n), to check that subsets agree."""
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (case_id, strategy), value in values.get(metric, {}).items():
        groups[subset(case_id)][strategy].append(value)
    return {s: {k: (sum(v) / len(v), len(v)) for k, v in d.items()} for s, d in sorted(groups.items())}


def group_markdown(name: str, result: dict[str, Any], fronts: dict[str, list[str]],
                   subsets: dict[str, dict]) -> list[str]:
    lines = [f"## {DATASET_NAMES.get(name, name)}", "",
             "| dimension | metric | " + " | ".join(LABELS[s] for s in STRATEGIES) + " |",
             "|---|---|" + "---|" * len(STRATEGIES)]
    for metric, (dimension, label, _, fmt) in M6_METRICS.items():
        entry = result.get(metric)
        if entry is None:
            continue
        cells = []
        for s in STRATEGIES:
            if s not in entry["means"]:
                cells.append("–")
                continue
            value = fmt.format(entry["means"][s])
            if s == entry["best"]:
                cells.append(f"**{value}** best")
            else:
                cells.append(f"{value} {'↓' if entry['vs_best'][s]['tier'] == 'worse' else '='}")
        n = max(entry["n"].values())
        lines.append(f"| {dimension} | {label} (n={n}) | " + " | ".join(cells) + " |")
    counts = {s: [0, 0] for s in STRATEGIES}
    for entry in result.values():
        for s in entry["means"]:
            counts[s][1] += 1
            if s == entry["best"] or entry["vs_best"][s]["tier"] == "tie":
                counts[s][0] += 1
    lines += ["", "Best or tied: " + ", ".join(f"{LABELS[s]} {a}/{b}" for s, (a, b) in counts.items()),
              "", "Pareto fronts, fact recall against:", ""]
    for metric, front in fronts.items():
        lines.append(f"- {M6_METRICS[metric][1]}: {', '.join(LABELS[s] for s in front)}")
    if len(subsets) > 1:
        lines += ["", "Fact recall by subset (mean, visits):", "",
                  "| subset | " + " | ".join(LABELS[s] for s in STRATEGIES) + " |",
                  "|---|" + "---|" * len(STRATEGIES)]
        for name_, row in subsets.items():
            lines.append(f"| {name_} | " + " | ".join(
                f"{row[s][0]:.1%} ({row[s][1]})" if s in row else "–" for s in STRATEGIES) + " |")
    return lines + [""]


def plot_recall(cis: dict[str, dict[str, tuple[float, float, float]]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    colors = {"aci": "#257de0", "pm57": "#f47230"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    order = list(STRATEGIES)
    for offset, (name, rows) in zip((-0.12, 0.12), cis.items()):
        ys = [i + offset for i in range(len(order))]
        for y, s in zip(ys, order):
            mean, lo, hi = rows[s]
            ax.plot([lo, hi], [y, y], color=colors[name], linewidth=2, solid_capstyle="round")
            ax.plot(mean, y, "o", color=colors[name], markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.text(hi + 0.012, y, f"{mean:.0%}", va="center", fontsize=7.5, color=ink)
        ax.plot([], [], "o", color=colors[name], label=DATASET_NAMES[name])
    ax.set_yticks(range(len(order)), [LABELS[s] for s in order])
    ax.invert_yaxis()
    ax.set_xlim(0.3, 0.9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Fact recall by strategy and data set", fontsize=10, color=ink, loc="left")
    ax.tick_params(colors=muted, labelsize=8)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, "Dots: mean over visits; lines: 95% bootstrap intervals. "
             "gpt-oss-20b scribe, gpt-oss-120b judge.", fontsize=7, color=muted)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", action="append", required=True,
                        help="name=eval_id[+eval_id]:run_id[+run_id]")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis" / "m6")
    args = parser.parse_args()

    rng = random.Random(0)
    output: dict[str, Any] = {}
    cis: dict[str, dict] = {}
    lines = ["# M6 analysis", "",
             "Each cell: mean, then the tier against the best strategy for that metric "
             "(**best**, = no significant difference, ↓ significantly worse; paired bootstrap, "
             "Holm-corrected across all comparisons in the data set, alpha 0.05). "
             "Corrections are scored on the correction copies; every other metric on the "
             "original visits.", ""]
    for spec in args.group:
        name, evals, realtime = parse_group(spec)
        values = load_values(evals, realtime)
        result = compare(values, metrics=M6_METRICS)
        fronts = {m: pareto(result, m) for m in PARETO_WITH if m in result}
        subsets = by_subset(values, "fact_recall")
        recall = values["fact_recall"]
        cis[name] = {s: mean_ci([v for k, v in recall.items() if k[1] == s], rng) for s in STRATEGIES}
        output[name] = {"evals": [p.name for p in evals],
                        "realtime": [p.parent.name for p in realtime],
                        "comparisons": result, "pareto": fronts, "recall_by_subset": subsets,
                        "recall_ci95": cis[name]}
        lines += group_markdown(name, result, fronts, subsets)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparisons.json").write_text(json.dumps(output, indent=2))
    if {"aci", "pm57"} <= set(cis):
        plot_recall({k: cis[k] for k in ("aci", "pm57")}, args.out / "recall_by_dataset.png")
        lines += ["![Fact recall by data set](recall_by_dataset.png)", ""]
    markdown = "\n".join(lines)
    (args.out / "report.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()

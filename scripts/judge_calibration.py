#!/usr/bin/env python3
"""Calibrate the judge against manual labels.

1. Export a blind sample of judged items (the judge's labels are not in the file):
       python3 scripts/judge_calibration.py export results/eval/<eval_id> --n 40 --out labels.csv
2. Fill the human_label column. For a recall item, read the candidate note
   (results/eval/<eval_id>/visits/<case>__<strategy>.json -> look at the replay's final_note);
   for a support item, read the case transcript under data/eval/<set>/transcripts/.
3. Compare:
       python3 scripts/judge_calibration.py kappa results/eval/<eval_id> labels.csv

The sample is stratified: half recall items (reference facts), half support items
(note sentences), drawn with a fixed seed across cases and strategies.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.eval.judge import RECALL_LABELS, SUPPORT_LABELS  # noqa: E402
from app.eval.metrics import cohen_kappa  # noqa: E402

FIELDS = ["item", "kind", "case_id", "strategy", "text", "allowed_labels", "human_label"]


def judged_items(eval_dir: Path) -> dict[str, dict]:
    items = {}
    for path in sorted((eval_dir / "visits").glob("*.json")):
        visit = json.loads(path.read_text())
        for kind, rows, key in (("recall", visit.get("recall") or [], "fact_id"),
                                ("support", visit.get("support") or [], "sentence_id")):
            for row in rows:
                if row.get("label"):
                    item = f"{visit['case_id']}|{visit['strategy']}|{kind}|{row[key]}"
                    items[item] = {"item": item, "kind": kind, "case_id": visit["case_id"],
                                   "strategy": visit["strategy"], "text": row["text"],
                                   "judge_label": row["label"]}
    return items


def export(eval_dir: Path, n: int, out: Path, seed: int) -> None:
    items = list(judged_items(eval_dir).values())
    rng = random.Random(seed)
    sample = []
    for kind in ("recall", "support"):
        pool = [item for item in items if item["kind"] == kind]
        sample += rng.sample(pool, min(len(pool), n // 2))
    rng.shuffle(sample)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for item in sample:
            labels = RECALL_LABELS if item["kind"] == "recall" else SUPPORT_LABELS
            writer.writerow({**{k: item[k] for k in FIELDS[:5]},
                             "allowed_labels": "/".join(labels), "human_label": ""})
    print(f"Wrote {len(sample)} items to {out}")


def kappa(eval_dir: Path, labels: Path) -> None:
    items = judged_items(eval_dir)
    with labels.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["human_label"].strip()]
    by_kind: dict[str, tuple[list[str], list[str]]] = {}
    for row in rows:
        item = items.get(row["item"])
        if item is None:
            continue
        human, judge = by_kind.setdefault(row["kind"], ([], []))
        human.append(row["human_label"].strip().lower())
        judge.append(item["judge_label"])
    result = {}
    for kind, (human, judge) in sorted(by_kind.items()):
        agreement = sum(a == b for a, b in zip(human, judge)) / len(human)
        result[kind] = {"n": len(human), "agreement": round(agreement, 4),
                        "cohen_kappa": cohen_kappa(human, judge)}
    print(json.dumps(result, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("eval_dir", type=Path)
    ex.add_argument("--n", type=int, default=40)
    ex.add_argument("--out", type=Path, default=Path("judge_labels.csv"))
    ex.add_argument("--seed", type=int, default=0)
    ka = sub.add_parser("kappa")
    ka.add_argument("eval_dir", type=Path)
    ka.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.eval_dir, args.n, args.out, args.seed)
    else:
        kappa(args.eval_dir, args.labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

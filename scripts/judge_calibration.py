#!/usr/bin/env python3
"""Calibrate the judge against manual labels.

1. Export a blind sample of judged items (the judge's labels are not in the file):
       python3 scripts/judge_calibration.py export results/eval/<eval_id> --n 40 --out labels.csv
2. Render what a rater needs for each item (still without the judge's labels):
       python3 scripts/judge_calibration.py packets results/eval/<eval_id> labels.csv --out packets.txt
   A recall item shows the reference fact and the numbered candidate note; a
   support item shows the note sentence, its citations and the transcript.
   Fill the human_label column from that.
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

from app.eval.judge import RECALL_LABELS, SUPPORT_LABELS, render_numbered_note  # noqa: E402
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


def _case_transcripts(eval_dir: Path) -> dict[str, Path]:
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    found = {}
    for case_dir in manifest["cases"]:
        case_path = Path(case_dir)
        if not case_path.is_absolute():
            case_path = ROOT / case_path
        for path in (case_path / "transcripts").glob("*.json"):
            found[path.stem] = path
    return found


def _final_note(eval_dir: Path, case_id: str, strategy: str) -> dict:
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    for run in manifest["runs"]:
        run_path = Path(run) if Path(run).is_absolute() else ROOT / run
        path = run_path / "visits" / f"{case_id}__{strategy}.json"
        if path.exists():
            return json.loads(path.read_text())["final_note"]
    raise FileNotFoundError(f"no replayed visit for {case_id} {strategy}")


def packets(eval_dir: Path, labels: Path, out: Path) -> None:
    """Write the rater's view of every item in a label sheet, without judge labels."""
    transcripts = _case_transcripts(eval_dir)
    with labels.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    blocks = []
    for number, row in enumerate(rows, 1):
        head = f"===== ITEM {number} [{row['kind']}] {row['case_id']} {row['strategy']} {row['item'].split('|')[-1]}"
        note = _final_note(eval_dir, row["case_id"], row["strategy"])
        if row["kind"] == "recall":
            blocks.append(f"{head}\nREFERENCE FACT: {row['text']}\nLABELS: {row['allowed_labels']}\n"
                          f"CANDIDATE NOTE:\n{render_numbered_note(note)}")
        else:
            sentence_id = row["item"].split("|")[-1]
            numbered = [s for name in ("subjective", "objective", "assessment", "plan")
                        for s in note.get(name) or [] if str(s.get("text", "")).strip()]
            index = int(sentence_id.lstrip("S")) - 1
            cites = numbered[index].get("citations") if 0 <= index < len(numbered) else []
            segments = json.loads(transcripts[row["case_id"]].read_text())["segments"]
            lines = "\n".join(f"[{s['segment_id']}] {s['speaker_role']}: {s['text']}" for s in segments)
            blocks.append(f"{head}\nSENTENCE: {row['text']} | cites {cites}\nLABELS: {row['allowed_labels']}\n"
                          f"TRANSCRIPT:\n{lines}")
    out.write_text("\n\n".join(blocks) + "\n")
    print(f"Wrote {len(blocks)} packets to {out}")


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
    pk = sub.add_parser("packets")
    pk.add_argument("eval_dir", type=Path)
    pk.add_argument("labels", type=Path)
    pk.add_argument("--out", type=Path, default=Path("packets.txt"))
    ka = sub.add_parser("kappa")
    ka.add_argument("eval_dir", type=Path)
    ka.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.eval_dir, args.n, args.out, args.seed)
    elif args.command == "packets":
        packets(args.eval_dir, args.labels, args.out)
    else:
        kappa(args.eval_dir, args.labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

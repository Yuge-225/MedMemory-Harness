#!/usr/bin/env python3
"""Build replayable evaluation case sets from ACI-Bench and PriMock57.

    python3 scripts/prepare_eval_data.py \
        --aci-repo /path/to/aci-bench --aci-splits test1,test2,test3 \
        --primock-transcripts /path/to/primock57_prepared/transcripts \
        --primock-notes /path/to/primock57/notes \
        --corrections --output data/eval

Writes one directory per set (aci_test1, aci_test1_corr, pm57, pm57_corr, ...),
each with transcripts/, references/ and manifest.json. Replay a set with
    python3 scripts/run_replay.py data/eval/aci_test1/transcripts/*.json ...
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.datasets import aci_bench, corrections, primock57, save_case_set  # noqa: E402

ACI_SOURCE = {
    "dataset": "ACI-Bench",
    "url": "https://github.com/wyim/aci-bench",
    "license": "CC BY 4.0",
    "citation": "Yim et al., ACI-BENCH, Scientific Data 2023",
}
PRIMOCK_SOURCE = {
    "dataset": "PriMock57",
    "url": "https://github.com/babylonhealth/primock57",
    "license": "see the repository LICENSE.md",
}


def git_revision(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_sets(output: Path, name: str, cases, source: dict, with_corrections: bool) -> None:
    save_case_set(output / name, cases, {**source, "set": name, "kind": "original"})
    print(f"{name:16s} {len(cases):3d} cases")
    if with_corrections:
        augmented = [case for case in (corrections.augment_case(c) for c in cases) if case]
        save_case_set(output / f"{name}_corr", augmented,
                      {**source, "set": f"{name}_corr", "kind": "correction",
                       "augmentation": "app/datasets/corrections.py",
                       "skipped": len(cases) - len(augmented)})
        print(f"{name + '_corr':16s} {len(augmented):3d} cases ({len(cases) - len(augmented)} had no usable duration)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--aci-repo", type=Path)
    parser.add_argument("--aci-splits", default="test1,test2,test3")
    parser.add_argument("--primock-transcripts", type=Path)
    parser.add_argument("--primock-notes", type=Path)
    parser.add_argument("--primock-cases", default="", help="comma-separated case IDs; default all")
    parser.add_argument("--corrections", action="store_true", help="also write correction-augmented sets")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "eval")
    args = parser.parse_args()
    if not args.aci_repo and not args.primock_transcripts:
        parser.error("give --aci-repo and/or --primock-transcripts")

    if args.aci_repo:
        revision = git_revision(args.aci_repo)
        for split in [s.strip() for s in args.aci_splits.split(",") if s.strip()]:
            cases = aci_bench.load_split(args.aci_repo, split, revision)
            write_sets(args.output, f"aci_{split}", cases,
                       {**ACI_SOURCE, "revision": revision, "split": split}, args.corrections)
    if args.primock_transcripts:
        if not args.primock_notes:
            parser.error("--primock-notes is required with --primock-transcripts")
        ids = [s.strip() for s in args.primock_cases.split(",") if s.strip()] or None
        cases = primock57.load_cases(args.primock_transcripts, args.primock_notes, ids)
        write_sets(args.output, "pm57", cases,
                   {**PRIMOCK_SOURCE, "revision": git_revision(args.primock_notes.parent)},
                   args.corrections)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

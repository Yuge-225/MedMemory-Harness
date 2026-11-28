from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_stress_transcript import build_transcript


CASES = (
    ("short_low_corrections", "short", "low", 24, 25, 12),
    ("short_high_corrections", "short", "high", 24, 25, 4),
    ("medium_low_corrections", "medium", "low", 84, 35, 21),
    ("medium_high_corrections", "medium", "high", 84, 35, 7),
    ("long_low_corrections", "long", "low", 120, 35, 20),
    ("long_high_corrections", "long", "high", 120, 35, 5),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the deterministic synthetic experiment suite")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_cases = []
    for case_id, length_class, frequency, segments, words, interval in CASES:
        filename = f"{case_id}.json"
        payload = build_transcript(
            segments_count=segments,
            words_per_segment=words,
            correction_interval=interval,
            case_id=case_id,
            length_class=length_class,
            correction_frequency=frequency,
        )
        (args.output_dir / filename).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        manifest_cases.append(
            {
                "id": case_id,
                "file": filename,
                "length_class": length_class,
                "correction_frequency": frequency,
                "segments": segments,
                "words_per_segment": words,
                "correction_interval": interval,
            }
        )
    manifest = {
        "schema_version": "1",
        "name": "synthetic-context-stress-suite",
        "deterministic": True,
        "cases": manifest_cases,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

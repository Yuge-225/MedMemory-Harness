from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a deterministic synthetic context stress case")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--segments", type=int, default=120)
    parser.add_argument("--words-per-segment", type=int, default=35)
    parser.add_argument("--correction-interval", type=int, default=10)
    return parser.parse_args()


def build_transcript(
    *,
    segments_count: int,
    words_per_segment: int,
    correction_interval: int,
    case_id: str | None = None,
    length_class: str | None = None,
    correction_frequency: str | None = None,
) -> dict[str, Any]:
    if segments_count < 3 or words_per_segment < 5:
        raise ValueError("segments must be >= 3 and words-per-segment >= 5")
    if correction_interval < 2:
        raise ValueError("correction-interval must be at least 2")
    vocabulary = (
        "synthetic observation history symptom timing severity uncertainty followup "
        "medication response context evidence discussion monitoring review"
    ).split()
    segments = []
    for index in range(segments_count):
        role = "patient" if index % 2 == 0 else "doctor"
        if index and index % correction_interval == 0:
            prefix = f"Actually, correction {index}: the synthetic duration is {index + 2} days."
        elif index and index % correction_interval == 1:
            prefix = f"The corrected synthetic duration of {index + 1} days is confirmed."
        else:
            prefix = f"Synthetic observation {index}:"
        filler = " ".join(
            vocabulary[(index + offset) % len(vocabulary)]
            for offset in range(words_per_segment)
        )
        start = float(index * 4)
        segments.append(
            {
                "segment_id": f"seg_{index:04d}",
                "start": start,
                "end": start + 3.0,
                "speaker_id": role.upper(),
                "speaker_role": role,
                "text": f"{prefix} {filler}",
                "asr_confidence": None,
            }
        )
    return {
        "source": "synthetic_stress_generator",
        "language": "en",
        "duration_seconds": segments[-1]["end"],
        "segments": segments,
        "metadata": {
            "synthetic": True,
            "case_id": case_id,
            "length_class": length_class,
            "correction_frequency": correction_frequency,
            "segments": segments_count,
            "words_per_segment": words_per_segment,
            "correction_interval": correction_interval,
            "purpose": "controlled context-length and prefix-stability stress test",
        },
    }


def main() -> int:
    args = parse_args()
    payload = build_transcript(
        segments_count=args.segments,
        words_per_segment=args.words_per_segment,
        correction_interval=args.correction_interval,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

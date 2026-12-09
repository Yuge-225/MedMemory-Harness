"""ACI-Bench adapter (https://github.com/wyim/aci-bench, CC BY 4.0).

Each row of data/challenge_data/<split>.csv has `dataset`, `encounter_id`,
`dialogue` and `note`. The dialogue is one turn per line, prefixed by a
speaker tag: [doctor], [patient] or [patient_guest]. There are no
timestamps; the engine estimates them (2.5 words/s plus a 0.4 s gap).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from app.domain import CanonicalTranscript, TranscriptSegment
from app.scribe.trigger import ensure_timestamps

from .cases import EvalCase

SPLITS = {
    "train": "train",
    "valid": "valid",
    "test1": "clinicalnlp_taskB_test1",
    "test2": "clinicalnlp_taskC_test2",
    "test3": "clef_taskC_test3",
}

ROLES = {"doctor": ("doctor", "d"), "patient": ("patient", "p"), "patient_guest": ("guest", "g")}
TURN = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def parse_dialogue(dialogue: str) -> list[TranscriptSegment]:
    """Split an ACI-Bench dialogue into segments with role-prefixed IDs (d001, p002, g003)."""
    segments: list[TranscriptSegment] = []
    for line in dialogue.splitlines():
        line = line.strip()
        if not line:
            continue
        match = TURN.match(line)
        tag = match.group(1).strip().lower() if match else ""
        if match and tag in ROLES:
            role, prefix = ROLES[tag]
            text = match.group(2).strip()
        elif segments:
            # An untagged line or an unknown tag (one transcriber note in the data)
            # continues the previous turn.
            extra = match.group(2).strip() if match else line
            last = segments[-1]
            segments[-1] = TranscriptSegment(
                last.segment_id, last.start, last.end, last.speaker_id, last.speaker_role,
                f"{last.text} {extra}".strip(),
            )
            continue
        else:
            role, prefix, text = "unknown", "u", line
        if not text:
            continue
        index = len(segments) + 1
        segments.append(TranscriptSegment(f"{prefix}{index:03d}", 0.0, 0.0, role, role, text))
    return segments


def load_split(repo: Path, split: str, revision: str | None = None) -> list[EvalCase]:
    if split not in SPLITS:
        raise ValueError(f"Unknown ACI-Bench split {split}; choose from {', '.join(SPLITS)}")
    path = repo / "data" / "challenge_data" / f"{SPLITS[split]}.csv"
    csv.field_size_limit(10**8)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cases = []
    for row in rows:
        encounter = row["encounter_id"].strip()
        case_id = f"aci_{split}_{encounter}"
        segments = parse_dialogue(row["dialogue"])
        if not segments:
            raise ValueError(f"Empty dialogue in {path.name}: {encounter}")
        transcript = ensure_timestamps(CanonicalTranscript(
            session_id=case_id,
            source="aci_bench",
            language="en",
            duration_seconds=0.0,
            segments=segments,
            metadata={"dataset_case_id": encounter, "aci_subset": row["dataset"],
                      "dataset_revision": revision},
        ))
        cases.append(EvalCase(
            case_id=case_id,
            dataset="aci_bench",
            split=split,
            transcript=transcript,
            reference_note=row["note"].strip(),
            metadata={"encounter_id": encounter, "aci_subset": row["dataset"]},
        ))
    return cases

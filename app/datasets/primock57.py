"""PriMock57 adapter.

Transcripts come from scripts/prepare_primock57.py (real TextGrid timestamps,
segment IDs d###/p###). Reference notes are notes/<case>.json in the official
repository (https://github.com/babylonhealth/primock57).
"""

from __future__ import annotations

import json
from pathlib import Path

from .cases import EvalCase, load_transcript


def load_cases(transcripts_dir: Path, notes_dir: Path, case_ids: list[str] | None = None) -> list[EvalCase]:
    paths = sorted(transcripts_dir.glob("day*_consultation*.json"))
    if case_ids:
        wanted = set(case_ids)
        paths = [path for path in paths if path.stem in wanted]
        missing = wanted - {path.stem for path in paths}
        if missing:
            raise ValueError(f"PriMock57 cases not found: {', '.join(sorted(missing))}")
    cases = []
    for path in paths:
        note = json.loads((notes_dir / f"{path.stem}.json").read_text(encoding="utf-8"))
        case_id = f"pm57_{path.stem}"
        transcript = load_transcript(path)
        transcript.session_id = case_id
        cases.append(EvalCase(
            case_id=case_id,
            dataset="primock57",
            split="all",
            transcript=transcript,
            reference_note=str(note["note"]).strip(),
            metadata={"presenting_complaint": note.get("presenting_complaint"),
                      "highlights": note.get("highlights", [])},
        ))
    return cases

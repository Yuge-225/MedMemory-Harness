"""Evaluation cases: a transcript for replay plus what the evaluator needs.

A prepared case set is a directory:

    <set>/transcripts/<case_id>.json   CanonicalTranscript, input to scripts/run_replay.py
    <set>/references/<case_id>.json    reference note, optional correction spec, metadata
    <set>/manifest.json                source, revision, license, case list

The replay never sees the references, so the note model cannot read the answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.domain import CanonicalTranscript


@dataclass(slots=True)
class EvalCase:
    case_id: str
    dataset: str
    split: str
    transcript: CanonicalTranscript
    reference_note: str
    correction: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def reference_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "dataset": self.dataset,
            "split": self.split,
            "reference_note": self.reference_note,
            "correction": self.correction,
            "metadata": self.metadata,
        }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_case_set(root: Path, cases: list[EvalCase], manifest: dict[str, Any]) -> None:
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Case IDs must be unique")
    for case in cases:
        transcript = case.transcript.to_dict()
        transcript["session_id"] = case.case_id
        _write_json(root / "transcripts" / f"{case.case_id}.json", transcript)
        _write_json(root / "references" / f"{case.case_id}.json", case.reference_dict())
    _write_json(root / "manifest.json", {**manifest, "cases": ids})


def load_references(root: Path) -> dict[str, dict[str, Any]]:
    references = {}
    for path in sorted((root / "references").glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        references[value["case_id"]] = value
    return references


def load_transcript(path: Path) -> CanonicalTranscript:
    value = json.loads(path.read_text(encoding="utf-8"))
    value.setdefault("session_id", path.stem)
    return CanonicalTranscript.from_dict(value)

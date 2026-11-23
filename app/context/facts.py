from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from ..domain import TranscriptSegment


_CORRECTION_MARKERS = ("actually", "correction", "instead", "rather", "i mean")
_CONFIRMATION_MARKERS = ("confirm", "confirmed", "correct", "that's right", "that is right")
_DOSE_PATTERN = re.compile(
    r"\b(?:(?P<drug>[a-z][a-z-]*)\s+)?(?P<amount>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>mg|milligrams?|g|grams?)\b",
    flags=re.IGNORECASE,
)
_DURATION_PATTERN = re.compile(
    r"\b(?P<amount>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?P<unit>days?|weeks?|months?|years?)\b",
    flags=re.IGNORECASE,
)
_NON_DRUG_WORDS = {"a", "an", "the", "is", "it", "take", "taking", "about", "actually"}


@dataclass(frozen=True, slots=True)
class FactRecord:
    fact_id: str
    key: str
    value: str
    relation: str
    target_fact_id: str | None
    speaker_role: str
    confidence: float
    source_segment_ids: tuple[str, ...]
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["source_segment_ids"] = list(self.source_segment_ids)
        return value


class FactLedger:
    """Append-only heuristic fact ledger used as a transparent baseline."""

    def __init__(self) -> None:
        self.records: list[FactRecord] = []
        self._records_by_id: dict[str, FactRecord] = {}
        self._active_by_key: dict[str, str] = {}
        self._confirmation_evidence: dict[str, list[str]] = {}
        self._conflicts_by_key: dict[str, list[str]] = {}

    def ingest(self, segment: TranscriptSegment) -> list[FactRecord]:
        key, value = self._extract(segment.text, segment.segment_id)
        if key == "medication_dose:unspecified":
            medication_keys = [
                item for item in self._active_by_key if item.startswith("medication_dose:")
            ]
            if len(medication_keys) == 1:
                key = medication_keys[0]

        lower = segment.text.lower()
        current_id = self._active_by_key.get(key)
        current = self._records_by_id.get(current_id) if current_id else None
        is_correction = any(marker in lower for marker in _CORRECTION_MARKERS)
        is_confirmation = (
            any(marker in lower for marker in _CONFIRMATION_MARKERS)
            or segment.speaker_role == "doctor"
        )

        relation = "asserts"
        target: str | None = None
        confidence = 0.75
        if current and current.value == value:
            relation = "confirms"
            target = current.fact_id
            confidence = 0.95 if is_confirmation else 0.85
        elif current and is_correction:
            relation = "supersedes"
            target = current.fact_id
            confidence = 0.9
        elif current:
            relation = "conflicts"
            target = current.fact_id
            confidence = 0.6

        record = FactRecord(
            fact_id=f"fact_{len(self.records):04d}",
            key=key,
            value=value,
            relation=relation,
            target_fact_id=target,
            speaker_role=segment.speaker_role,
            confidence=confidence,
            source_segment_ids=(segment.segment_id,),
            raw_text=segment.text,
        )
        self.records.append(record)
        self._records_by_id[record.fact_id] = record

        if relation in {"asserts", "supersedes"}:
            self._active_by_key[key] = record.fact_id
        elif relation == "confirms" and target:
            self._confirmation_evidence.setdefault(target, []).append(segment.segment_id)
        elif relation == "conflicts":
            self._conflicts_by_key.setdefault(key, []).append(record.fact_id)
        return [record]

    def active_facts(self) -> list[dict[str, Any]]:
        facts: list[dict[str, Any]] = []
        for key, fact_id in self._active_by_key.items():
            record = self._records_by_id[fact_id]
            evidence = list(record.source_segment_ids)
            evidence.extend(self._confirmation_evidence.get(fact_id, []))
            facts.append(
                {
                    **record.to_dict(),
                    "status": "active",
                    "source_segment_ids": evidence,
                    "conflicting_fact_ids": list(self._conflicts_by_key.get(key, [])),
                }
            )
        return facts

    def snapshot(self) -> dict[str, Any]:
        return {
            "records": [record.to_dict() for record in self.records],
            "active_facts": self.active_facts(),
        }

    @staticmethod
    def _extract(text: str, segment_id: str) -> tuple[str, str]:
        dose = _DOSE_PATTERN.search(text)
        if dose:
            drug = (dose.group("drug") or "unspecified").lower()
            if drug in _NON_DRUG_WORDS:
                drug = "unspecified"
            unit = dose.group("unit").lower()
            normalized_unit = "mg" if unit in {"mg", "milligram", "milligrams"} else "g"
            return (
                f"medication_dose:{drug}",
                f"{dose.group('amount')} {normalized_unit}",
            )
        duration = _DURATION_PATTERN.search(text)
        if duration:
            return (
                "symptom_duration",
                f"{duration.group('amount').lower()} {duration.group('unit').lower()}",
            )
        return f"observation:{segment_id}", text.strip()

"""Semantic memory for S2/S3: a versioned store of clinical facts.

The model proposes operations (ADD / UPDATE / NEGATE / NOOP); this module
validates and applies them. Superseded versions are kept for provenance.
A fact's key is (entity_type, entity, attribute), so facts about different
symptoms never overwrite each other.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from typing import Any

from .episodic import EpisodicLog

ENTITY_TYPES = (
    "symptom",
    "medication",
    "allergy",
    "past_history",
    "family_history",
    "social_history",
    "vital_sign",
    "exam_finding",
    "test_result",
    "diagnosis",
    "plan_item",
)
POLARITIES = ("present", "denied", "uncertain")
OPERATIONS = ("ADD", "UPDATE", "NEGATE", "NOOP")

SECTION_FOR_TYPE = {
    "symptom": "subjective",
    "medication": "subjective",
    "allergy": "subjective",
    "past_history": "subjective",
    "family_history": "subjective",
    "social_history": "subjective",
    "vital_sign": "objective",
    "exam_finding": "objective",
    "test_result": "objective",
    "diagnosis": "assessment",
    "plan_item": "plan",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


@dataclass(frozen=True, slots=True)
class Fact:
    fact_id: str
    entity_type: str
    entity: str
    attribute: str
    value: str
    polarity: str
    status: str  # "active" | "superseded"
    evidence: tuple[str, ...]
    version: int
    supersedes: str | None
    updated_at_s: float

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.entity_type, normalize(self.entity), normalize(self.attribute))

    @property
    def section(self) -> str:
        return SECTION_FOR_TYPE[self.entity_type]

    def render(self) -> str:
        value = f" = {self.value}" if self.value else ""
        return (
            f"{self.fact_id} | {self.entity_type} | {self.entity} | {self.attribute}{value}"
            f" | {self.polarity} | evidence: {', '.join(self.evidence)}"
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["evidence"] = list(self.evidence)
        return value


@dataclass(slots=True)
class OpResult:
    op: str
    status: str  # "applied" | "rejected" | "noop"
    reason: str = ""
    fact_id: str | None = None
    superseded: str | None = None
    section: str | None = None
    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FactStore:
    def __init__(self) -> None:
        self._facts: list[Fact] = []
        self._by_id: dict[str, Fact] = {}
        self._active_by_key: dict[tuple[str, str, str], str] = {}

    # ---- reading -----------------------------------------------------------
    def get(self, fact_id: str) -> Fact | None:
        return self._by_id.get(fact_id)

    def active(self) -> list[Fact]:
        return [fact for fact in self._facts if fact.status == "active"]

    def all(self) -> list[Fact]:
        return list(self._facts)

    def render_active(self, sections: list[str] | None = None) -> str:
        facts = [
            fact for fact in self.active() if sections is None or fact.section in sections
        ]
        return "\n".join(fact.render() for fact in facts) if facts else "(none)"

    def snapshot(self) -> dict[str, Any]:
        return {
            "facts": [fact.to_dict() for fact in self._facts],
            "active_count": len(self.active()),
        }

    # ---- writing -----------------------------------------------------------
    def apply(self, raw: dict[str, Any], log: EpisodicLog, now_s: float) -> OpResult:
        op = str(raw.get("op", "")).upper()
        if op not in OPERATIONS:
            return OpResult(op, "rejected", "unknown_op", raw=raw)
        if op == "NOOP":
            return OpResult(op, "noop", raw=raw)

        evidence = tuple(
            dict.fromkeys(str(item) for item in raw.get("evidence") or [] if log.contains(str(item)))
        )
        if not evidence:
            return OpResult(op, "rejected", "no_valid_evidence", raw=raw)

        target_id = str(raw.get("fact_id") or "").strip()
        if op in ("UPDATE", "NEGATE") and target_id:
            target = self._by_id.get(target_id)
            if target is None:
                return OpResult(op, "rejected", "unknown_fact_id", raw=raw)
            if target.status != "active":
                return OpResult(op, "rejected", "target_not_active", fact_id=target_id, raw=raw)
            polarity = "denied" if op == "NEGATE" else self._polarity(raw, target.polarity)
            value = target.value if op == "NEGATE" else str(raw.get("value", target.value)).strip()
            return self._supersede(op, target, value, polarity, evidence, now_s, raw)
        if op == "UPDATE":
            return OpResult(op, "rejected", "update_without_fact_id", raw=raw)

        # ADD, or NEGATE of a fact that was never recorded (a denied finding).
        entity_type = str(raw.get("entity_type", "")).strip()
        if entity_type not in SECTION_FOR_TYPE:
            return OpResult(op, "rejected", "unknown_entity_type", raw=raw)
        entity = str(raw.get("entity", "")).strip()
        attribute = str(raw.get("attribute", "")).strip() or "presence"
        if not entity:
            return OpResult(op, "rejected", "missing_entity", raw=raw)
        value = str(raw.get("value", "")).strip()
        polarity = "denied" if op == "NEGATE" else self._polarity(raw, "present")
        key = (entity_type, normalize(entity), normalize(attribute))

        existing_id = self._active_by_key.get(key)
        if existing_id:
            existing = self._by_id[existing_id]
            if normalize(existing.value) == normalize(value) and existing.polarity == polarity:
                merged = replace(existing, evidence=tuple(dict.fromkeys(existing.evidence + evidence)))
                self._replace_in_place(merged)
                return OpResult(op, "applied", "confirmed_existing", existing_id,
                                section=existing.section, raw=raw)
            # Same key with a different value: the newer statement wins.
            return self._supersede(op, existing, value, polarity, evidence, now_s, raw,
                                   reason="add_on_existing_key")

        fact = Fact(
            fact_id=self._next_id(),
            entity_type=entity_type,
            entity=entity,
            attribute=attribute,
            value=value,
            polarity=polarity,
            status="active",
            evidence=evidence,
            version=1,
            supersedes=None,
            updated_at_s=round(now_s, 3),
        )
        self._insert(fact)
        return OpResult(op, "applied", fact_id=fact.fact_id, section=fact.section, raw=raw)

    def _supersede(self, op, target: Fact, value, polarity, evidence, now_s, raw, reason=""):
        self._replace_in_place(replace(target, status="superseded"))
        fact = replace(
            target,
            fact_id=self._next_id(),
            value=value,
            polarity=polarity,
            status="active",
            evidence=evidence,
            version=target.version + 1,
            supersedes=target.fact_id,
            updated_at_s=round(now_s, 3),
        )
        self._insert(fact)
        return OpResult(op, "applied", reason, fact.fact_id, superseded=target.fact_id,
                        section=fact.section, raw=raw)

    @staticmethod
    def _polarity(raw: dict[str, Any], default: str) -> str:
        value = str(raw.get("polarity") or default).strip().lower()
        return value if value in POLARITIES else default

    def _next_id(self) -> str:
        return f"f_{len(self._facts) + 1:04d}"

    def _insert(self, fact: Fact) -> None:
        self._facts.append(fact)
        self._by_id[fact.fact_id] = fact
        self._active_by_key[fact.key] = fact.fact_id

    def _replace_in_place(self, fact: Fact) -> None:
        index = next(i for i, item in enumerate(self._facts) if item.fact_id == fact.fact_id)
        self._facts[index] = fact
        self._by_id[fact.fact_id] = fact
        if fact.status != "active" and self._active_by_key.get(fact.key) == fact.fact_id:
            del self._active_by_key[fact.key]

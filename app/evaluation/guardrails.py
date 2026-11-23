from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from ..domain import CanonicalTranscript, ClinicalNote, ContextPackage


_NEGATION_PATTERN = re.compile(r"\b(no|not|denies|denied|without|negative)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GuardrailConfig:
    enabled: bool = True
    fail_on_error: bool = False
    min_evidence_precision: float = 1.0
    min_claim_coverage: float = 1.0
    check_superseded_values: bool = True
    check_negation_preservation: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("min_evidence_precision", self.min_evidence_precision),
            ("min_claim_coverage", self.min_claim_coverage),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "GuardrailConfig":
        value = dict(value or {})
        return cls(
            enabled=bool(value.get("enabled", True)),
            fail_on_error=bool(value.get("fail_on_error", False)),
            min_evidence_precision=float(value.get("min_evidence_precision", 1.0)),
            min_claim_coverage=float(value.get("min_claim_coverage", 1.0)),
            check_superseded_values=bool(value.get("check_superseded_values", True)),
            check_negation_preservation=bool(value.get("check_negation_preservation", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AuditIssue:
    code: str
    severity: str
    message: str
    claim_index: int | None = None
    segment_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AuditResult:
    passed: bool
    issues: tuple[AuditIssue, ...]
    metrics: dict[str, Any]
    config: GuardrailConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issues": [issue.to_dict() for issue in self.issues],
            "metrics": self.metrics,
            "config": self.config.to_dict(),
        }


class EvidenceAuditor:
    """Deterministic structural and lexical evidence checks."""

    def __init__(self, config: GuardrailConfig | None = None):
        self.config = config or GuardrailConfig()

    def audit(
        self,
        transcript: CanonicalTranscript,
        context: ContextPackage,
        note: ClinicalNote,
        memory_snapshot: dict[str, Any] | None = None,
    ) -> AuditResult:
        issues: list[AuditIssue] = []
        transcript_by_id = {segment.segment_id: segment for segment in transcript.segments}
        context_ids = set(context.evidence_segments)
        total_citations = 0
        valid_citations = 0
        covered_claims = 0
        evidence_map = note.evidence_map

        if not isinstance(evidence_map, list):
            evidence_map = []
            issues.append(AuditIssue("invalid_evidence_map", "error", "evidence_map must be a list"))

        for claim_index, item in enumerate(evidence_map):
            if not isinstance(item, dict):
                issues.append(
                    AuditIssue(
                        "invalid_evidence_item",
                        "error",
                        "Every evidence item must be an object",
                        claim_index,
                    )
                )
                continue
            claim = item.get("claim")
            segment_ids = item.get("segment_ids")
            if not isinstance(claim, str) or not claim.strip():
                issues.append(
                    AuditIssue("missing_claim", "error", "Evidence item requires a non-empty claim", claim_index)
                )
            if not isinstance(segment_ids, list) or not segment_ids:
                issues.append(
                    AuditIssue("missing_evidence", "error", "Claim requires at least one segment ID", claim_index)
                )
                continue

            claim_has_valid_evidence = False
            seen: set[str] = set()
            for raw_segment_id in segment_ids:
                segment_id = str(raw_segment_id)
                total_citations += 1
                if segment_id in seen:
                    issues.append(
                        AuditIssue(
                            "duplicate_evidence_id",
                            "warning",
                            f"Duplicate evidence ID {segment_id}",
                            claim_index,
                            segment_id,
                        )
                    )
                seen.add(segment_id)
                segment = transcript_by_id.get(segment_id)
                if segment is None:
                    issues.append(
                        AuditIssue(
                            "unknown_evidence_id",
                            "error",
                            f"Evidence ID {segment_id} is not in the transcript",
                            claim_index,
                            segment_id,
                        )
                    )
                    continue
                if segment_id not in context_ids:
                    issues.append(
                        AuditIssue(
                            "evidence_outside_context",
                            "error",
                            f"Evidence ID {segment_id} was not supplied to the generator",
                            claim_index,
                            segment_id,
                        )
                    )
                    continue
                valid_citations += 1
                claim_has_valid_evidence = True
                if (
                    self.config.check_negation_preservation
                    and isinstance(claim, str)
                    and _NEGATION_PATTERN.search(segment.text)
                    and not _NEGATION_PATTERN.search(claim)
                ):
                    issues.append(
                        AuditIssue(
                            "possible_negation_loss",
                            "warning",
                            f"Evidence {segment_id} contains lexical negation but the claim does not",
                            claim_index,
                            segment_id,
                        )
                    )
            if claim_has_valid_evidence:
                covered_claims += 1

        nonempty_note = any(
            value.strip() for value in (note.subjective, note.objective, note.assessment, note.plan)
        )
        if nonempty_note and not evidence_map:
            issues.append(
                AuditIssue("note_without_evidence", "error", "A non-empty note requires evidence claims")
            )

        if self.config.check_superseded_values:
            issues.extend(self._check_superseded_values(note, memory_snapshot or {}))

        claim_count = len(evidence_map)
        evidence_precision = valid_citations / total_citations if total_citations else 0.0
        claim_coverage = covered_claims / claim_count if claim_count else 0.0
        if evidence_precision < self.config.min_evidence_precision:
            issues.append(
                AuditIssue(
                    "evidence_precision_below_threshold",
                    "error",
                    f"Evidence precision {evidence_precision:.3f} is below {self.config.min_evidence_precision:.3f}",
                )
            )
        if claim_coverage < self.config.min_claim_coverage:
            issues.append(
                AuditIssue(
                    "claim_coverage_below_threshold",
                    "error",
                    f"Claim coverage {claim_coverage:.3f} is below {self.config.min_claim_coverage:.3f}",
                )
            )

        error_count = sum(issue.severity == "error" for issue in issues)
        warning_count = sum(issue.severity == "warning" for issue in issues)
        return AuditResult(
            passed=error_count == 0,
            issues=tuple(issues),
            metrics={
                "claims": claim_count,
                "covered_claims": covered_claims,
                "total_citations": total_citations,
                "valid_citations": valid_citations,
                "evidence_precision": round(evidence_precision, 6),
                "claim_coverage": round(claim_coverage, 6),
                "error_count": error_count,
                "warning_count": warning_count,
                "invalid_evidence_id_rate": (
                    round((total_citations - valid_citations) / total_citations, 6)
                    if total_citations
                    else 0.0
                ),
            },
            config=self.config,
        )

    @staticmethod
    def _check_superseded_values(
        note: ClinicalNote,
        memory_snapshot: dict[str, Any],
    ) -> list[AuditIssue]:
        records = memory_snapshot.get("records", [])
        by_id = {
            item.get("fact_id"): item
            for item in records
            if isinstance(item, dict) and item.get("fact_id")
        }
        note_text = " ".join((note.subjective, note.objective, note.assessment, note.plan)).lower()
        issues: list[AuditIssue] = []
        for item in records:
            if not isinstance(item, dict) or item.get("relation") != "supersedes":
                continue
            old = by_id.get(item.get("target_fact_id"))
            if not old:
                continue
            old_value = str(old.get("value", "")).strip().lower()
            new_value = str(item.get("value", "")).strip().lower()
            if old_value and old_value != new_value and old_value in note_text:
                issues.append(
                    AuditIssue(
                        "superseded_value_present",
                        "error",
                        f"Note contains superseded value '{old_value}'; active replacement is '{new_value}'",
                    )
                )
        return issues

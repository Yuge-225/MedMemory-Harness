"""Sentence-level verification of a draft.

M1 implements the structural checks: every sentence cites at least one
segment, and every cited ID exists in what the engine has seen so far.
Semantic support checks (does the cited segment actually say this?) and
repair are added on top of the same interface in a later milestone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .episodic import EpisodicLog
from .note import SECTIONS, NoteDraft


@dataclass(slots=True)
class VerificationIssue:
    code: str  # "uncited" | "unknown_citation"
    section: str
    sentence_index: int
    detail: str = ""


@dataclass(slots=True)
class VerificationResult:
    sentences: int
    cited_sentences: int
    citations: int
    valid_citations: int
    issues: list[VerificationIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["passed"] = self.passed
        return value


class Verifier(Protocol):
    def verify(self, draft: NoteDraft, log: EpisodicLog) -> VerificationResult: ...


class StructuralVerifier:
    def verify(self, draft: NoteDraft, log: EpisodicLog) -> VerificationResult:
        result = VerificationResult(0, 0, 0, 0)
        for section in SECTIONS:
            for index, sentence in enumerate(draft.sections.get(section, [])):
                result.sentences += 1
                if not sentence.citations:
                    result.issues.append(VerificationIssue("uncited", section, index))
                    continue
                result.cited_sentences += 1
                for segment_id in sentence.citations:
                    result.citations += 1
                    if log.contains(segment_id):
                        result.valid_citations += 1
                    else:
                        result.issues.append(
                            VerificationIssue("unknown_citation", section, index, segment_id)
                        )
        return result

"""Sentence-level SOAP note draft. Every sentence carries its own citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SECTIONS = ("subjective", "objective", "assessment", "plan")


@dataclass(frozen=True, slots=True)
class NoteSentence:
    text: str
    citations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "citations": list(self.citations)}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "NoteSentence":
        if not isinstance(value, dict):
            raise ValueError("Each sentence must be an object")
        text = str(value.get("text", "")).strip()
        citations = value.get("citations") or []
        if not isinstance(citations, list):
            raise ValueError("citations must be a list")
        return cls(text=text, citations=tuple(str(item) for item in citations))


@dataclass(slots=True)
class NoteDraft:
    sections: dict[str, list[NoteSentence]] = field(
        default_factory=lambda: {name: [] for name in SECTIONS}
    )

    @classmethod
    def empty(cls) -> "NoteDraft":
        return cls()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "NoteDraft":
        if not isinstance(value, dict):
            raise ValueError("A note must be a JSON object")
        sections: dict[str, list[NoteSentence]] = {}
        for name in SECTIONS:
            items = value.get(name, [])
            if not isinstance(items, list):
                raise ValueError(f"Section {name} must be a list of sentences")
            sections[name] = [
                sentence
                for sentence in (NoteSentence.from_dict(item) for item in items)
                if sentence.text
            ]
        return cls(sections=sections)

    def to_dict(self) -> dict[str, Any]:
        return {
            name: [sentence.to_dict() for sentence in self.sections.get(name, [])]
            for name in SECTIONS
        }

    def copy(self) -> "NoteDraft":
        return NoteDraft(sections={name: list(self.sections.get(name, [])) for name in SECTIONS})

    def with_sections(self, updates: dict[str, list[NoteSentence]]) -> "NoteDraft":
        draft = self.copy()
        for name, sentences in updates.items():
            if name not in SECTIONS:
                raise ValueError(f"Unknown section {name}")
            draft.sections[name] = list(sentences)
        return draft

    def changed_sections(self, previous: "NoteDraft") -> list[str]:
        return [
            name
            for name in SECTIONS
            if self.sections.get(name, []) != previous.sections.get(name, [])
        ]

    def sentence_count(self) -> int:
        return sum(len(self.sections.get(name, [])) for name in SECTIONS)

    def render(self) -> str:
        """Readable text used when a strategy feeds the draft back to the model."""
        lines = []
        for name in SECTIONS:
            lines.append(f"{name.upper()}:")
            for sentence in self.sections.get(name, []):
                cited = ", ".join(sentence.citations)
                lines.append(f"- {sentence.text} [{cited}]")
        return "\n".join(lines)


SENTENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["text", "citations"],
    "additionalProperties": False,
}

NOTE_SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "array", "items": SENTENCE_SCHEMA} for name in SECTIONS},
    "required": list(SECTIONS),
    "additionalProperties": False,
}


def sections_schema(sections: list[str]) -> dict:
    """Schema for a response that rewrites only the given sections."""
    unknown = [name for name in sections if name not in SECTIONS]
    if unknown:
        raise ValueError(f"Unknown sections: {unknown}")
    return {
        "type": "object",
        "properties": {name: {"type": "array", "items": SENTENCE_SCHEMA} for name in sections},
        "required": list(sections),
        "additionalProperties": False,
    }


def parse_sections(value: dict, sections: list[str]) -> dict[str, list[NoteSentence]]:
    if not isinstance(value, dict):
        raise ValueError("Section rewrite must be a JSON object")
    parsed: dict[str, list[NoteSentence]] = {}
    for name in sections:
        items = value.get(name)
        if not isinstance(items, list):
            raise ValueError(f"Missing or invalid section {name}")
        parsed[name] = [s for s in (NoteSentence.from_dict(item) for item in items) if s.text]
    return parsed

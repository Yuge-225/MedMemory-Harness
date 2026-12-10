"""Real-time metrics computed from a replayed visit, without any LLM call.

They cover what the final-note judge does not see:

* freshness: how far the live draft trails the conversation (from the
  replay summary: draft lag, segments that never reached a draft);
* stability: how much each update rewrites the draft the doctor is reading,
  and how much content a draft once held is gone from the final note;
* traceability: whether each final-note sentence cites transcript segments
  that exist, directly or through a stored fact's evidence.

Every strategy writes citations, so traceability is measured for all of them.
S2 and S3 cite fact IDs; those resolve through the fact store snapshot, which
keeps superseded facts too.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Iterable

from app.scribe.note import SECTIONS

_SPACE = re.compile(r"\s+")
_SEGMENT_ID = re.compile(r"^[a-z]+_?(\d+)$")


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text.strip().lower())


def note_sentences(note: dict[str, Any]) -> list[dict[str, Any]]:
    """Sentences of a note dict in section order, empty texts dropped."""
    out = []
    for name in SECTIONS:
        for sentence in note.get(name) or []:
            if str(sentence.get("text", "")).strip():
                out.append(sentence)
    return out


def note_words(note: dict[str, Any]) -> list[str]:
    return [word for s in note_sentences(note) for word in _norm(s["text"]).split()]


class CitationResolver:
    """Maps a citation (segment ID or fact ID) to transcript segment IDs."""

    def __init__(self, segment_ids: Iterable[str], facts: Iterable[dict[str, Any]] = ()):
        self.segments = set(segment_ids)
        self.facts = {fact["fact_id"]: fact for fact in facts if fact.get("fact_id")}
        self.by_number: dict[int, str] = {}
        for seg in self.segments:
            match = _SEGMENT_ID.match(seg)
            if match:
                self.by_number[int(match.group(1))] = seg

    def kind(self, citation: str) -> str:
        """segment, fact, wrong_speaker (right line number, wrong prefix) or unresolved."""
        if citation in self.segments:
            return "segment"
        if citation in self.facts:
            return "fact" if self._fact_segments(citation) else "unresolved"
        match = _SEGMENT_ID.match(citation)
        if match and not citation.startswith("f_") and int(match.group(1)) in self.by_number:
            return "wrong_speaker"
        return "unresolved"

    def _fact_segments(self, fact_id: str) -> set[str]:
        evidence = self.facts[fact_id].get("evidence") or []
        return {seg for seg in evidence if seg in self.segments}

    def resolve(self, citation: str) -> set[str]:
        kind = self.kind(citation)
        if kind == "segment":
            return {citation}
        if kind == "fact":
            return self._fact_segments(citation)
        if kind == "wrong_speaker":
            return {self.by_number[int(_SEGMENT_ID.match(citation).group(1))]}
        return set()

    def sentence_segments(self, sentence: dict[str, Any]) -> set[str]:
        found: set[str] = set()
        for citation in sentence.get("citations") or []:
            found |= self.resolve(str(citation))
        return found

    def note_segments(self, note: dict[str, Any]) -> set[str]:
        found: set[str] = set()
        for sentence in note_sentences(note):
            found |= self.sentence_segments(sentence)
        return found


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def stability(drafts: list[dict[str, Any]], final_note: dict[str, Any],
              resolver: CitationResolver) -> dict[str, Any]:
    """Change between consecutive non-empty drafts, and content lost by the end.

    sentence_churn: share of the previous draft's sentences that the next
    draft does not keep word for word (rewritten or removed).
    text_change: 1 - word-sequence similarity of consecutive drafts.
    segments_dropped_share: of the transcript segments some draft cited, the
    share the final note no longer cites. A correction can drop a segment on
    purpose, so read it on visits without corrections.
    """
    notes = [d["note"] for d in drafts if note_sentences(d.get("note") or {})]
    churn, change = [], []
    for prev, nxt in zip(notes, notes[1:]):
        prev_s = [_norm(s["text"]) for s in note_sentences(prev)]
        next_s = {_norm(s["text"]) for s in note_sentences(nxt)}
        churn.append(sum(s not in next_s for s in prev_s) / len(prev_s))
        change.append(1 - SequenceMatcher(None, note_words(prev), note_words(nxt),
                                          autojunk=False).ratio())
    ever: set[str] = set()
    for note in notes:
        ever |= resolver.note_segments(note)
    final = resolver.note_segments(final_note)
    dropped = ever - final
    return {
        "draft_updates": len(churn),
        "sentence_churn": _mean(churn),
        "text_change": _mean(change),
        "segments_ever_cited": len(ever),
        "segments_dropped": len(dropped) if notes else None,
        "segments_dropped_share": round(len(dropped) / len(ever), 4) if ever else None,
    }


def traceability(final_note: dict[str, Any], resolver: CitationResolver) -> dict[str, Any]:
    sentences = note_sentences(final_note)
    citations = [str(c) for s in sentences for c in s.get("citations") or []]
    grounded = [bool(resolver.sentence_segments(s)) for s in sentences]
    kinds = [resolver.kind(c) for c in citations]
    cited = resolver.note_segments(final_note)
    return {
        "sentences": len(sentences),
        "cited_sentence_share": round(sum(grounded) / len(grounded), 4) if grounded else None,
        "unresolved_citation_share": (
            round(kinds.count("unresolved") / len(kinds), 4) if kinds else None
        ),
        "wrong_speaker_citation_share": (
            round(kinds.count("wrong_speaker") / len(kinds), 4) if kinds else None
        ),
        "transcript_coverage": round(len(cited) / len(resolver.segments), 4) if resolver.segments else None,
    }


def freshness(summary: dict[str, Any], segment_count: int) -> dict[str, Any]:
    never = summary.get("segments_never_in_draft")
    return {
        "draft_lag_s_p50": summary.get("draft_lag_s_p50"),
        "draft_lag_s_p95": summary.get("draft_lag_s_p95"),
        "ticks_during_visit": summary.get("ticks_during_visit"),
        "kept_up_ratio": summary.get("kept_up_ratio"),
        "segments_never_in_draft_share": (
            round(never / segment_count, 4) if never is not None and segment_count else None
        ),
    }


def visit_metrics(visit: dict[str, Any], segment_ids: list[str]) -> dict[str, Any]:
    snapshot = visit.get("strategy_snapshot") or {}
    facts = snapshot.get("facts") or []
    resolver = CitationResolver(segment_ids, facts)
    final_note = visit.get("final_note") or {}
    row = {"case_id": visit["case_id"], "strategy": visit["strategy"]}
    row.update(freshness(visit.get("summary") or {}, len(segment_ids)))
    row.update(stability(visit.get("draft_versions") or [], final_note, resolver))
    row.update(traceability(final_note, resolver))
    row["superseded_facts"] = (
        sum(f.get("status") == "superseded" for f in facts) if facts else None
    )
    return row

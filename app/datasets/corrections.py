"""Correction augmentation: insert a scripted patient self-correction.

The rule is deterministic so every strategy sees the same visit:

1. Find a patient segment in the first 70% of the visit that states a
   duration with an exact quantity ("three days", "2 weeks"). Ages
   ("19 years old"), frequencies ("three times a week") and vague amounts
   ("a few days", "a week"), range ends ("two or three days") and patient
   questions are skipped. Phrases with a duration cue
   ("for", "past", "last", "about", "ago") are preferred; otherwise the
   first usable phrase is taken.
2. Choose a different value with the same unit (n -> 2n, 1 -> 3).
3. Insert a patient segment at least `delay_seconds` later, after the turn
   that ends there: "Sorry, I misspoke earlier. Where I said three days,
   it's actually six days." The delay makes sure a draft was updated with the
   original value before the correction arrives (the default interval
   trigger is 30 s).
4. Later segments that repeat the original phrase are rewritten to the new
   value, as if the doctor had heard the correction. Mentions before the
   correction stay.
5. Shift the timestamps of all later segments by the inserted turn.

The correction spec records the expected final value, so correction accuracy
can be scored without a human. The reference note still holds the original
value, so augmented copies are scored on correction accuracy only.
"""

from __future__ import annotations

import re
from dataclasses import replace

from app.domain import CanonicalTranscript, TranscriptSegment

from .cases import EvalCase

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
}
WORDS_FOR = {value: word for word, value in NUMBER_WORDS.items()}
# Frequencies ("three times a week") and the upper end of ranges ("two or three days").
SKIP_BEFORE = re.compile(r"\b(times?|once|twice|per|every|each|or|to)\s+$", re.IGNORECASE)
CUE_BEFORE = re.compile(r"\b(for|past|last|about|around|almost|nearly|over)\s+(the\s+)?(past\s+|last\s+)?$",
                        re.IGNORECASE)
CUE_AFTER = re.compile(r"^\s+(ago|now)\b", re.IGNORECASE)
UNITS = ("hour", "day", "week", "month", "year")
DURATION = re.compile(
    r"\b(?P<qty>\d{1,2}|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")"
    r"\s+(?P<unit>" + "|".join(UNITS) + r")s?\b(?!\s+old)",
    re.IGNORECASE,
)
INSERTED_ID = "pc1"


def parse_quantity(text: str) -> int | None:
    text = text.lower()
    if text.isdigit():
        return int(text)
    return NUMBER_WORDS.get(text)


def phrase(quantity: int, unit: str) -> str:
    unit = unit.lower()
    word = WORDS_FOR.get(quantity, str(quantity))
    return f"{word} {unit}" if quantity == 1 else f"{word} {unit}s"


def corrected_quantity(quantity: int) -> int:
    return 3 if quantity == 1 else quantity * 2


def find_candidate(transcript: CanonicalTranscript, window: float = 0.7):
    """Return (segment index, regex match) of the duration to correct, or None.

    A phrase with a duration cue wins; otherwise the first usable phrase.
    """
    if not transcript.segments:
        return None
    end_time = max(segment.end for segment in transcript.segments)
    fallback = None
    for index, segment in enumerate(transcript.segments):
        if (segment.speaker_role != "patient" or segment.end > end_time * window
                or segment.text.rstrip().endswith("?")):
            continue
        for match in DURATION.finditer(segment.text):
            quantity = parse_quantity(match.group("qty"))
            before = segment.text[: match.start()][-30:]
            after = segment.text[match.end():][:10]
            if quantity is None or not 1 <= quantity <= 20 or SKIP_BEFORE.search(before):
                continue
            if CUE_BEFORE.search(before) or CUE_AFTER.match(after):
                return index, match
            if fallback is None:
                fallback = (index, match)
    return fallback


def augment(
    transcript: CanonicalTranscript,
    *,
    delay_seconds: float = 45.0,
    words_per_second: float = 2.5,
    gap_seconds: float = 0.4,
) -> tuple[CanonicalTranscript, dict] | None:
    found = find_candidate(transcript)
    if found is None:
        return None
    index, match = found
    segments = list(transcript.segments)
    source = segments[index]
    original = match.group(0)
    quantity = parse_quantity(match.group("qty"))
    unit = match.group("unit").lower()
    new_value = phrase(corrected_quantity(quantity), unit)

    # Insert after the first later turn that ends at least delay_seconds after the source.
    anchor = None
    for later in range(index + 1, len(segments)):
        if segments[later].end >= source.end + delay_seconds:
            anchor = later
            break
    if anchor is None:
        return None

    text = f"Sorry, I misspoke earlier. Where I said {original}, it's actually {new_value}."
    start = round(segments[anchor].end + gap_seconds, 3)
    duration = max(len(text.split()) / words_per_second, 0.5)
    inserted = TranscriptSegment(INSERTED_ID, start, round(start + duration, 3),
                                 "patient", "patient", text)
    shift = duration + 2 * gap_seconds
    pattern = re.compile(r"\b" + re.escape(original) + r"\b", re.IGNORECASE)
    rewritten = 0
    shifted = []
    for later in segments[anchor + 1:]:
        new_text, count = pattern.subn(new_value, later.text)
        rewritten += count
        shifted.append(replace(later, text=new_text,
                               start=round(later.start + shift, 3),
                               end=round(later.end + shift, 3)))
    question = next(
        (segments[i].text for i in range(index - 1, -1, -1) if segments[i].speaker_role == "doctor"),
        "",
    )
    spec = {
        "kind": "duration",
        "segment_id": source.segment_id,
        "segment_text": source.text,
        "preceding_doctor_turn": question,
        "original": original,
        "corrected": new_value,
        "inserted_segment_id": INSERTED_ID,
        "inserted_after": segments[anchor].segment_id,
        "inserted_text": text,
        "inserted_at_s": start,
        "later_mentions_rewritten": rewritten,
    }
    metadata = dict(transcript.metadata)
    metadata["correction"] = {key: spec[key] for key in ("segment_id", "original", "corrected",
                                                         "inserted_segment_id")}
    augmented = CanonicalTranscript(
        session_id=transcript.session_id,
        source=transcript.source,
        language=transcript.language,
        duration_seconds=round(transcript.duration_seconds + shift, 3),
        segments=segments[: anchor + 1] + [inserted] + shifted,
        metadata=metadata,
    )
    return augmented, spec


def augment_case(case: EvalCase, **options) -> EvalCase | None:
    result = augment(case.transcript, **options)
    if result is None:
        return None
    transcript, spec = result
    case_id = f"{case.case_id}__corr"
    transcript.session_id = case_id
    return EvalCase(
        case_id=case_id,
        dataset=case.dataset,
        split=f"{case.split}_corr",
        transcript=transcript,
        reference_note=case.reference_note,
        correction=spec,
        metadata={**case.metadata, "augmented_from": case.case_id},
    )

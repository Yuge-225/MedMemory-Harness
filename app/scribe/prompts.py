"""Prompt text shared by strategies.

Layout rule: fixed instructions first, the append-only transcript next,
changing state after it, and the per-tick task last. The transcript rendered
at one tick is then a prefix of the one rendered at the next tick, which lets
the server reuse its prefix cache.
"""

from __future__ import annotations

NOTE_RULES = """\
You are a clinical scribe drafting a SOAP note from a doctor-patient conversation.
The conversation may still be in progress.

Rules:
- Use only information stated in the transcript. Do not invent examination findings,
  tests, diagnoses, medications, or plans.
- Keep negations explicit: a symptom the patient denies is written as denied.
- When a speaker corrects an earlier statement, use only the corrected value.
- Write one clinical fact per short sentence.
- Every sentence cites the transcript segment IDs that support it, copied exactly
  from the square brackets (for example "p012"). Never invent IDs.
- Leave a section as an empty list when nothing in the transcript supports it.

Return JSON with keys "subjective", "objective", "assessment", "plan". Each key holds a
list of objects {"text": "...", "citations": ["<segment id>", ...]}."""

FULL_NOTE_TASK = (
    "Write the complete SOAP note for the conversation above, following the rules."
)


def full_transcript_messages(transcript_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": NOTE_RULES},
        {
            "role": "user",
            "content": f"TRANSCRIPT\n{transcript_text}\n\nTASK\n{FULL_NOTE_TASK}",
        },
    ]

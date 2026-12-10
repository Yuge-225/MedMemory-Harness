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


# ---------------------------------------------------------------------------
# S1 Rolling Draft: the previous draft is the only memory.
# ---------------------------------------------------------------------------

ROLLING_TASK = """\
Update the CURRENT DRAFT using the NEW TRANSCRIPT segments.
- Keep every existing sentence and its citations unless the new segments change it.
- Add new facts from the new segments; apply corrections and denials they contain.
- EARLIER CONTEXT is shown only to make the new segments understandable; its content
  is already reflected in the draft.
Return the complete updated note."""


def rolling_draft_messages(
    draft_json: str, earlier_text: str, new_text: str
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": NOTE_RULES},
        {
            "role": "user",
            "content": (
                f"CURRENT DRAFT (JSON)\n{draft_json}\n\n"
                f"EARLIER CONTEXT\n{earlier_text or '(none)'}\n\n"
                f"NEW TRANSCRIPT\n{new_text}\n\n"
                f"TASK\n{ROLLING_TASK}"
            ),
        },
    ]


# Shared by S2 and S3: where facts come from. In many visits the doctor
# dictates the examination, results, assessment and plan in a few long turns,
# so a rule that only counts the patient's answers loses most of them.
FACT_SOURCES = """\
- A doctor's question alone is not a fact; the patient's answer is.
- What the doctor states is a fact too: vital signs and examination findings
  (vital_sign, exam_finding), test and imaging results (test_result), diagnoses and
  impressions, including "I think you have X" or "most likely X" (diagnosis), and
  everything the doctor orders, prescribes, recommends, refers or schedules (plan_item).
- When the doctor names a problem in the assessment or plan ("for your first problem,
  your X", "so for the X, ..."), record X as a diagnosis, even if X is already recorded
  as a symptom, exam finding or past history. Record the plan for it as plan_item facts.
- A long doctor turn usually holds many facts. Record each one separately."""


# ---------------------------------------------------------------------------
# S2 Fact Pipeline (Mem0-style): call 1 extracts memory operations,
# code applies them, call 2 rewrites only the affected note sections.
# ---------------------------------------------------------------------------

EXTRACT_RULES = """\
You maintain a structured record of clinical facts while a doctor-patient
conversation is in progress. Read the NEW SEGMENTS and return the operations
needed to keep CURRENT FACTS correct.

A fact is (entity_type, entity, attribute, value, polarity).
- entity_type: one of symptom, medication, allergy, past_history, family_history,
  social_history, vital_sign, exam_finding, test_result, diagnosis, plan_item.
  Use medication for drugs the patient already takes and plan_item for anything the
  doctor recommends, prescribes, orders or schedules.
- entity: the specific thing, in short lowercase clinical words ("dysuria",
  "clindamycin", "blood pressure", "urinary tract infection", "nitrofurantoin").
- attribute: what is said about it: presence, onset, duration, severity, location,
  character, frequency, dose, reaction, value, course, instruction, or another
  short word. Use presence when the statement is only that it exists or not.
- value: the stated value in short words ("3 days", "sharp", "81 mg daily"); empty
  for presence.
- polarity: present, denied (the patient says no / does not have it), or uncertain.

Operations:
- ADD: a new fact. Set fact_id to "".
- UPDATE: a statement corrects or changes an active fact. Set fact_id to that fact's
  ID and give the new value or polarity.
- NEGATE: an active fact is retracted or denied. Set fact_id to that fact's ID.
- NOOP: the new segments contain nothing clinically relevant. Return one NOOP.

Rules:
- Use only what the NEW SEGMENTS state. EARLIER CONTEXT only explains them.
- Every operation except NOOP cites the segment IDs that state it in "evidence".
""" + FACT_SOURCES + """
- One operation per fact. Different symptoms are different entities."""

EXTRACT_TASK = "Return the operations for the NEW SEGMENTS."

OPERATIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["ADD", "UPDATE", "NEGATE", "NOOP"]},
                    "fact_id": {"type": "string"},
                    "entity_type": {"type": "string"},
                    "entity": {"type": "string"},
                    "attribute": {"type": "string"},
                    "value": {"type": "string"},
                    "polarity": {"type": "string", "enum": ["present", "denied", "uncertain"]},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "op", "fact_id", "entity_type", "entity", "attribute",
                    "value", "polarity", "evidence",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["operations"],
    "additionalProperties": False,
}


def extract_messages(
    facts_text: str, earlier_text: str, new_text: str
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": EXTRACT_RULES},
        {
            "role": "user",
            "content": (
                f"CURRENT FACTS\n{facts_text}\n\n"
                f"EARLIER CONTEXT\n{earlier_text or '(none)'}\n\n"
                f"NEW SEGMENTS\n{new_text}\n\n"
                f"TASK\n{EXTRACT_TASK}"
            ),
        },
    ]


SECTION_TASK = """\
Rewrite only these note sections: {sections}.
Write them from the ACTIVE FACTS. Each fact line ends with the segment IDs to cite.
- Cover every active fact of these sections.
- Write clinical sentences as a clinician would write them in a SOAP note, for example
  "Right knee pain for one week, worse with walking." or "Assessment: lateral ligament
  strain of the right knee." Never copy the fact fields literally ("knee pain present").
- Facts about the same thing may share one sentence; it cites all their segment IDs.
- Write denied facts as denied. Do not mention superseded values.
Return JSON with exactly the keys {sections}."""


def section_messages(
    facts_text: str, recent_text: str, current_sections: str, sections: list[str]
) -> list[dict[str, str]]:
    names = ", ".join(sections)
    return [
        {"role": "system", "content": NOTE_RULES},
        {
            "role": "user",
            "content": (
                f"ACTIVE FACTS\n{facts_text}\n\n"
                f"RECENT TRANSCRIPT\n{recent_text or '(none)'}\n\n"
                f"CURRENT TEXT OF THESE SECTIONS\n{current_sections}\n\n"
                f"TASK\n{SECTION_TASK.format(sections=names)}"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# S3 Self-editing Agent (MemGPT/Letta-style): the model edits its own memory
# and the note through tools, over several steps per update.
# ---------------------------------------------------------------------------

AGENT_RULES = """\
You are a clinical scribe agent working while a doctor-patient conversation is in
progress. You keep two things up to date with tools: a record of clinical facts and
a SOAP note. Each update you receive NEW SEGMENTS of the transcript.

Facts are (entity_type, entity, attribute, value, polarity).
- entity_type: one of symptom, medication, allergy, past_history, family_history,
  social_history, vital_sign, exam_finding, test_result, diagnosis, plan_item.
  Use medication for drugs the patient already takes and plan_item for anything the
  doctor recommends, prescribes, orders or schedules.
- entity: short lowercase clinical words. attribute: presence, onset, duration,
  severity, location, character, frequency, dose, reaction, value, course,
  instruction, or another short word. polarity: present, denied or uncertain.

Tools:
- fact_add: record one or more new facts (including denied findings, with polarity
  "denied"). Put all new facts of a step in one call.
- fact_update: correct or change an active fact by its fact_id.
- fact_negate: mark an active fact as denied or retracted by its fact_id.
- transcript_search: find earlier transcript segments by keywords when you need to
  check something said before.
- note_append: add new sentences to the end of a section; existing sentences stay.
  Use it for new information.
- note_rewrite_section: replace a WHOLE section. The sentences you send become the
  entire section, so include every existing sentence that should stay. Use it to
  correct or remove sentences. After fact_update or fact_negate the tool result lists
  note sentences that cite the old value: rewrite them so the note never keeps a
  superseded value.
- done: finish this update.

Rules:
- Use only what the transcript states.
""" + FACT_SOURCES + """
- Every fact and every note sentence cites the segment IDs that support it, copied
  exactly from the square brackets. Never invent IDs.
- Write one clinical fact per short note sentence. Write denied facts as denied.
  Never mention superseded values.
- If the new segments contain nothing clinically relevant, call done immediately.
- Be efficient: call several tools in one step when you can."""

AGENT_TASK = (
    "Update the facts and the note for the NEW SEGMENTS using the tools, then call done."
)

AGENT_FINAL_TASK = (
    "These are the last segments of the visit. Record their facts, then make sure the "
    "note covers every active fact in its section: examination findings and results in "
    "objective, diagnoses in assessment, orders and instructions in plan. Then call done."
)


def agent_messages(
    facts_text: str, note_json: str, earlier_text: str, new_text: str, final: bool = False
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": AGENT_RULES},
        {
            "role": "user",
            "content": (
                f"CURRENT FACTS\n{facts_text}\n\n"
                f"CURRENT NOTE (JSON)\n{note_json}\n\n"
                f"EARLIER CONTEXT\n{earlier_text or '(none)'}\n\n"
                f"NEW SEGMENTS\n{new_text}\n\n"
                f"TASK\n{AGENT_FINAL_TASK if final else AGENT_TASK}"
            ),
        },
    ]

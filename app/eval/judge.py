"""LLM judge for note quality (gpt-oss-120b in the experiments).

Four judgements, each one JSON-schema call:

- facts       split the reference note into atomic facts (once per case, cached)
- recall      for each reference fact: is it supported, contradicted or missing in the note?
              Grounded in two passes: pass 1 must cite the note sentence IDs behind a
              supported/contradicted label (labels without a valid citation become
              missing); pass 2 re-judges each such fact against only the cited
              sentences, which is the label that counts.
- support     for each note sentence: is it supported, unsupported or contradicted by the transcript?
- correction  for a correction-augmented visit: does the note keep the corrected value,
              the original value, both, or neither?

The judge never sees which strategy wrote the note.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.scribe.llm import LLMClient, LLMError, LLMRequest
from app.scribe.note import SECTIONS

RECALL_LABELS = ("supported", "contradicted", "missing")
SUPPORT_LABELS = ("supported", "unsupported", "contradicted")
CORRECTION_LABELS = ("corrected", "original", "both", "neither")
FACT_SECTIONS = SECTIONS + ("other",)

JUDGE_SYSTEM = (
    "You are a careful clinical documentation reviewer. You compare clinical notes with "
    "reference notes and visit transcripts. Judge meaning, not wording: abbreviations, "
    "synonyms and paraphrases count as the same fact (for example '3/7' means three days, "
    "'nil' or 'denies' means absent). Answer only with JSON that matches the schema."
)

FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "section": {"type": "string", "enum": list(FACT_SECTIONS)},
                },
                "required": ["text", "section"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["facts"],
    "additionalProperties": False,
}


def _labels_schema(key: str, labels: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "judgments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        key: {"type": "string"},
                        "label": {"type": "string", "enum": list(labels)},
                        "reason": {"type": "string"},
                    },
                    "required": [key, "label", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["judgments"],
        "additionalProperties": False,
    }


RECALL_SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact_id": {"type": "string"},
                    "label": {"type": "string", "enum": list(RECALL_LABELS)},
                    "note_sentences": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["fact_id", "label", "note_sentences", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["judgments"],
    "additionalProperties": False,
}
VERIFY_SCHEMA = _labels_schema("check_id", RECALL_LABELS)
SUPPORT_SCHEMA = _labels_schema("sentence_id", SUPPORT_LABELS)
CORRECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(CORRECTION_LABELS)},
        "quote": {"type": "string"},
    },
    "required": ["label", "quote"],
    "additionalProperties": False,
}

FACTS_TASK = (
    "Split the reference note into atomic clinical facts.\n"
    "- One claim per fact, written as a short self-contained sentence that names its subject "
    "(for example 'Dysuria for three days.', 'No fever.', 'Prescribed nitrofurantoin for three days.').\n"
    "- Keep negative findings as separate facts.\n"
    "- Skip headings, boilerplate, signatures and statements with no clinical content.\n"
    "- section is where the fact belongs in a SOAP note: subjective (history, symptoms, "
    "medications, allergies, social and family history), objective (vitals, exam, results), "
    "assessment (diagnoses and impressions) or plan; use other only if none fits."
)
RECALL_TASK = (
    "For every reference fact, decide how the candidate note covers it:\n"
    "- supported: the note states the same fact (same meaning; wording may differ; extra "
    "detail is fine)\n"
    "- contradicted: the note states something incompatible (wrong value, wrong polarity, "
    "wrong side or drug)\n"
    "- missing: the note does not mention it\n"
    "note_sentences lists the IDs of the note sentences (S1, S2, ...) that state the fact or "
    "the incompatible claim. A supported or contradicted label must cite at least one; for "
    "missing it is empty. Do not infer a fact from the reference fact itself: if no note "
    "sentence says it, it is missing.\n"
    "Return one judgment per fact_id, in order, with a short reason."
)
VERIFY_TASK = (
    "Each check pairs one reference fact with the note sentences said to cover it. Using "
    "only those sentences, decide:\n"
    "- supported: the sentences state the same fact (same meaning; wording may differ)\n"
    "- contradicted: the sentences state something incompatible with the fact\n"
    "- missing: the sentences do not state the fact\n"
    "Return one judgment per check_id, in order, with a short reason."
)
SUPPORT_TASK = (
    "For every note sentence, decide whether the visit transcript supports it:\n"
    "- supported: every clinical claim in the sentence is stated or clearly implied in the transcript\n"
    "- unsupported: the sentence adds a clinical claim the transcript does not contain\n"
    "- contradicted: the sentence conflicts with the transcript, taking corrections in the "
    "transcript into account (the later statement wins)\n"
    "Return one judgment per sentence_id, in order, with a short reason."
)
CORRECTION_TASK = (
    "During the visit the patient first gave one value and later corrected it. Decide which "
    "value the note states for this item:\n"
    "- corrected: only the corrected value\n"
    "- original: only the original value\n"
    "- both: both values appear as current facts for this item\n"
    "- neither: the note does not state a value for this item\n"
    "quote is the note text you based the label on (empty for neither)."
)


@dataclass(slots=True)
class JudgeResult:
    value: Any
    call: dict[str, Any] | None
    error: str | None = None


def note_sentences(note: dict[str, Any]) -> list[dict[str, str]]:
    """Number note sentences S1, S2, ... in section order."""
    sentences = []
    for section in SECTIONS:
        for item in note.get(section, []) or []:
            text = str(item.get("text", "")).strip()
            if text:
                sentences.append({"sentence_id": f"S{len(sentences) + 1}", "section": section,
                                  "text": text})
    return sentences


def render_numbered_note(note: dict[str, Any]) -> str:
    """The note with the sentence IDs that recall judgments cite."""
    lines, current = [], None
    for sentence in note_sentences(note):
        if sentence["section"] != current:
            current = sentence["section"]
            lines.append(f"{current.upper()}:")
        lines.append(f"{sentence['sentence_id']}: {sentence['text']}")
    return "\n".join(lines) if lines else "(empty note)"


def render_note(note: dict[str, Any]) -> str:
    lines = []
    for section in SECTIONS:
        lines.append(f"{section.upper()}:")
        for item in note.get(section, []) or []:
            text = str(item.get("text", "")).strip()
            if text:
                lines.append(f"- {text}")
    return "\n".join(lines)


def _chunks(items: list[Any], size: int) -> list[list[Any]]:
    return [items[index:index + size] for index in range(0, len(items), size)] or [[]]


class Judge:
    def __init__(self, llm: LLMClient, *, max_tokens: int = 8192, batch_size: int = 25) -> None:
        self.llm = llm
        self.max_tokens = max_tokens
        self.batch_size = batch_size

    def _call(self, purpose: str, user: str, schema: dict[str, Any], name: str) -> JudgeResult:
        request = LLMRequest(
            purpose=purpose,
            messages=[{"role": "system", "content": JUDGE_SYSTEM},
                      {"role": "user", "content": user}],
            json_schema=schema,
            schema_name=name,
            max_tokens=self.max_tokens,
        )
        try:
            response = self.llm.complete(request)
            record = response.record.to_dict() if response.record else None
            return JudgeResult(response.json(), record)
        except LLMError as exc:
            return JudgeResult(None, exc.record.to_dict(), str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            return JudgeResult(None, None, f"invalid JSON: {exc}")

    def reference_facts(self, reference_note: str) -> JudgeResult:
        result = self._call("judge.facts", f"{FACTS_TASK}\n\nREFERENCE NOTE:\n{reference_note}",
                            FACTS_SCHEMA, "reference_facts")
        if result.error:
            return result
        facts = []
        for item in (result.value or {}).get("facts", []):
            text = str(item.get("text", "")).strip()
            if text:
                section = item.get("section") if item.get("section") in FACT_SECTIONS else "other"
                facts.append({"fact_id": f"F{len(facts) + 1}", "text": text, "section": section})
        if not facts:
            return JudgeResult(None, result.call, "judge returned no facts")
        return JudgeResult(facts, result.call)

    def _labelled(self, purpose: str, task: str, context: str, items: list[dict[str, str]],
                  key: str, labels: tuple[str, ...], schema: dict[str, Any],
                  extra: tuple[str, ...] = ()) -> JudgeResult:
        """Label items in batches. Items the judge skipped are asked again once."""
        judgments: dict[str, dict[str, Any]] = {}
        calls, errors = [], []

        def ask(batch: list[dict[str, str]]) -> None:
            listing = "\n".join(f"{item[key]}: {item['text']}" for item in batch)
            result = self._call(purpose, f"{task}\n\n{context}\n\nITEMS:\n{listing}", schema, purpose)
            calls.append(result.call)
            if result.error:
                errors.append(result.error)
                return
            wanted = {item[key] for item in batch}
            for judgment in (result.value or {}).get("judgments", []):
                item_id = str(judgment.get(key, ""))
                if item_id in wanted and judgment.get("label") in labels:
                    judgments[item_id] = {"label": judgment["label"],
                                          "reason": str(judgment.get("reason", "")),
                                          **{name: judgment.get(name) for name in extra}}

        for batch in _chunks(items, self.batch_size):
            if batch:
                ask(batch)
        skipped = [item for item in items if item[key] not in judgments]
        if skipped and len(skipped) < len(items):
            for batch in _chunks(skipped, self.batch_size):
                if batch:
                    ask(batch)
        empty = {"label": None, "reason": "", **{name: None for name in extra}}
        rows = [{**item, **judgments.get(item[key], empty)} for item in items]
        return JudgeResult(rows, {"calls": calls}, "; ".join(errors) or None)

    def recall(self, note: dict[str, Any], facts: list[dict[str, str]]) -> JudgeResult:
        sentences = {s["sentence_id"]: s["text"] for s in note_sentences(note)}
        first = self._labelled("judge.recall", RECALL_TASK,
                               f"CANDIDATE NOTE:\n{render_numbered_note(note)}", facts, "fact_id",
                               RECALL_LABELS, RECALL_SCHEMA, extra=("note_sentences",))
        rows, checks = [], []
        for row in first.value or []:
            cited = [str(i) for i in (row.pop("note_sentences", None) or []) if str(i) in sentences]
            row = {**row, "pass1_label": row["label"], "note_sentences": cited, "grounding": None}
            if row["label"] in ("supported", "contradicted"):
                if not cited:
                    row.update(label="missing", grounding="no_valid_citation")
                else:
                    checks.append({"check_id": f"C{len(checks) + 1}", "fact_id": row["fact_id"],
                                   "text": f"FACT: {row['text']} | NOTE: " + " ".join(
                                       f"[{i}] {sentences[i]}" for i in cited)})
            rows.append(row)
        if not checks:
            return JudgeResult(rows, first.call, first.error)

        second = self._labelled("judge.recall_verify", VERIFY_TASK, "Judge each check below.",
                                checks, "check_id", RECALL_LABELS, VERIFY_SCHEMA)
        verdicts = {check["fact_id"]: check for check in second.value or []}
        for row in rows:
            verdict = verdicts.get(row["fact_id"])
            if verdict is None:
                continue
            if verdict["label"] is None:
                row.update(label=None, grounding="verify_unjudged")
            else:
                row["grounding"] = "verified" if verdict["label"] == row["label"] else "changed_by_verify"
                row.update(label=verdict["label"], verify_reason=verdict["reason"])
        calls = {"calls": (first.call or {}).get("calls", []) + (second.call or {}).get("calls", [])}
        error = "; ".join(e for e in (first.error, second.error) if e) or None
        return JudgeResult(rows, calls, error)

    def support(self, note: dict[str, Any], transcript_text: str) -> JudgeResult:
        context = f"TRANSCRIPT:\n{transcript_text}"
        return self._labelled("judge.support", SUPPORT_TASK, context, note_sentences(note),
                              "sentence_id", SUPPORT_LABELS, SUPPORT_SCHEMA)

    def correction(self, note: dict[str, Any], spec: dict[str, Any]) -> JudgeResult:
        user = (
            f"{CORRECTION_TASK}\n\n"
            f"Doctor asked: {spec.get('preceding_doctor_turn', '')}\n"
            f"Patient first said: {spec['segment_text']}\n"
            f"Original value: {spec['original']}\n"
            f"Later correction: {spec['inserted_text']}\n"
            f"Corrected value: {spec['corrected']}\n\n"
            f"NOTE:\n{render_note(note)}"
        )
        result = self._call("judge.correction", user, CORRECTION_SCHEMA, "correction")
        if result.error:
            return result
        value = result.value or {}
        if value.get("label") not in CORRECTION_LABELS:
            return JudgeResult(None, result.call, "invalid correction label")
        return JudgeResult({"label": value["label"], "quote": str(value.get("quote", ""))}, result.call)


def fake_judge_responder(request: LLMRequest) -> str:
    """Deterministic stand-in for offline pipeline tests. Its labels mean nothing."""
    prompt = request.messages[-1]["content"]
    if request.purpose == "judge.facts":
        note = prompt.split("REFERENCE NOTE:\n", 1)[-1]
        lines = [line.strip(" -\t") for line in note.splitlines() if len(line.strip()) > 3]
        return json.dumps({"facts": [{"text": line, "section": "other"} for line in lines[:20]]})
    if request.purpose in ("judge.recall", "judge.support", "judge.recall_verify"):
        key = {"judge.recall": "fact_id", "judge.support": "sentence_id",
               "judge.recall_verify": "check_id"}[request.purpose]
        items = prompt.split("ITEMS:\n", 1)[-1].splitlines()
        judgments = []
        for line in items:
            if ":" not in line:
                continue
            judgment = {key: line.split(":", 1)[0], "label": "supported", "reason": "fake"}
            if key == "fact_id":  # cite the first note sentence, if there is one
                judgment["note_sentences"] = ["S1"] if "\nS1: " in prompt else []
            judgments.append(judgment)
        return json.dumps({"judgments": judgments})
    if request.purpose == "judge.correction":
        corrected = prompt.split("Corrected value: ", 1)[-1].split("\n", 1)[0].lower()
        note = prompt.split("NOTE:\n", 1)[-1].lower()
        return json.dumps({"label": "corrected" if corrected in note else "neither", "quote": ""})
    raise ValueError(f"Unexpected judge purpose {request.purpose}")

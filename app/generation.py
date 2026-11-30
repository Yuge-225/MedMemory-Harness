from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from .config import Settings
from .domain import ClinicalNote, ContextPackage


class NoteGenerator(ABC):
    name: str
    version: str

    @abstractmethod
    def generate(self, context: ContextPackage) -> ClinicalNote:
        raise NotImplementedError

    def run_metadata(self) -> dict[str, Any]:
        return {}


class DeterministicNoteGenerator(NoteGenerator):
    """Pipeline placeholder. Replace with an LLM-backed implementation later."""

    name = "deterministic-placeholder"
    version = "1"

    def generate(self, context: ContextPackage) -> ClinicalNote:
        source = context.context_text.strip()
        if not source:
            source = "No transcript content was available."
        return ClinicalNote(
            subjective=source,
            objective="Not established by the current pipeline placeholder.",
            assessment="Not established by the current pipeline placeholder.",
            plan="Clinician review required.",
            evidence_map=[
                {
                    "claim": source,
                    "segment_ids": context.evidence_segments,
                }
            ],
        )


CLINICAL_NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "subjective": {"type": "string"},
        "objective": {"type": "string"},
        "assessment": {"type": "string"},
        "plan": {"type": "string"},
        "evidence_map": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "segment_ids": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 2,
                        "items": {"type": "string"},
                    },
                },
                "required": ["claim", "segment_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["subjective", "objective", "assessment", "plan", "evidence_map"],
    "additionalProperties": False,
}


class StructuredOutputError(RuntimeError):
    """A measured model request completed but did not yield valid structured output."""

    def __init__(
        self,
        message: str,
        *,
        failure_class: str,
        generation_metadata: dict[str, Any],
    ):
        super().__init__(message)
        self.failure_class = failure_class
        self.generation_metadata = generation_metadata
        self.metrics: dict[str, Any] = {}


class OpenAINoteGenerator(NoteGenerator):
    name = "openai-responses"
    version = "1"

    def __init__(self, api_key: str, model: str, reasoning_effort: str = "low"):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._last_metadata: dict[str, Any] = {}

    def generate(self, context: ContextPackage) -> ClinicalNote:
        instructions = (
            "You generate a draft SOAP clinical note for a research prototype. "
            "Use only facts present in the supplied context. Preserve uncertainty, "
            "negation, and corrections. Do not invent examination findings, diagnoses, "
            "tests, or treatments. Use an empty string when a SOAP section has no "
            "supporting evidence. For evidence_map, cite only segment IDs explicitly "
            "present in the context. A clinician must review the result."
        )
        request: dict[str, Any] = dict(
            model=self.model,
            reasoning={"effort": self.reasoning_effort},
            input=[
                {"role": "system", "content": instructions},
                {
                    "role": "user",
                    "content": (
                        f"Task: {context.task}\n"
                        f"Memory strategy: {context.strategy}\n"
                        "Context:\n"
                        f"{context.context_text}"
                    ),
                },
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "clinical_note",
                    "strict": True,
                    "schema": CLINICAL_NOTE_SCHEMA,
                }
            },
        )
        max_output_tokens = context.token_accounting.get("max_output_tokens")
        if max_output_tokens is not None:
            request["max_output_tokens"] = int(max_output_tokens)
        response = self.client.responses.create(**request)
        if not response.output_text:
            raise RuntimeError("The note model returned no structured output.")
        payload = json.loads(response.output_text)
        usage = getattr(response, "usage", None)
        self._last_metadata = {
            "response_id": response.id,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "usage": usage.model_dump() if usage is not None else None,
        }
        return ClinicalNote(
            subjective=payload["subjective"],
            objective=payload["objective"],
            assessment=payload["assessment"],
            plan=payload["plan"],
            evidence_map=payload["evidence_map"],
        )

    def run_metadata(self) -> dict[str, Any]:
        return dict(self._last_metadata)


def build_note_generator(settings: Settings) -> NoteGenerator:
    provider = settings.note_provider.lower()
    if provider == "auto":
        provider = "openai" if settings.openai_api_key else "deterministic"
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "MEDMEMORY_NOTE_PROVIDER=openai requires OPENAI_API_KEY. "
                "Use MEDMEMORY_NOTE_PROVIDER=deterministic for offline pipeline tests."
            )
        return OpenAINoteGenerator(
            api_key=settings.openai_api_key,
            model=settings.note_model,
            reasoning_effort=settings.note_reasoning_effort,
        )
    if provider == "deterministic":
        return DeterministicNoteGenerator()
    if provider == "vllm":
        from .backends.vllm import VLLMNoteGenerator

        return VLLMNoteGenerator(
            base_url=settings.vllm_base_url,
            model=settings.note_model,
            api_key=settings.vllm_api_key,
            timeout_seconds=settings.vllm_timeout_seconds,
            metrics_url=settings.vllm_metrics_url,
            enable_gpu_sampling=settings.vllm_enable_gpu_sampling,
            gpu_device_index=settings.vllm_gpu_device_index,
            gpu_telemetry_url=settings.vllm_gpu_telemetry_url,
            gpu_telemetry_token=settings.vllm_gpu_telemetry_token,
            gpu_telemetry_interval_seconds=(
                settings.vllm_gpu_telemetry_interval_seconds
            ),
        )
    raise RuntimeError(
        f"Unknown note provider '{settings.note_provider}'. "
        "Use auto, openai, vllm, or deterministic."
    )

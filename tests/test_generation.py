import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.domain import ContextPackage
from app.generation import DeterministicNoteGenerator, build_note_generator


def make_settings(*, note_provider: str, api_key: str | None = None) -> Settings:
    return Settings(
        data_dir=Path(tempfile.gettempdir()),
        asr_provider="unavailable",
        whisper_model="small.en",
        whisper_device="cpu",
        whisper_compute_type="int8",
        note_provider=note_provider,
        note_model="gpt-5.6-terra",
        note_reasoning_effort="low",
        openai_api_key=api_key,
    )


class NoteGeneratorFactoryTests(unittest.TestCase):
    def test_deterministic_generator_uses_common_evidence_schema(self):
        note = DeterministicNoteGenerator().generate(
            ContextPackage(
                session_id="session",
                strategy="test",
                task="generate_soap_note",
                context_text="Patient reports a cough.",
                evidence_segments=["seg_0000"],
            )
        )
        self.assertEqual(
            set(note.evidence_map[0]),
            {"claim", "segment_ids"},
        )

    def test_auto_without_api_key_uses_offline_generator(self):
        generator = build_note_generator(make_settings(note_provider="auto"))
        self.assertIsInstance(generator, DeterministicNoteGenerator)

    def test_openai_without_api_key_fails_at_startup(self):
        with self.assertRaisesRegex(RuntimeError, "requires OPENAI_API_KEY"):
            build_note_generator(make_settings(note_provider="openai"))

    def test_vllm_provider_builds_without_contacting_server(self):
        generator = build_note_generator(make_settings(note_provider="vllm"))
        self.assertEqual(generator.name, "vllm-openai-compatible")


if __name__ == "__main__":
    unittest.main()

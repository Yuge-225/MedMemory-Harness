import unittest

from app.domain import TranscriptSegment
from app.memory.base import render_segment
from app.memory.strategies import (
    AppendOnlyStructuredMemory,
    FullTranscriptMemory,
    RollingWindowMemory,
)


def segment(index: int) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=f"seg_{index:04d}",
        start=float(index),
        end=float(index + 1),
        speaker_id="SPEAKER_00",
        speaker_role="patient",
        text=f"statement {index}",
    )


class MemoryStrategyTests(unittest.TestCase):
    def test_rendered_segment_exposes_canonical_id(self):
        rendered = render_segment(segment(0))

        self.assertIn("segment_id=seg_0000", rendered)
        self.assertIn("time=", rendered)

    def test_full_transcript_keeps_every_segment(self):
        memory = FullTranscriptMemory()
        memory.initialize("session_test")
        memory.update([segment(0), segment(1)])
        context = memory.compile_context("generate_soap_note")
        self.assertEqual(context.evidence_segments, ["seg_0000", "seg_0001"])

    def test_rolling_window_discards_old_segments(self):
        memory = RollingWindowMemory(window_size=2)
        memory.initialize("session_test")
        memory.update([segment(0), segment(1), segment(2)])
        context = memory.compile_context("generate_soap_note")
        self.assertEqual(context.evidence_segments, ["seg_0001", "seg_0002"])

    def test_append_only_memory_preserves_evidence(self):
        memory = AppendOnlyStructuredMemory()
        memory.initialize("session_test")
        memory.update([segment(3)])
        context = memory.compile_context("generate_soap_note")
        self.assertEqual(context.structured_facts[0]["evidence_segment"], "seg_0003")


if __name__ == "__main__":
    unittest.main()

import unittest

from app.context import ContextBudget, RegexTokenCounter, compare_prefixes
from app.context.facts import FactLedger
from app.domain import TranscriptSegment
from app.memory.strategies import (
    CorrectionAwareStructuredMemory,
    RollingSummaryMemory,
    StablePrefixLedgerMemory,
    TokenSlidingWindowMemory,
)


def segment(index: int, text: str, role: str = "patient") -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=f"seg_{index:04d}",
        start=float(index),
        end=float(index + 1),
        speaker_id=role.upper(),
        speaker_role=role,
        text=text,
    )


class FactLedgerTests(unittest.TestCase):
    def test_correction_and_confirmation_resolve_to_latest_active_value(self):
        ledger = FactLedger()
        ledger.ingest(segment(0, "I take aspirin 325 milligrams."))
        ledger.ingest(segment(1, "Actually, it is the 81 milligram tablet."))
        ledger.ingest(segment(2, "Aspirin 81 milligrams daily is confirmed.", "doctor"))

        self.assertEqual(
            [record.relation for record in ledger.records],
            ["asserts", "supersedes", "confirms"],
        )
        active = ledger.active_facts()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["key"], "medication_dose:aspirin")
        self.assertEqual(active[0]["value"], "81 mg")
        self.assertEqual(active[0]["source_segment_ids"], ["seg_0001", "seg_0002"])


class ContextPolicyTests(unittest.TestCase):
    def setUp(self):
        self.counter = RegexTokenCounter()
        self.budget = ContextBudget(
            max_input_tokens=256,
            max_output_tokens=64,
            overflow_policy="error",
        )

    def test_stable_ledger_appends_correction_without_invalidating_prefix(self):
        memory = StablePrefixLedgerMemory()
        memory.initialize("session")
        memory.update([segment(0, "I take aspirin 325 milligrams.")])
        first = memory.compile_context(
            "generate_soap_note", budget=self.budget, token_counter=self.counter
        )
        memory.update([segment(1, "Actually, it is the 81 milligram tablet.")])
        second = memory.compile_context(
            "generate_soap_note", budget=self.budget, token_counter=self.counter
        )

        stability = compare_prefixes(first.context_text, second.context_text, self.counter)
        self.assertEqual(stability.shared_prefix_tokens, stability.previous_tokens)
        self.assertEqual(stability.invalidated_tokens, 0)
        self.assertIn("SUPERSEDES", second.context_text)

    def test_active_state_rewrites_corrected_value(self):
        memory = CorrectionAwareStructuredMemory()
        memory.initialize("session")
        memory.update([segment(0, "I take aspirin 325 milligrams.")])
        first = memory.compile_context(
            "generate_soap_note", budget=self.budget, token_counter=self.counter
        )
        memory.update([segment(1, "Actually, it is the 81 milligram tablet.")])
        second = memory.compile_context(
            "generate_soap_note", budget=self.budget, token_counter=self.counter
        )

        stability = compare_prefixes(first.context_text, second.context_text, self.counter)
        self.assertGreater(stability.invalidated_tokens, 0)
        self.assertNotIn("325 mg", second.context_text)
        self.assertIn("81 mg", second.context_text)

    def test_token_sliding_window_keeps_newest_segments(self):
        memory = TokenSlidingWindowMemory()
        memory.initialize("session")
        for index in range(4):
            memory.update([segment(index, "one two three four five six")])
        context = memory.compile_context(
            "generate_soap_note",
            budget=ContextBudget(
                max_input_tokens=22,
                max_output_tokens=8,
                overflow_policy="error",
            ),
            token_counter=self.counter,
        )

        self.assertTrue(context.token_accounting["truncated"])
        self.assertEqual(context.evidence_segments[-1], "seg_0003")
        self.assertNotIn("seg_0000", context.evidence_segments)

    def test_rolling_summary_rewrites_prefix_after_recent_window_fills(self):
        memory = RollingSummaryMemory(recent_segments=4)
        memory.initialize("session")
        for index in range(4):
            memory.update([segment(index, f"statement number {index}")])
        before = memory.compile_context(
            "generate_soap_note", budget=self.budget, token_counter=self.counter
        )
        memory.update([segment(4, "statement number 4")])
        after = memory.compile_context(
            "generate_soap_note", budget=self.budget, token_counter=self.counter
        )

        stability = compare_prefixes(before.context_text, after.context_text, self.counter)
        self.assertGreater(stability.invalidated_tokens, 0)
        self.assertIn("[ROLLING SUMMARY]", after.context_text)


if __name__ == "__main__":
    unittest.main()

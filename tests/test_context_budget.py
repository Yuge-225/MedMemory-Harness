import unittest

from app.context import (
    ContextBudget,
    ContextBudgetExceeded,
    RegexTokenCounter,
    select_context_items,
)
from app.domain import TranscriptSegment
from app.memory.strategies import FullTranscriptMemory


class ContextBudgetTests(unittest.TestCase):
    def test_drop_oldest_keeps_newest_items_within_budget(self):
        counter = RegexTokenCounter()
        selection = select_context_items(
            ["one two", "three four"],
            lambda item: item,
            token_counter=counter,
            budget=ContextBudget(
                max_input_tokens=3,
                max_output_tokens=4,
                overflow_policy="drop_oldest",
            ),
        )

        self.assertEqual(selection.items, ("three four",))
        self.assertLessEqual(selection.token_accounting["used_context_tokens"], 3)
        self.assertEqual(selection.token_accounting["dropped_items"], 1)
        self.assertTrue(selection.token_accounting["truncated"])

    def test_strict_budget_raises_on_overflow(self):
        with self.assertRaises(ContextBudgetExceeded):
            select_context_items(
                ["one two three"],
                lambda item: item,
                token_counter=RegexTokenCounter(),
                budget=ContextBudget(
                    max_input_tokens=2,
                    max_output_tokens=4,
                    overflow_policy="error",
                ),
            )

    def test_reserved_instruction_tokens_reduce_available_context(self):
        budget = ContextBudget(
            max_input_tokens=100,
            max_output_tokens=50,
            reserved_instruction_tokens=25,
        )
        self.assertEqual(budget.available_context_tokens, 75)

    def test_memory_strategy_reports_token_accounting_and_selected_evidence(self):
        memory = FullTranscriptMemory()
        memory.initialize("session_budget")
        for index in range(3):
            memory.update(
                [
                    TranscriptSegment(
                        segment_id=f"seg_{index:04d}",
                        start=float(index),
                        end=float(index + 1),
                        speaker_id="PATIENT",
                        speaker_role="patient",
                        text="one two three four five six",
                    )
                ]
            )

        context = memory.compile_context(
            "generate_soap_note",
            budget=ContextBudget(
                max_input_tokens=22,
                max_output_tokens=8,
                overflow_policy="drop_oldest",
            ),
            token_counter=RegexTokenCounter(),
        )

        self.assertLessEqual(context.token_accounting["used_context_tokens"], 22)
        self.assertTrue(context.token_accounting["truncated"])
        self.assertEqual(context.evidence_segments[-1], "seg_0002")
        self.assertNotIn("seg_0000", context.evidence_segments)

    def test_budget_requires_token_counter(self):
        with self.assertRaisesRegex(ValueError, "token counter"):
            select_context_items(
                ["value"],
                lambda item: item,
                budget=ContextBudget(max_input_tokens=10, max_output_tokens=5),
            )


if __name__ == "__main__":
    unittest.main()

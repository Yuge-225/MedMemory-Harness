import unittest

from app.eval.realtime import CitationResolver, stability, traceability, visit_metrics


def note(*texts_and_citations, section="subjective"):
    return {section: [{"text": text, "citations": list(cites)} for text, cites in texts_and_citations]}


class CitationResolverTests(unittest.TestCase):
    def test_resolves_segments_directly_and_facts_through_evidence(self):
        resolver = CitationResolver(
            ["d001", "p002"],
            [{"fact_id": "f_0001", "evidence": ["p002", "x999"]}],
        )
        self.assertEqual(resolver.resolve("d001"), {"d001"})
        self.assertEqual(resolver.resolve("f_0001"), {"p002"})
        self.assertEqual(resolver.resolve("f_0404"), set())

    def test_wrong_speaker_prefix_resolves_by_line_number(self):
        resolver = CitationResolver(["d001", "p002"])
        self.assertEqual(resolver.kind("d002"), "wrong_speaker")
        self.assertEqual(resolver.resolve("d002"), {"p002"})
        self.assertEqual(resolver.kind("d099"), "unresolved")


class StabilityTests(unittest.TestCase):
    def test_churn_counts_sentences_not_kept_word_for_word(self):
        resolver = CitationResolver(["d001", "p002", "p003"])
        drafts = [
            {"tick": 0, "note": {}},
            {"tick": 1, "note": note(("Cough for two days.", ["p002"]), ("No fever.", ["p003"]))},
            {"tick": 2, "note": note(("Cough for two days.", ["p002"]), ("Denies fever.", ["p003"]))},
        ]
        result = stability(drafts, drafts[-1]["note"], resolver)
        self.assertEqual(result["draft_updates"], 1)
        self.assertEqual(result["sentence_churn"], 0.5)
        self.assertGreater(result["text_change"], 0)
        self.assertEqual(result["segments_dropped"], 0)

    def test_segments_cited_earlier_but_not_in_final_note_are_dropped(self):
        resolver = CitationResolver(["d001", "p002", "p003"])
        drafts = [
            {"tick": 1, "note": note(("Cough.", ["p002"]), ("Smokes.", ["p003"]))},
            {"tick": 2, "note": note(("Cough.", ["p002"]))},
        ]
        result = stability(drafts, drafts[-1]["note"], resolver)
        self.assertEqual(result["segments_dropped"], 1)
        self.assertEqual(result["segments_dropped_share"], 0.5)

    def test_single_draft_has_no_updates(self):
        resolver = CitationResolver(["p002"])
        drafts = [{"tick": 1, "note": note(("Cough.", ["p002"]))}]
        result = stability(drafts, drafts[0]["note"], resolver)
        self.assertEqual(result["draft_updates"], 0)
        self.assertIsNone(result["sentence_churn"])


class TraceabilityTests(unittest.TestCase):
    def test_counts_grounded_sentences_and_unresolved_citations(self):
        resolver = CitationResolver(["d001", "p002", "p003", "p004"],
                                    [{"fact_id": "f_0001", "evidence": ["p003"]}])
        final = note(("Cough.", ["p002"]), ("Fever.", ["f_0001"]), ("Rash.", ["zzz"]), ("Plan.", []))
        result = traceability(final, resolver)
        self.assertEqual(result["sentences"], 4)
        self.assertEqual(result["cited_sentence_share"], 0.5)
        self.assertEqual(result["unresolved_citation_share"], round(1 / 3, 4))
        self.assertEqual(result["transcript_coverage"], 0.5)


class VisitMetricsTests(unittest.TestCase):
    def test_combines_summary_drafts_and_fact_snapshot(self):
        visit = {
            "case_id": "c1", "strategy": "s2_facts",
            "summary": {"draft_lag_s_p50": 12.0, "segments_never_in_draft": 1, "ticks_during_visit": 2},
            "draft_versions": [{"tick": 1, "note": note(("Cough.", ["f_0001"]))}],
            "final_note": note(("Cough.", ["f_0001"])),
            "strategy_snapshot": {"facts": [
                {"fact_id": "f_0001", "evidence": ["p002"], "status": "active"},
                {"fact_id": "f_0000", "evidence": ["p002"], "status": "superseded"},
            ]},
        }
        row = visit_metrics(visit, ["d001", "p002"])
        self.assertEqual(row["draft_lag_s_p50"], 12.0)
        self.assertEqual(row["segments_never_in_draft_share"], 0.5)
        self.assertEqual(row["cited_sentence_share"], 1.0)
        self.assertEqual(row["superseded_facts"], 1)


if __name__ == "__main__":
    unittest.main()

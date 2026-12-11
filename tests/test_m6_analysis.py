import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("m6_analysis", SCRIPTS / "m6_analysis.py")
m6 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m6)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class SubsetTests(unittest.TestCase):
    def test_names_aci_split_and_primock(self):
        self.assertEqual(m6.subset("aci_test2_D2N137__corr"), "aci_test2")
        self.assertEqual(m6.subset("aci_test1_D2N001"), "aci_test1")
        self.assertEqual(m6.subset("pm57_day1_consultation09"), "pm57")


class LoadValuesTests(unittest.TestCase):
    def test_pools_evals_and_keeps_corrections_and_s0_post_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "e1" / "scores.jsonl", [
                {"case_id": "aci_test1_D2N001", "strategy": "s1_rolling",
                 "scores": {"fact_recall": 0.7, "unsupported_rate": 0.02},
                 "system": {"prompt_tokens": 100}},
            ])
            write_jsonl(root / "e2" / "scores.jsonl", [
                {"case_id": "aci_test2_D2N137", "strategy": "s1_rolling",
                 "scores": {"fact_recall": 0.5}, "system": {"prompt_tokens": 200}},
                {"case_id": "aci_test2_D2N137__corr", "strategy": "s1_rolling",
                 "scores": {"correction_ok": 1.0, "unsupported_rate": 0.1},
                 "system": {"prompt_tokens": 999}},
            ])
            write_jsonl(root / "rt.jsonl", [
                {"case_id": "aci_test2_D2N137", "strategy": "s0_post",
                 "draft_lag_s_p50": 290, "sentence_churn": 0.0},
                {"case_id": "aci_test2_D2N137__corr", "strategy": "s1_rolling",
                 "draft_lag_s_p50": 20},
            ])
            values = m6.load_values([root / "e1", root / "e2"], [root / "rt.jsonl"])
        self.assertEqual(len(values["fact_recall"]), 2)
        self.assertEqual(values["correction_ok"], {("aci_test2_D2N137__corr", "s1_rolling"): 1.0})
        # Correction copies feed only correction_ok, not tokens or unsupported sentences.
        self.assertNotIn(("aci_test2_D2N137__corr", "s1_rolling"), values["prompt_tokens"])
        self.assertNotIn(("aci_test2_D2N137__corr", "s1_rolling"), values["unsupported_rate"])
        self.assertEqual(values["draft_lag_s_p50"], {("aci_test2_D2N137", "s0_post"): 290})
        self.assertNotIn("sentence_churn", values)


class SummaryTests(unittest.TestCase):
    def test_mean_ci_brackets_the_mean(self):
        mean, lo, hi = m6.mean_ci([0.2, 0.4, 0.6, 0.8], random.Random(0))
        self.assertAlmostEqual(mean, 0.5)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)

    def test_by_subset_splits_means(self):
        values = {"fact_recall": {("aci_test1_a", "s1_rolling"): 0.6, ("aci_test2_b", "s1_rolling"): 0.8,
                                  ("aci_test2_c", "s1_rolling"): 0.6}}
        rows = m6.by_subset(values, "fact_recall")
        self.assertEqual(rows["aci_test1"]["s1_rolling"], (0.6, 1))
        self.assertAlmostEqual(rows["aci_test2"]["s1_rolling"][0], 0.7)


if __name__ == "__main__":
    unittest.main()

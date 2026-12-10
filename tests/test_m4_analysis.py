import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "m4_analysis", Path(__file__).resolve().parents[1] / "scripts" / "m4_analysis.py")
m4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m4)


class HolmTests(unittest.TestCase):
    def test_adjusts_in_rank_order_and_stays_monotone(self):
        self.assertEqual(m4.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_caps_at_one(self):
        self.assertEqual(m4.holm([0.6, 0.9]), [1.0, 1.0])


class ParetoTests(unittest.TestCase):
    def test_keeps_points_no_other_point_dominates(self):
        result = {
            "fact_recall": {"means": {"s0_post": 0.7, "s1_rolling": 0.68, "s2_facts": 0.5}},
            "prompt_tokens": {"means": {"s0_post": 2000, "s1_rolling": 14000, "s2_facts": 1000}},
        }
        self.assertEqual(sorted(m4.pareto(result, "prompt_tokens")), ["s0_post", "s2_facts"])


class CompareTests(unittest.TestCase):
    def test_clear_loser_is_worse_and_close_one_ties(self):
        values = {name: {} for name in m4.METRICS}
        for i in range(30):
            case = f"c{i}"
            values["fact_recall"][(case, "s0_post")] = 0.70 + (i % 3) * 0.01
            values["fact_recall"][(case, "s1_rolling")] = 0.70 + ((i + 1) % 3) * 0.01
            values["fact_recall"][(case, "s2_facts")] = 0.40 + (i % 3) * 0.01
        for name in m4.METRICS:
            if name != "fact_recall":
                values[name] = {(f"c{i}", "s0_post"): 1.0 for i in range(3)} | \
                               {(f"c{i}", "s1_rolling"): 1.0 for i in range(3)}
        result = m4.compare(values)
        tiers = {s: c["tier"] for s, c in result["fact_recall"]["vs_best"].items()}
        self.assertEqual(tiers["s2_facts"], "worse")
        self.assertEqual(tiers[[s for s in tiers if s != "s2_facts"][0]], "tie")


if __name__ == "__main__":
    unittest.main()

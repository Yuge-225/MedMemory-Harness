import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.datasets import EvalCase, save_case_set
from app.datasets.cases import load_transcript
from app.playground import PlaygroundData, create_app

ROOT = Path(__file__).resolve().parents[1]


class PlaygroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        transcript = load_transcript(ROOT / "examples" / "sample_transcript.json")
        save_case_set(base / "cases" / "demo", [
            EvalCase("demo_case", "demo", "test", transcript, "Reference note text."),
        ], {"set": "demo"})
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_replay.py"), "--llm", "fake",
             "--strategies", "s0_full,s2_facts", "--output-root", str(base / "runs"),
             str(base / "cases" / "demo" / "transcripts" / "demo_case.json")],
            check=True, capture_output=True, cwd=ROOT,
        )
        cls.client = TestClient(create_app(PlaygroundData(base / "runs", base / "eval")))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_runs_cases_and_case_detail(self):
        runs = self.client.get("/api/playground/runs").json()
        self.assertEqual(len(runs), 1)
        run_id = runs[0]["run_id"]
        self.assertEqual(runs[0]["visits"], 2)

        cases = self.client.get(f"/api/playground/runs/{run_id}/cases").json()
        self.assertEqual(cases[0]["case_id"], "demo_case")
        self.assertEqual(set(cases[0]["strategies"]), {"s0_full", "s2_facts"})
        self.assertEqual(cases[0]["dataset"], "demo")

        detail = self.client.get(f"/api/playground/runs/{run_id}/cases/demo_case").json()
        self.assertEqual(detail["reference"]["reference_note"], "Reference note text.")
        self.assertTrue(detail["transcript"]["segments"])
        s2 = detail["visits"]["s2_facts"]
        self.assertIsInstance(s2["facts"], list)
        self.assertEqual(len(s2["ticks"]), len(s2["draft_versions"]))
        self.assertIsNone(detail["evaluation"])

    def test_rejects_unsafe_ids_and_unknown_cases(self):
        run_id = self.client.get("/api/playground/runs").json()[0]["run_id"]
        self.assertEqual(self.client.get("/api/playground/runs/..%2F..%2Fetc/cases").status_code, 404)
        self.assertEqual(self.client.get("/api/playground/runs/bad$id/cases").status_code, 400)
        self.assertEqual(self.client.get(f"/api/playground/runs/{run_id}/cases/nope").status_code, 404)

    def test_index_page_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Scribe Playground", response.text)


if __name__ == "__main__":
    unittest.main()

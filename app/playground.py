"""Playground: browse replayed visits and compare strategies side by side.

Read-only over files the scripts already write:

    results/scribe/<run_id>/   replay runs (scripts/run_replay.py)
    results/eval/<eval_id>/    judge results (scripts/run_eval.py), optional
    data/eval/<set>/           transcripts and references (scripts/prepare_eval_data.py)

Nothing here calls a model. Start it with scripts/run_playground.py, or open
/playground on the main app.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
TICK_KEYS = ("index", "reason", "fire_time_s", "segment_count", "new_segments", "wall_ms", "status",
             "error", "memory_ops", "sections_changed", "kept_up", "details", "llm_calls")


class PlaygroundData:
    def __init__(self, runs_root: Path, eval_root: Path, project_root: Path = ROOT) -> None:
        self.runs_root = runs_root
        self.eval_root = eval_root
        self.project_root = project_root

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _check(identifier: str) -> str:
        if not SAFE_ID.match(identifier):
            raise HTTPException(status_code=400, detail="invalid identifier")
        return identifier

    @staticmethod
    def _read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def _run_dir(self, run_id: str) -> Path:
        path = self.runs_root / self._check(run_id)
        if not (path / "manifest.json").exists():
            raise HTTPException(status_code=404, detail="run not found")
        return path

    def _resolve(self, raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.project_root / path

    # -- runs ------------------------------------------------------------
    def runs(self) -> list[dict[str, Any]]:
        runs = []
        for manifest_path in sorted(self.runs_root.glob("*/manifest.json"), reverse=True):
            manifest = self._read(manifest_path)
            visits = list((manifest_path.parent / "visits").glob("*.json"))
            runs.append({
                "run_id": manifest_path.parent.name,
                "started_at": manifest.get("started_at"),
                "status": manifest.get("status"),
                "llm": manifest.get("llm"),
                "model": manifest.get("model"),
                "workers": manifest.get("workers", 1),
                "strategies": manifest.get("strategies", []),
                "visits": len(visits),
                "evaluations": [e["eval_id"] for e in self._evals_for(manifest_path.parent.name)],
            })
        return runs

    def _evals_for(self, run_id: str) -> list[dict[str, Any]]:
        found = []
        for manifest_path in sorted(self.eval_root.glob("*/manifest.json"), reverse=True):
            manifest = self._read(manifest_path)
            if any(Path(run).name == run_id for run in manifest.get("runs", [])):
                found.append({"eval_id": manifest_path.parent.name, "dir": manifest_path.parent,
                              "judge": manifest.get("judge"), "judge_model": manifest.get("judge_model")})
        return found

    def _transcript_paths(self, run_dir: Path) -> dict[str, Path]:
        manifest = self._read(run_dir / "manifest.json")
        return {Path(raw).stem: self._resolve(raw) for raw in manifest.get("transcripts", [])}

    def cases(self, run_id: str) -> list[dict[str, Any]]:
        run_dir = self._run_dir(run_id)
        by_case: dict[str, dict[str, Any]] = {}
        summary_path = run_dir / "summary.jsonl"
        rows = [json.loads(line) for line in summary_path.read_text().splitlines() if line.strip()] \
            if summary_path.exists() else []
        for row in rows:
            entry = by_case.setdefault(row["case_id"], {"case_id": row["case_id"], "strategies": {}})
            entry["strategies"][row["strategy"]] = {
                key: row.get(key) for key in ("ticks", "failed_ticks", "note_ready_ms", "tick_wall_ms_p95",
                                              "prompt_tokens", "reasoning_tokens", "final_sentences")
            }
        transcripts = self._transcript_paths(run_dir)
        for entry in by_case.values():
            reference = self._reference(transcripts.get(entry["case_id"]))
            entry["dataset"] = reference.get("dataset") if reference else None
            entry["correction"] = bool(reference and reference.get("correction"))
        return sorted(by_case.values(), key=lambda item: item["case_id"])

    # -- one case ----------------------------------------------------------
    @staticmethod
    def _reference(transcript_path: Path | None) -> dict[str, Any] | None:
        if transcript_path is None:
            return None
        path = transcript_path.parent.parent / "references" / transcript_path.name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def case(self, run_id: str, case_id: str) -> dict[str, Any]:
        run_dir = self._run_dir(run_id)
        self._check(case_id)
        visits = {}
        for path in sorted((run_dir / "visits").glob(f"{case_id}__*.json")):
            visit = self._read(path)
            if visit.get("case_id") != case_id:
                continue
            visits[visit["strategy"]] = {
                "strategy": visit["strategy"],
                "live": visit.get("live", True),
                "model": visit.get("model"),
                "summary": visit.get("summary", {}),
                "ticks": [{key: tick.get(key) for key in TICK_KEYS} for tick in visit.get("ticks", [])],
                "draft_versions": visit.get("draft_versions", []),
                "final_note": visit.get("final_note", {}),
                "facts": (visit.get("strategy_snapshot") or {}).get("facts"),
            }
        if not visits:
            raise HTTPException(status_code=404, detail="case not found in this run")

        transcript_path = self._transcript_paths(run_dir).get(case_id)
        transcript = None
        if transcript_path and transcript_path.exists():
            raw = self._read(transcript_path)
            transcript = {"segments": raw.get("segments", []),
                          "duration_s": raw.get("duration_seconds"),
                          "timing": (raw.get("metadata") or {}).get("timing", {"source": "dataset"})}
        if transcript and not any(seg.get("end") for seg in transcript["segments"]):
            transcript["segments"] = _estimate_times(transcript["segments"])

        evaluation = {}
        evals = self._evals_for(run_id)
        if evals:
            latest = evals[0]
            for strategy in visits:
                path = latest["dir"] / "visits" / f"{case_id}__{strategy}.json"
                if path.exists():
                    judged = self._read(path)
                    evaluation[strategy] = {key: judged.get(key) for key in
                                            ("scores", "recall", "support", "correction", "errors")}
            evaluation = {"eval_id": latest["eval_id"], "judge_model": latest["judge_model"],
                          "judge": latest["judge"], "visits": evaluation}
        return {
            "run_id": run_id,
            "case_id": case_id,
            "transcript": transcript,
            "reference": self._reference(transcript_path),
            "visits": visits,
            "evaluation": evaluation or None,
        }


def _estimate_times(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same estimate as app.scribe.trigger.ensure_timestamps (2.5 words/s, 0.4 s gap)."""
    clock, timed = 0.0, []
    for segment in segments:
        duration = max(len(str(segment.get("text", "")).split()) / 2.5, 0.5)
        timed.append({**segment, "start": round(clock, 3), "end": round(clock + duration, 3)})
        clock += duration + 0.4
    return timed


def build_router(data: PlaygroundData) -> APIRouter:
    router = APIRouter(prefix="/api/playground")

    @router.get("/runs")
    def list_runs() -> list[dict[str, Any]]:
        return data.runs()

    @router.get("/runs/{run_id}/cases")
    def list_cases(run_id: str) -> list[dict[str, Any]]:
        return data.cases(run_id)

    @router.get("/runs/{run_id}/cases/{case_id}")
    def get_case(run_id: str, case_id: str) -> dict[str, Any]:
        return data.case(run_id, case_id)

    return router


@lru_cache(maxsize=1)
def default_data() -> PlaygroundData:
    return PlaygroundData(ROOT / "results" / "scribe", ROOT / "results" / "eval")


def create_app(data: PlaygroundData | None = None) -> FastAPI:
    app = FastAPI(title="MedMemory Scribe Playground")
    app.include_router(build_router(data or default_data()))
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "playground.html")

    return app

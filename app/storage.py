from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class SessionStore:
    def __init__(self, data_dir: Path):
        self.sessions_dir = data_dir / "sessions"
        self.live_dir = data_dir / "live"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.live_dir.mkdir(parents=True, exist_ok=True)

    def session_dir(self, session_id: str) -> Path:
        path = self.sessions_dir / session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(self, session_id: str, name: str, value: dict[str, Any]) -> Path:
        path = self.session_dir(session_id) / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
        return path

    def read_json(self, session_id: str, name: str) -> dict[str, Any]:
        path = self.session_dir(session_id) / name
        if not path.exists():
            raise FileNotFoundError(path)
        return json.loads(path.read_text(encoding="utf-8"))
    def save_bytes(self, session_id: str, name: str, payload: bytes) -> Path:
        path = self.session_dir(session_id) / name
        path.write_bytes(payload)
        return path

    def run_path(self, session_id: str, run_id: str) -> Path:
        path = self.session_dir(session_id) / "runs"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{run_id}.json"

    def write_run(self, session_id: str, run_id: str, value: dict[str, Any]) -> Path:
        path = self.run_path(session_id, run_id)
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def read_run(self, session_id: str, run_id: str) -> dict[str, Any]:
        path = self.run_path(session_id, run_id)
        if not path.exists():
            raise FileNotFoundError(path)
        return json.loads(path.read_text(encoding="utf-8"))

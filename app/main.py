from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT, load_settings
from .domain import CanonicalTranscript
from .generation import build_note_generator
from .memory import MEMORY_STRATEGIES
from .pipeline import PipelineRunner
from .playground import build_router as build_playground_router
from .playground import default_data as playground_data
from .storage import SessionStore
from .transcription import ASRUnavailableError, build_asr_provider


settings = load_settings()
store = SessionStore(settings.data_dir)
asr = build_asr_provider(settings)
runner = PipelineRunner(store, build_note_generator(settings))

app = FastAPI(title="MedMemory Pipeline", version="0.1.0")
static_dir = PROJECT_ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")
app.include_router(build_playground_router(playground_data()))


class TranscriptPayload(BaseModel):
    source: str = "dataset"
    language: str = "en"
    duration_seconds: float = 0.0
    segments: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunPayload(BaseModel):
    strategy: str
    task: str = "generate_soap_note"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/playground")
def playground() -> FileResponse:
    return FileResponse(static_dir / "playground.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "asr_provider": asr.name,
        "note_generator": runner.note_generator.name,
        "note_model": getattr(runner.note_generator, "model", None),
    }


@app.get("/api/memory-strategies")
def memory_strategies() -> dict[str, list[str]]:
    return {"strategies": sorted(MEMORY_STRATEGIES)}


@app.post("/api/sessions")
def create_session() -> dict[str, Any]:
    session_id = f"session_{uuid.uuid4().hex[:12]}"
    record = {
        "session_id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "created",
    }
    store.write_json(session_id, "session.json", record)
    return record


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    try:
        session = store.read_json(session_id, "session.json")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    try:
        session["transcript"] = store.read_json(session_id, "transcript.json")
    except FileNotFoundError:
        session["transcript"] = None
    return session


@app.post("/api/sessions/{session_id}/transcript")
def ingest_transcript(session_id: str, payload: TranscriptPayload) -> dict[str, Any]:
    try:
        store.read_json(session_id, "session.json")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc

    transcript = CanonicalTranscript.from_dict(
        {
            "session_id": session_id,
            **payload.model_dump(),
        }
    )
    store.write_json(session_id, "transcript.json", transcript.to_dict())
    return transcript.to_dict()


@app.post("/api/sessions/{session_id}/audio")
async def upload_audio(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        store.read_json(session_id, "session.json")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc

    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    payload = await file.read()
    audio_path = store.save_bytes(session_id, f"audio{suffix}", payload)
    try:
        transcript = await asyncio.to_thread(
            asr.transcribe,
            audio_path,
            session_id,
            "audio_upload",
        )
    except ASRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    store.write_json(session_id, "transcript.json", transcript.to_dict())
    return transcript.to_dict()


@app.websocket("/api/sessions/{session_id}/live")
async def live_recording(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    preview_path = store.live_dir / f"{session_id}-preview.webm"
    try:
        while True:
            snapshot = await websocket.receive_bytes()
            preview_path.write_bytes(snapshot)
            if asr.name == "unavailable":
                await websocket.send_json(
                    {
                        "type": "preview_unavailable",
                        "message": "Audio received. Configure faster-whisper for live preview.",
                        "bytes_received": len(snapshot),
                    }
                )
                continue
            try:
                transcript = await asyncio.to_thread(
                    asr.transcribe,
                    preview_path,
                    session_id,
                    "live_preview",
                )
                await websocket.send_json(
                    {
                        "type": "partial_transcript",
                        "is_final": False,
                        "segments": [segment.to_dict() for segment in transcript.segments],
                    }
                )
            except Exception as exc:
                await websocket.send_json(
                    {"type": "preview_error", "message": str(exc)}
                )
    except WebSocketDisconnect:
        return


@app.post("/api/sessions/{session_id}/runs")
def create_run(session_id: str, payload: RunPayload) -> dict[str, Any]:
    try:
        transcript = CanonicalTranscript.from_dict(
            store.read_json(session_id, "transcript.json")
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail="Canonical transcript is not available") from exc
    try:
        return runner.run(transcript, payload.strategy, payload.task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/sessions/{session_id}/runs/{run_id}")
def get_run(session_id: str, run_id: str) -> dict[str, Any]:
    try:
        return store.read_run(session_id, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc

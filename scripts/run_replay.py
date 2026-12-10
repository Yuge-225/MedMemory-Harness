#!/usr/bin/env python3
"""Replay canonical transcripts through the scribe engine.

Offline (no GPU, deterministic fake model):
    python3 scripts/run_replay.py --llm fake --strategies s0_post,s0_full \
        examples/synthetic_stress_transcript.json

Against a vLLM server running gpt-oss-20b:
    export MEDMEMORY_VLLM_API_KEY=...
    python3 scripts/run_replay.py --llm openai --base-url http://HOST:8000/v1 \
        --model openai/gpt-oss-20b --strategies s0_post,s0_full transcripts/*.json

Each run writes results/scribe/<run_id>/ with manifest.json, summary.jsonl
and one JSON per (case, strategy) under visits/.

--workers N replays N visits at once (one visit's ticks stay sequential).
Concurrent visits share the GPU, so per-tick latency then includes queueing:
use --workers 1 for latency measurements and N > 1 for quality runs.
--resume <run_dir> continues an interrupted run and skips finished visits.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.domain import CanonicalTranscript  # noqa: E402
from app.scribe import ScribeEngine, TriggerConfig  # noqa: E402
from app.scribe.llm import FakeLLM, OpenAICompatibleClient  # noqa: E402
from app.scribe.strategies import STRATEGIES, build_strategy  # noqa: E402


def load_transcript(path: Path) -> CanonicalTranscript:
    value = json.loads(path.read_text())
    value.setdefault("session_id", path.stem)
    return CanonicalTranscript.from_dict(value)


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_llm(args: argparse.Namespace):
    if args.llm == "fake":
        return FakeLLM()
    return OpenAICompatibleClient(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get(args.api_key_env, "EMPTY"),
        reasoning_effort=args.reasoning_effort or None,
        temperature=args.temperature,
        timeout_seconds=args.timeout,
        reasoning_via=args.reasoning_via,
        structured_output=not args.no_schema,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transcripts", nargs="+", type=Path)
    parser.add_argument("--strategies", default="s0_post,s0_full",
                        help=f"comma-separated, from: {', '.join(sorted(STRATEGIES))}")
    parser.add_argument("--llm", choices=["fake", "openai"], default="fake")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--api-key-env", default="MEDMEMORY_VLLM_API_KEY")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--reasoning-via", choices=["param", "system"], default="param",
                        help="send reasoning effort as a request field or a system-prompt line")
    parser.add_argument("--no-schema", action="store_true",
                        help="do not send response_format; rely on the prompt and JSON parsing")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="seconds per model call; long outputs at 8192 tokens need more than 120")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--s3-max-steps", type=int, default=None,
                        help="S3 step cap per update (default: the strategy's own)")
    parser.add_argument("--s3-final-extra-steps", type=int, default=None,
                        help="extra S3 steps at the final update (default: the strategy's own)")
    parser.add_argument("--label", default="",
                        help="free-text tag stored in the manifest, e.g. s3_steps_12")
    parser.add_argument("--pause-seconds", type=float, default=2.0)
    parser.add_argument("--min-new-segments", type=int, default=3)
    parser.add_argument("--max-interval-seconds", type=float, default=30.0)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "scribe")
    parser.add_argument("--workers", type=int, default=1, help="visits replayed concurrently")
    parser.add_argument("--resume", type=Path, help="existing run directory to continue")
    args = parser.parse_args()

    strategy_names = [name.strip() for name in args.strategies.split(",") if name.strip()]
    for name in strategy_names:
        if name not in STRATEGIES:
            parser.error(f"unknown strategy {name}")
    trigger = TriggerConfig(args.pause_seconds, args.min_new_segments, args.max_interval_seconds)
    s3_options = {key: value for key, value in (("max_steps", args.s3_max_steps),
                                                ("final_extra_steps", args.s3_final_extra_steps))
                  if value is not None}

    def strategy_options(name: str) -> dict:
        return {"max_tokens": args.max_tokens, **(s3_options if name == "s3_agent" else {})}
    llm = build_llm(args)

    if args.resume:
        out_dir = args.resume
        run_id = out_dir.name
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = args.output_root / run_id
    (out_dir / "visits").mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "llm": args.llm,
        "model": args.model if args.llm == "openai" else None,
        "base_url": args.base_url if args.llm == "openai" else None,
        "reasoning_effort": args.reasoning_effort if args.llm == "openai" else None,
        "reasoning_via": args.reasoning_via if args.llm == "openai" else None,
        "structured_output": (not args.no_schema) if args.llm == "openai" else None,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "s3_options": s3_options,
        "label": args.label,
        "trigger": trigger.to_dict(),
        "strategies": strategy_names,
        "transcripts": [str(path) for path in args.transcripts],
        "workers": args.workers,
        "status": "running",
    }
    if args.resume and (out_dir / "manifest.json").exists():
        # Keep the original manifest and log each resume with its own commit,
        # so visits replayed later under different code stay traceable.
        previous = json.loads((out_dir / "manifest.json").read_text())
        resumes = previous.get("resumes", [])
        resumes.append({key: manifest[key] for key in ("started_at", "git_commit", "strategies",
                                                       "workers", "max_tokens", "s3_options")})
        manifest = {**previous, "resumes": resumes, "status": "running"}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    jobs = [
        (path, name)
        for path in args.transcripts
        for name in strategy_names
        if not (out_dir / "visits" / f"{path.stem}__{name}.json").exists()
    ]
    lock = threading.Lock()

    def replay(job: tuple[Path, str]) -> None:
        path, name = job
        transcript = load_transcript(path)
        engine = ScribeEngine(build_strategy(name, **strategy_options(name)), llm, trigger)
        result = engine.run(transcript, case_id=path.stem)
        row = {"case_id": path.stem, "strategy": name, **result["summary"]}
        row.pop("final_verification", None)
        with lock:
            (out_dir / "visits" / f"{path.stem}__{name}.json").write_text(json.dumps(result, indent=2))
            summary_file.write(json.dumps(row) + "\n")
            summary_file.flush()
            print(
                f"{path.stem:40s} {name:10s} ticks={row['ticks']:3d} "
                f"failed={row['failed_ticks']} note_ready_ms={row['note_ready_ms']} "
                f"prompt_tokens={row['prompt_tokens']}",
                flush=True,
            )

    print(f"{len(jobs)} visits to replay with {args.workers} worker(s)", flush=True)
    with (out_dir / "summary.jsonl").open("a") as summary_file, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(replay, jobs):
            pass

    manifest["status"] = "completed"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

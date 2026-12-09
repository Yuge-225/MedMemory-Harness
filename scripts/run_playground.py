#!/usr/bin/env python3
"""Start the Scribe Playground on http://127.0.0.1:8765.

    python3 scripts/run_playground.py [--port 8765]

It reads results/scribe/ (replays), results/eval/ (judge results) and the
case sets the replays used. No model is called.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402

from app.playground import PlaygroundData, create_app  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "results" / "scribe")
    parser.add_argument("--eval-root", type=Path, default=ROOT / "results" / "eval")
    args = parser.parse_args()
    app = create_app(PlaygroundData(args.runs_root, args.eval_root))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

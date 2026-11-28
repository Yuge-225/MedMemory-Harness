from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis import ConcurrencyAnalyzer


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate concurrency experiment results")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-warmups", action="store_true")
    args = parser.parse_args()
    manifest = ConcurrencyAnalyzer().write(
        args.input, args.output, include_warmups=args.include_warmups
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

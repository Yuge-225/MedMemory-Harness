from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis import ResultAnalyzer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate MedMemory benchmark results")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--include-warmups", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    analyzer = ResultAnalyzer(
        bootstrap_samples=args.bootstrap_samples,
        confidence=args.confidence,
        include_warmups=args.include_warmups,
    )
    manifest = analyzer.write(args.input, args.output)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

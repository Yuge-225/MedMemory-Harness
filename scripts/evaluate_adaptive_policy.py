from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.experiments.adaptive import AdaptiveReplayEvaluator, load_jsonl
from app.policies import AdaptivePolicyConfig, LatencyAwarePolicy


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a latency-aware context policy")
    parser.add_argument("--input", required=True, type=Path, help="Signals or concurrency requests JSONL")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-warmups", action="store_true")
    args = parser.parse_args()
    config_value = json.loads(args.config.read_text(encoding="utf-8"))
    policy = LatencyAwarePolicy(
        AdaptivePolicyConfig.from_dict(config_value.get("thresholds"))
    )
    rows = load_jsonl(args.input, exclude_warmups=not args.include_warmups)
    summary = AdaptiveReplayEvaluator(policy).write(rows, args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..policies import LatencyAwarePolicy, SystemSignals


class AdaptiveReplayEvaluator:
    """Replay observed signals; this evaluates decisions, not counterfactual latency."""

    def __init__(self, policy: LatencyAwarePolicy):
        self.policy = policy

    def evaluate(self, rows: list[dict[str, Any]]) -> tuple[list[dict], dict]:
        decisions = []
        previous_quality_passed: bool | None = None
        for index, row in enumerate(rows):
            signal_row = dict(row)
            signal_row["previous_quality_passed"] = previous_quality_passed
            signals = SystemSignals.from_mapping(signal_row)
            decision = self.policy.decide(signals)
            decisions.append(
                {
                    "index": index,
                    "source_request_id": row.get("request_id"),
                    "signals": signals.to_dict(),
                    "decision": decision.to_dict(),
                }
            )
            current_quality = row.get("metrics", {}).get("audit_passed")
            if isinstance(current_quality, bool):
                previous_quality_passed = current_quality
        strategy_counts = Counter(item["decision"]["strategy"] for item in decisions)
        state_counts = Counter(item["decision"]["state"] for item in decisions)
        switches = sum(
            current["decision"]["strategy"] != previous["decision"]["strategy"]
            for previous, current in zip(decisions, decisions[1:])
        )
        summary = {
            "rows": len(decisions),
            "strategy_counts": dict(strategy_counts),
            "state_counts": dict(state_counts),
            "strategy_switches": switches,
            "limitation": (
                "Signal replay validates deterministic policy behavior only. It does not "
                "estimate unobserved latency or quality for a different action."
            ),
        }
        return decisions, summary

    def write(self, rows: list[dict[str, Any]], output_dir: Path) -> dict:
        decisions, summary = self.evaluate(rows)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "adaptive_decisions.jsonl").open("w", encoding="utf-8") as stream:
            for item in decisions:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        (output_dir / "adaptive_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary


def load_jsonl(path: Path, *, exclude_warmups: bool = True) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if exclude_warmups and item.get("phase") == "warmup":
                continue
            rows.append(item)
    return rows

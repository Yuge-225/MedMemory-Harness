from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .tokenization import TokenCounter


@dataclass(frozen=True, slots=True)
class PrefixStability:
    previous_tokens: int
    current_tokens: int
    shared_prefix_tokens: int
    invalidated_tokens: int
    new_prefill_tokens: int
    prefix_reuse_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_prefixes(
    previous_text: str,
    current_text: str,
    token_counter: TokenCounter,
) -> PrefixStability:
    previous = token_counter.encode(previous_text)
    current = token_counter.encode(current_text)
    shared = 0
    for previous_token, current_token in zip(previous, current):
        if previous_token != current_token:
            break
        shared += 1
    return PrefixStability(
        previous_tokens=len(previous),
        current_tokens=len(current),
        shared_prefix_tokens=shared,
        invalidated_tokens=len(previous) - shared,
        new_prefill_tokens=len(current) - shared,
        prefix_reuse_ratio=round(shared / len(current), 6) if current else 1.0,
    )


def aggregate_stability(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    if not rounds:
        return {
            "rounds": [],
            "round_count": 0,
            "total_new_prefill_tokens": 0,
            "total_invalidated_tokens": 0,
            "mean_prefix_reuse_ratio": 0.0,
            "max_context_tokens": 0,
        }
    return {
        "rounds": rounds,
        "round_count": len(rounds),
        "total_new_prefill_tokens": sum(
            item["prefix_stability"]["new_prefill_tokens"] for item in rounds
        ),
        "total_invalidated_tokens": sum(
            item["prefix_stability"]["invalidated_tokens"] for item in rounds
        ),
        "mean_prefix_reuse_ratio": round(
            sum(item["prefix_stability"]["prefix_reuse_ratio"] for item in rounds)
            / len(rounds),
            6,
        ),
        "max_context_tokens": max(item["context_tokens"] for item in rounds),
    }

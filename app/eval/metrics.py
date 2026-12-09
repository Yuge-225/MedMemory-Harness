"""Quality metrics computed from judge labels, plus ROUGE and judge agreement."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any, Iterable

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def _f1(overlap: int, reference: int, candidate: int) -> float:
    if not reference or not candidate or not overlap:
        return 0.0
    precision, recall = overlap / candidate, overlap / reference
    return 2 * precision * recall / (precision + recall)


def rouge_n(reference: str, candidate: str, n: int) -> float:
    def grams(words: list[str]) -> Counter:
        return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    ref, cand = grams(tokens(reference)), grams(tokens(candidate))
    return _f1(sum((ref & cand).values()), sum(ref.values()), sum(cand.values()))


def rouge_l(reference: str, candidate: str) -> float:
    ref, cand = tokens(reference), tokens(candidate)
    if not ref or not cand:
        return 0.0
    previous = [0] * (len(cand) + 1)
    for word in ref:
        current = [0]
        for index, other in enumerate(cand):
            current.append(previous[index] + 1 if word == other else max(previous[index + 1], current[-1]))
        previous = current
    return _f1(previous[-1], len(ref), len(cand))


def rouge_scores(reference: str, candidate: str) -> dict[str, float]:
    return {
        "rouge1": round(rouge_n(reference, candidate, 1), 4),
        "rouge2": round(rouge_n(reference, candidate, 2), 4),
        "rougeL": round(rouge_l(reference, candidate), 4),
    }


def label_rates(rows: list[dict[str, Any]], labels: Iterable[str]) -> dict[str, Any]:
    judged = [row["label"] for row in rows if row.get("label")]
    counts = Counter(judged)
    total = len(judged)
    rates = {f"{label}_rate": (round(counts[label] / total, 4) if total else None) for label in labels}
    return {"items": len(rows), "judged": total, **{f"n_{label}": counts[label] for label in labels},
            **rates}


def correction_heuristic(note: dict[str, Any], spec: dict[str, Any]) -> dict[str, bool]:
    """String check that does not need a judge: does the note text contain each value?"""
    text = " ".join(str(item.get("text", "")) for section in note.values()
                    for item in (section or [])).lower()
    return {
        "corrected_in_note": spec["corrected"].lower() in text,
        "original_in_note": spec["original"].lower() in text,
    }


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def bootstrap_ci(values: list[float], *, samples: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% percentile bootstrap interval over cases."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values) for _ in range(samples)
    )
    return round(means[int(0.025 * samples)], 4), round(means[int(0.975 * samples) - 1], 4)


def cohen_kappa(first: list[str], second: list[str]) -> float | None:
    if len(first) != len(second) or not first:
        return None
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / total
    left, right = Counter(first), Counter(second)
    expected = sum(left[label] * right[label] for label in set(left) | set(right)) / total ** 2
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return round((observed - expected) / (1 - expected), 4)

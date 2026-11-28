from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..harness.benchmark import BenchmarkConfig


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge an experiment condition without mutating either input."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


@dataclass(frozen=True, slots=True)
class SystemsCondition:
    condition_id: str
    label: str
    overrides: dict[str, Any]
    deployment: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MaterializedRun:
    condition: SystemsCondition
    phase: str
    config: BenchmarkConfig


@dataclass(frozen=True, slots=True)
class SystemsExperimentPlan:
    name: str
    base_config_path: Path
    output_dir: Path
    warmup_repetitions: int
    measured_repetitions: int
    randomize_condition_order: bool
    random_seed: int
    conditions: tuple[SystemsCondition, ...]
    raw_config: dict[str, Any]

    @classmethod
    def from_file(cls, path: Path) -> "SystemsExperimentPlan":
        path = path.resolve()
        value = json.loads(path.read_text(encoding="utf-8"))
        base_config_path = (path.parent / str(value["base_benchmark_config"])).resolve()
        if not base_config_path.is_file():
            raise FileNotFoundError(base_config_path)
        output_value = Path(str(value.get("output_dir", "../results/systems")))
        output_dir = (
            output_value
            if output_value.is_absolute()
            else (path.parent / output_value).resolve()
        )
        condition_values = list(value.get("conditions", []))
        if not condition_values:
            raise ValueError("Systems experiment plan requires at least one condition")
        conditions: list[SystemsCondition] = []
        ids: set[str] = set()
        for item in condition_values:
            condition_id = str(item.get("id", "")).strip()
            if not condition_id:
                raise ValueError("Every systems condition requires a non-empty id")
            if condition_id in ids:
                raise ValueError(f"Duplicate systems condition id: {condition_id}")
            ids.add(condition_id)
            conditions.append(
                SystemsCondition(
                    condition_id=condition_id,
                    label=str(item.get("label", condition_id)),
                    overrides=dict(item.get("overrides", {})),
                    deployment=dict(item.get("deployment", {})),
                )
            )
        warmups = int(value.get("warmup_repetitions", 1))
        measured = int(value.get("measured_repetitions", 5))
        if warmups < 0 or measured < 1:
            raise ValueError("warmup_repetitions must be >= 0 and measured_repetitions >= 1")
        return cls(
            name=str(value.get("name", "systems-experiment")),
            base_config_path=base_config_path,
            output_dir=output_dir,
            warmup_repetitions=warmups,
            measured_repetitions=measured,
            randomize_condition_order=bool(value.get("randomize_condition_order", True)),
            random_seed=int(value.get("random_seed", 6950)),
            conditions=tuple(conditions),
            raw_config=dict(value),
        )

    def ordered_conditions(self) -> list[SystemsCondition]:
        conditions = list(self.conditions)
        if self.randomize_condition_order:
            random.Random(self.random_seed).shuffle(conditions)
        return conditions

    def materialize(self, suite_dir: Path) -> list[MaterializedRun]:
        base = json.loads(self.base_config_path.read_text(encoding="utf-8"))
        runs: list[MaterializedRun] = []
        for condition in self.ordered_conditions():
            merged = deep_merge(base, condition.overrides)
            for phase, repetitions in (
                ("warmup", self.warmup_repetitions),
                ("measured", self.measured_repetitions),
            ):
                if repetitions == 0:
                    continue
                value = copy.deepcopy(merged)
                value["name"] = f"{self.name}-{condition.condition_id}-{phase}"
                value["repetitions"] = repetitions
                value["output_dir"] = str(
                    (suite_dir / "experiments" / condition.condition_id / phase).resolve()
                )
                value["systems_condition"] = {
                    "id": condition.condition_id,
                    "label": condition.label,
                    "phase": phase,
                    "deployment": copy.deepcopy(condition.deployment),
                    "order_seed": self.random_seed,
                }
                config = BenchmarkConfig.from_dict(
                    value,
                    base_dir=self.base_config_path.parent,
                )
                runs.append(MaterializedRun(condition, phase, config))
        return runs

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.experiments import SystemsExperimentPlan
from app.harness.manifest import utc_now, write_json_atomic
from scripts.run_benchmark import run_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled vLLM systems experiments")
    parser.add_argument("--plan", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan = SystemsExperimentPlan.from_file(args.plan)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suite_id = f"systems_{timestamp}_{uuid.uuid4().hex[:6]}"
    suite_dir = plan.output_dir / suite_id
    suite_dir.mkdir(parents=True, exist_ok=False)
    suite_manifest_path = suite_dir / "suite_manifest.json"
    materialized = plan.materialize(suite_dir)
    suite_manifest = {
        "schema_version": "1",
        "suite_id": suite_id,
        "name": plan.name,
        "status": "running",
        "started_at": utc_now(),
        "plan_path": str(args.plan.resolve()),
        "plan": plan.raw_config,
        "condition_order": [item.condition_id for item in plan.ordered_conditions()],
        "runs": [],
    }
    write_json_atomic(suite_manifest_path, suite_manifest)
    failed = False
    for item in materialized:
        generated_dir = suite_dir / "generated_configs"
        generated_dir.mkdir(exist_ok=True)
        generated_path = generated_dir / f"{item.condition.condition_id}_{item.phase}.json"
        write_json_atomic(generated_path, item.config.raw_config)
        try:
            manifest = run_config(item.config)
            status = manifest["status"]
            failed = failed or manifest["failed_runs"] > 0
            record = {
                "condition_id": item.condition.condition_id,
                "phase": item.phase,
                "status": status,
                "experiment_id": manifest["experiment_id"],
                "manifest_path": str(Path(manifest["runs_file"]).parent / "manifest.json"),
                "generated_config": str(generated_path),
            }
        except Exception as exc:
            failed = True
            record = {
                "condition_id": item.condition.condition_id,
                "phase": item.phase,
                "status": "failed_to_start",
                "error": f"{type(exc).__name__}: {exc}",
                "generated_config": str(generated_path),
            }
        suite_manifest["runs"].append(record)
        write_json_atomic(suite_manifest_path, suite_manifest)
    suite_manifest["status"] = "completed_with_errors" if failed else "completed"
    suite_manifest["finished_at"] = utc_now()
    write_json_atomic(suite_manifest_path, suite_manifest)
    print(json.dumps(suite_manifest, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

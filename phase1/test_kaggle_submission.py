#!/usr/bin/env python3
"""Local end-to-end test of the Kaggle SmartBuildingsInferenceServer pipeline.

By default runs a 50-step smoke test via HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS
to verify serialization, metadata delivery, action validation, and
submission.parquet generation in ~15 seconds. Pass --full for all 8,640 steps.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
KAGGLE_EVAL_DIR = COMP_ROOT / "kaggle_evaluation"

for p in (str(COMP_ROOT), str(KAGGLE_EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import polars as pl
from kaggle_evaluation.smart_buildings_inference_server import (
    Policy,
    SmartBuildingsInferenceServer,
)
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class PIDWaterSubmissionPolicy(Policy):
    """Wraps PIDWaterResetPolicy into the official Kaggle Policy subclass."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._inner = PIDWaterResetPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        return self._inner.get_action(obs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50, help="Truncated steps for smoke test (default: 50)")
    parser.add_argument("--full", action="store_true", help="Run full 8,640-step episode")
    args = parser.parse_args()

    if not args.full:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(args.steps)
    else:
        os.environ.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)

    out_dir = WORKSPACE_ROOT / "phase1" / "kaggle_test_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)

    server = SmartBuildingsInferenceServer(PIDWaterSubmissionPolicy)
    server.run(competition_data_folder=str(COMP_ROOT))

    sub_path = out_dir / "submission.parquet"
    if sub_path.exists():
        df = pl.read_parquet(sub_path)
        print("\n=== Verified submission.parquet ===")
        print(df)
    else:
        print(f"WARNING: {sub_path} not found; listing {out_dir}:", list(out_dir.iterdir()))


if __name__ == "__main__":
    main()

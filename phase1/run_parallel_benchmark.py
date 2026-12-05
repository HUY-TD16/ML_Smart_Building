#!/usr/bin/env python3
"""Parallel baseline runner for Phase 1.

Runs (scenario_dir, policy_key) jobs across multiple CPU workers, skipping any
job whose summary.json already exists unless --force is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
PYTHON_EXE = sys.executable

# Default Phase 1 matrix (16 full 8,640-step runs -> 2 waves of 8 workers, ~20 min):
# - All 5 baselines head-to-head on Hot (phoenix_4) & Cold (fairbanks_8) for building_train_8
# - pid_water across all 5 shipped climates + 2 unseen Minneapolis climates on building_train_8
# - pid_water on building_train_7 (poor insulation OOD) in unseen Minneapolis winter
DEFAULT_PHASE1_JOBS: list[tuple[str, str, str, str]] = [
    # (scenarios_subdir, building, weather, policy)
    # Wave 1: 4 official baselines on Hot vs Cold
    ("training_scenarios", "building_train_8", "phoenix_4", "bang_bang"),
    ("training_scenarios", "building_train_8", "phoenix_4", "fixed_setpoint"),
    ("training_scenarios", "building_train_8", "phoenix_4", "pid"),
    ("training_scenarios", "building_train_8", "phoenix_4", "pid_water"),
    ("training_scenarios", "building_train_8", "fairbanks_8", "bang_bang"),
    ("training_scenarios", "building_train_8", "fairbanks_8", "fixed_setpoint"),
    ("training_scenarios", "building_train_8", "fairbanks_8", "pid"),
    ("training_scenarios", "building_train_8", "fairbanks_8", "pid_water"),
    # Wave 2: all_off + pid_water across remaining climates & unseen Minneapolis + OOD building_train_7
    ("training_scenarios", "building_train_8", "phoenix_4", "all_off"),
    ("training_scenarios", "building_train_8", "fairbanks_8", "all_off"),
    ("training_scenarios", "building_train_8", "atlanta_1", "pid_water"),
    ("training_scenarios", "building_train_8", "denver_6", "pid_water"),
    ("training_scenarios", "building_train_8", "singapore_7", "pid_water"),
    ("validation_scenarios", "building_train_8", "minneapolis_1", "pid_water"),
    ("validation_scenarios", "building_train_8", "minneapolis_5", "pid_water"),
    ("validation_scenarios", "building_train_7", "minneapolis_1", "pid_water"),
]


def _run_one(job: tuple[str, str, str, str, int, bool]) -> dict:
    scenarios_subdir, building, weather, policy, steps, force = job
    results_dir = COMP_ROOT / "smart_buildings" / "results"
    summary_path = results_dir / building / weather / policy / "summary.json"

    if summary_path.exists() and not force:
        with open(summary_path) as f:
            data = json.load(f)
        if data.get("total_steps") == steps:
            return {
                "building": building,
                "weather": weather,
                "policy": policy,
                "status": "cached",
                "wall_s": 0.0,
                "summary": data,
            }

    cmd = [
        PYTHON_EXE,
        "-m",
        "smart_buildings.evaluate",
        "--scenarios-dir",
        f"smart_buildings/{scenarios_subdir}",
        "--results-dir",
        "smart_buildings/results",
        "--buildings",
        building,
        "--weathers",
        weather,
        "--policies",
        policy,
        "--steps",
        str(steps),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(COMP_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return {
            "building": building,
            "weather": weather,
            "policy": policy,
            "status": "failed",
            "wall_s": wall_s,
            "stderr": proc.stderr[-1000:],
        }

    with open(summary_path) as f:
        data = json.load(f)
    return {
        "building": building,
        "weather": weather,
        "policy": policy,
        "status": "ok",
        "wall_s": wall_s,
        "summary": data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Phase 1 baseline benchmark")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8)")
    parser.add_argument("--steps", type=int, default=8640, help="Steps per episode (default: 8640)")
    parser.add_argument("--force", action="store_true", help="Re-run even if summary.json exists")
    parser.add_argument(
        "--all-val",
        action="store_true",
        help="Run all 5 baselines on all 10 val_unseen_buildings scenarios (50 runs)",
    )
    args = parser.parse_args()

    if args.all_val:
        val_pairs = [
            ("training_scenarios", "building_train_7", w)
            for w in ("atlanta_8", "denver_5", "fairbanks_7", "phoenix_3", "singapore_6")
        ] + [
            ("training_scenarios", "building_train_8", w)
            for w in ("atlanta_1", "denver_6", "fairbanks_8", "phoenix_4", "singapore_7")
        ]
        policies = ("all_off", "bang_bang", "fixed_setpoint", "pid", "pid_water")
        jobs = [(sd, b, w, p, args.steps, args.force) for sd, b, w in val_pairs for p in policies]
    else:
        jobs = [(sd, b, w, p, args.steps, args.force) for sd, b, w, p in DEFAULT_PHASE1_JOBS]

    print(f"Running {len(jobs)} episode(s) with {args.workers} workers (steps={args.steps})...", flush=True)
    t_start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if res["status"] in ("ok", "cached"):
                s = res["summary"]
                lb = -s["avg_reward"]
                print(
                    f"[{len(results):2d}/{len(jobs)}] {res['building']}/{res['weather']:14s} "
                    f"{res['policy']:15s} | LB={lb:.5f} (total={s['total_reward']:9.2f}) "
                    f"| {s['seconds_per_step']*1000:5.1f}ms/step | wall={res['wall_s']:5.0f}s ({res['status']})",
                    flush=True,
                )
            else:
                print(
                    f"[{len(results):2d}/{len(jobs)}] FAILED {res['building']}/{res['weather']} "
                    f"{res['policy']}: {res.get('stderr', '')}",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_start
    print(f"\nCompleted {len(results)} jobs in {total_wall/60:.1f} min.", flush=True)

    out_json = WORKSPACE_ROOT / "phase1" / "benchmark_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()

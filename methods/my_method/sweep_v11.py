#!/usr/bin/env python3
"""Deterministic Zero-Leakage 4-Day (1,152-step) Batch-ML Ablation for V11.

Trains Batch-ML models on the first part of each episode (after 288-step warm-up,
refit nightly) and evaluates BOTH Full-Episode LB (0..1152) and Second-Half LB
(576..1152) strictly on held-in training scenarios (`building_train_1`) with
locked convection + occupancy RNG!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
for p in (str(WORKSPACE_ROOT), str(COMP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# 4 full days (1,152 steps) so Batch-ML trains on Day 1-2 and controls Days 2-4!
TUNING_SCENARIOS: list[tuple[str, str, str, int, int]] = [
    ("training_scenarios", "building_train_1", "fairbanks_1", 1152, 2),
    ("training_scenarios", "building_train_1", "phoenix_5",   1152, 2),
    ("training_scenarios", "building_train_1", "atlanta_2",   1152, 2),
]


def _reset_deterministic(env: Any) -> None:
    from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    random.seed(5)
    _seed_kernel_rng(5)
    occ = getattr(env.building, "_occupancy", None)
    if occ is not None and hasattr(occ, "_random_state"):
        occ._random_state = np.random.RandomState(17321)
        if hasattr(occ, "_zone_occupants"):
            occ._zone_occupants = {}


def _worker_shard(
    args: tuple[str, str, str, int, int, list[tuple[str, dict[str, Any]]]]
) -> list[dict[str, Any]]:
    subdir, building, weather, num_steps, shard_id, configs = args
    os.chdir(COMP_ROOT)
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from methods.my_method.policy_v11 import V11BatchMLPhysicsPolicy

    sdir = COMP_ROOT / "smart_buildings" / subdir / building / weather
    t_load = time.perf_counter()
    env = ev.load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    meta = ev.create_building_meta_data(env, sdir)
    spec = env.action_spec()
    print(f"  [SHARD {weather}#{shard_id}] loaded in {time.perf_counter()-t_load:.1f}s ({len(configs)} cfgs x {num_steps} steps)", flush=True)

    rows: list[dict[str, Any]] = []
    half = num_steps // 2
    for idx, (name, cfg) in enumerate(configs, 1):
        _reset_deterministic(env)
        policy = V11BatchMLPhysicsPolicy(meta, spec, config=cfg)
        tracker.reset()
        obs = tracker.last_obs
        t0 = time.perf_counter()
        act_s = 0.0
        for _ in range(num_steps):
            ta = time.perf_counter()
            raw = policy.get_action(obs)
            act_s += time.perf_counter() - ta
            act = ev.validate_action(raw, spec)
            obs, _, term, trunc, _ = tracker.step(act)
            if term or trunc:
                break
        wall_s = time.perf_counter() - t0

        rewards = np.asarray(tracker.rewards, dtype=float)
        rc = tracker.reward_components
        w_p, w_e, w_c = float(tracker.productivity_weight), float(tracker.energy_weight), float(tracker.carbon_weight)
        ws = w_p + w_e + w_c
        c_lb = float(np.mean([-float(r.get("normalized_productivity_regret", 0.0)) * w_p / ws for r in rc]))
        e_lb = float(np.mean([float(r.get("normalized_energy_cost", 0.0)) * w_e / ws for r in rc]))
        cb_lb = float(np.mean([float(r.get("normalized_carbon_emission", 0.0)) * w_c / ws for r in rc]))
        lb = float(np.mean(-rewards))
        lb_h2 = float(np.mean(-rewards[half:])) if len(rewards) > half else lb
        c_h2 = float(np.mean([-float(r.get("normalized_productivity_regret", 0.0)) * w_p / ws for r in rc[half:]])) if len(rc) > half else c_lb
        ms_step = 1000.0 * act_s / max(1, len(rewards))

        row = {
            "name": name,
            "scenario": f"{building}/{weather}",
            "lb": round(lb, 6),
            "lb_h2": round(lb_h2, 6),
            "c_lb": round(c_lb, 6),
            "c_h2": round(c_h2, 6),
            "e_lb": round(e_lb, 6),
            "cb_lb": round(cb_lb, 6),
            "ml_stats": {
                "fits": int(policy.stats["ml_fits"]),
                "ridge_z": int(policy.stats["ridge_active_zones"]),
                "sysid": int(policy.stats["sysid_accepted"]),
                "conf": int(policy.stats["conformal_active"]),
            },
            "ms_step": round(ms_step, 2),
            "wall_s": round(wall_s, 1),
        }
        rows.append(row)
        print(
            f"  [{weather}#{shard_id} {idx}/{len(configs)}] {name:19s} | "
            f"LB={lb:.5f} H2={lb_h2:.5f} (C={c_lb:.5f} E={e_lb:.5f} Cb={cb_lb:.5f}) "
            f"ml={row['ml_stats']} | {ms_step:.2f}ms ({wall_s:.0f}s)",
            flush=True,
        )
        del policy

    del tracker, env, meta
    gc.collect()
    return rows


def stage1_configs() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("M00_v10_champ_base", {}),
        ("M01_res_ridge_full", {
            "batch_residual_ridge": True, "ridge_alpha": 25.0,
            "ridge_gate_ratio": 0.94, "ridge_in_dispatch": True,
        }),
        ("M02_res_ridge_est", {
            "batch_residual_ridge": True, "ridge_alpha": 25.0,
            "ridge_gate_ratio": 0.94, "ridge_in_dispatch": False,
        }),
        ("M03_greybox_sysid", {
            "batch_greybox_sysid": True, "sysid_gate_ratio": 0.95, "sysid_blend": 0.65,
        }),
        ("M04_conformal_asym", {
            "batch_conformal_margin": True, "conformal_quantile": 0.94,
            "conformal_blend": 0.60, "conformal_scale": 1.15, "conformal_asymmetric": True,
        }),
        ("M05_conformal_tight", {
            "batch_conformal_margin": True, "conformal_quantile": 0.92,
            "conformal_blend": 0.75, "conformal_scale": 1.05, "conformal_asymmetric": True,
        }),
        ("M06_conformal_sym", {
            "batch_conformal_margin": True, "conformal_quantile": 0.94,
            "conformal_blend": 0.60, "conformal_scale": 1.10, "conformal_asymmetric": False,
        }),
        ("M07_preheat_ml", {
            "batch_preheat_ml": True, "preheat_ml_shrink": 0.50,
        }),
        ("M08_eod_boiler_ml", {
            "batch_eod_boiler_ml": True, "eod_ml_min_h": 0.75,
            "eod_ml_max_h": 2.75, "eod_ml_safety_k": 313.0,
        }),
        ("M09_all_ml_combo", {
            "batch_residual_ridge": True, "ridge_alpha": 25.0,
            "ridge_gate_ratio": 0.94, "ridge_in_dispatch": False,
            "batch_conformal_margin": True, "conformal_quantile": 0.94,
            "conformal_blend": 0.60, "conformal_scale": 1.15, "conformal_asymmetric": True,
            "batch_preheat_ml": True, "preheat_ml_shrink": 0.50,
            "batch_eod_boiler_ml": True, "eod_ml_min_h": 0.75,
            "eod_ml_max_h": 2.75, "eod_ml_safety_k": 313.0,
        }),
    ]


def run_sweep(configs: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    worker_jobs = []
    for sub, bldg, wth, steps, n_shards in TUNING_SCENARIOS:
        shards: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in range(n_shards)]
        for i, c in enumerate(configs):
            shards[i % n_shards].append(c)
        for sid, sh in enumerate(shards):
            if sh:
                worker_jobs.append((sub, bldg, wth, steps, sid, sh))

    print(f"=== V11 4-Day Batch-ML Sweep: {len(configs)} configs x {len(TUNING_SCENARIOS)} scenarios ({len(worker_jobs)} workers) ===", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=len(worker_jobs)) as ex:
        futs = [ex.submit(_worker_shard, j) for j in worker_jobs]
        for fut in as_completed(futs):
            results.extend(fut.result())

    summary = []
    for name, cfg in configs:
        rows = [r for r in results if r["name"] == name]
        row_map = {r["scenario"]: r for r in rows}
        summary.append({
            "name": name,
            "mean_lb": round(float(np.mean([r["lb"] for r in rows])), 6),
            "mean_h2": round(float(np.mean([r["lb_h2"] for r in rows])), 6),
            "mean_c": round(float(np.mean([r["c_lb"] for r in rows])), 6),
            "mean_c_h2": round(float(np.mean([r["c_h2"] for r in rows])), 6),
            "mean_e": round(float(np.mean([r["e_lb"] for r in rows])), 6),
            "mean_cb": round(float(np.mean([r["cb_lb"] for r in rows])), 6),
            "mean_ms": round(float(np.mean([r["ms_step"] for r in rows])), 2),
            "per_scenario": {k: v["lb"] for k, v in row_map.items()},
            "per_scenario_h2": {k: v["lb_h2"] for k, v in row_map.items()},
            "config": cfg,
        })

    summary.sort(key=lambda x: x["mean_lb"])
    base_lb = next((s["mean_lb"] for s in summary if "base" in s["name"]), summary[-1]["mean_lb"])
    base_h2 = next((s["mean_h2"] for s in summary if "base" in s["name"]), summary[-1]["mean_h2"])

    print("\n=== V11 BATCH-ML ABLATION LEADERBOARD (4-Day Zero-Leakage Train Suite) ===", flush=True)
    for rank, s in enumerate(summary, 1):
        d_full = 100.0 * (s["mean_lb"] - base_lb) / max(base_lb, 1e-9)
        d_h2 = 100.0 * (s["mean_h2"] - base_h2) / max(base_h2, 1e-9)
        fb = s["per_scenario"].get("building_train_1/fairbanks_1", 0.0)
        ph = s["per_scenario"].get("building_train_1/phoenix_5", 0.0)
        at = s["per_scenario"].get("building_train_1/atlanta_2", 0.0)
        print(
            f"  #{rank:2d} {s['name']:19s} | Full={s['mean_lb']:.6f} ({d_full:+5.2f}%) | "
            f"Half2={s['mean_h2']:.6f} ({d_h2:+5.2f}%) | C={s['mean_c']:.5f} (H2={s['mean_c_h2']:.5f}) | "
            f"FB={fb:.5f} PHX={ph:.5f} ATL={at:.5f} | {s['mean_ms']:.2f}ms",
            flush=True,
        )

    out_path.write_text(
        json.dumps({"wall_s": round(time.perf_counter() - t0, 1), "summary": summary, "raw": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved V11 sweep to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["1"], default="1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else (Path(__file__).resolve().parent / f"sweep_v11_stage{args.stage}.json")
    run_sweep(stage1_configs(), out_path)


if __name__ == "__main__":
    main()

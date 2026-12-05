#!/usr/bin/env python3
"""Fast Deterministic Sharded Persistent-Env Brute-Force Sweep for V7.

Resets BOTH convection RNG (Python + Numba kernel) AND occupancy RNG
(`RandomizedArrivalDepartureOccupancy._random_state` & `_zone_occupants`)
before every single config so every candidate is evaluated on the 100.000%
IDENTICAL stochastic realization — zero RNG variance!

Strictly uses held-in TRAINING scenarios (building_train_1) so our 6 unseen
validation scenarios (building_train_7, building_train_8, minneapolis) remain
100% zero-leakage!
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

# Zero-leakage training tuning suite:
# (subdir, building, weather, steps, n_shards)
TUNING_SCENARIOS: list[tuple[str, str, str, int, int]] = [
    ("training_scenarios", "building_train_1", "fairbanks_1", 744, 3),
    ("training_scenarios", "building_train_1", "phoenix_5",   456, 2),
    ("training_scenarios", "building_train_1", "atlanta_2",   456, 2),
]


def _reset_deterministic(env: Any) -> None:
    """Reset convection & occupancy RNGs identically to fresh load_hybrid_environment."""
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
    from methods.my_method.policy_v7 import V7HeatBalancePulsePolicy

    sdir = COMP_ROOT / "smart_buildings" / subdir / building / weather
    t_load = time.perf_counter()
    env = ev.load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    meta = ev.create_building_meta_data(env, sdir)
    spec = env.action_spec()
    print(f"  [SHARD {building}/{weather}#{shard_id}] loaded in {time.perf_counter()-t_load:.1f}s ({len(configs)} cfgs x {num_steps} steps)", flush=True)

    rows: list[dict[str, Any]] = []
    for idx, (name, cfg) in enumerate(configs, 1):
        _reset_deterministic(env)
        policy = V7HeatBalancePulsePolicy(meta, spec, config=cfg)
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
        ahu_on = policy.stats["ahu_on_steps"]
        ahu_off = policy.stats["ahu_off_steps"]
        on_pct = 100.0 * ahu_on / max(1, ahu_on + ahu_off)
        ms_step = 1000.0 * act_s / max(1, len(rewards))

        row = {
            "name": name,
            "scenario": f"{building}/{weather}",
            "lb": round(lb, 6),
            "c_lb": round(c_lb, 6),
            "e_lb": round(e_lb, 6),
            "cb_lb": round(cb_lb, 6),
            "ahu_on_pct": round(on_pct, 1),
            "ms_step": round(ms_step, 2),
            "wall_s": round(wall_s, 1),
        }
        rows.append(row)
        print(
            f"  [{weather}#{shard_id} {idx}/{len(configs)}] {name:22s} | "
            f"LB={lb:.5f} (C={c_lb:.5f}, E={e_lb:.5f}, Cb={cb_lb:.5f}) "
            f"on={on_pct:4.1f}% | {ms_step:.2f}ms ({wall_s:.0f}s)",
            flush=True,
        )
        del policy

    del tracker, env, meta
    gc.collect()
    return rows


def stage2_configs() -> list[tuple[str, dict[str, Any]]]:
    safe_combo = {
        "water_mode": "demand_exact",
        "water_idle_steps": 1,
        "water_eod_drop_h": 0.75,
        "water_demand_p_bar": 14.0,
        "water_margin_k": 3.0,
        "water_floor_k": 314.0,
        "pump_pressure_mult": 1.005,
        "bayesian_empty": True,
        "bayesian_empty_p": 1e-4,
        "occ_min_samples": 4,
        "occ_release_cold": 10.0,
        "base_margin": 0.025,
        "margin_sigma": 1.4,
        "max_margin": 0.30,
        "exact_continuous_p": True,
        "exact_free_recirc": True,
        "dynamic_elec_weight": True,
        "tou_precool_k": 0.80,
        "tou_precool_start_h": 9.5,
        "tou_precool_min_oat_k": 291.0,
        "lead_early_buffer_steps": 1.5,
    }
    bold_combo = {
        "water_mode": "demand_exact",
        "water_idle_steps": 1,
        "water_eod_drop_h": 1.25,
        "water_demand_p_bar": 18.0,
        "water_margin_k": 1.5,
        "water_floor_k": 312.0,
        "pump_pressure_mult": 1.002,
        "bayesian_empty": True,
        "bayesian_empty_p": 3e-4,
        "occ_min_samples": 3,
        "occ_release_cold": 10.0,
        "base_margin": 0.015,
        "margin_sigma": 1.0,
        "max_margin": 0.25,
        "exact_continuous_p": True,
        "exact_free_recirc": True,
        "dynamic_elec_weight": True,
        "tou_precool_k": 1.30,
        "tou_precool_start_h": 9.0,
        "tou_precool_min_oat_k": 291.0,
        "lead_early_buffer_steps": 1.0,
        "lead_base_hours": 0.12,
        "lead_hours_per_k": 0.095,
    }
    return [
        ("B00_baseline_m4", {}),
        ("B01_water_dem_exact", {
            "water_mode": "demand_exact", "water_idle_steps": 1,
            "water_eod_drop_h": 0.75, "water_demand_p_bar": 14.0,
            "water_margin_k": 3.0, "water_floor_k": 314.0, "pump_pressure_mult": 1.005,
        }),
        ("B02_water_dem_aggr", {
            "water_mode": "demand_exact", "water_idle_steps": 1,
            "water_eod_drop_h": 1.25, "water_demand_p_bar": 18.0,
            "water_margin_k": 1.5, "water_floor_k": 312.0, "pump_pressure_mult": 1.002,
        }),
        ("B03_water_oat_ema", {
            "water_mode": "oat_ema", "water_idle_steps": 2,
            "water_eod_drop_h": 1.0, "pump_pressure_mult": 1.005,
        }),
        ("B04_tou_pc_06", {
            "tou_precool_k": 0.60, "tou_precool_start_h": 10.0, "tou_precool_min_oat_k": 291.0,
        }),
        ("B05_tou_pc_12", {
            "tou_precool_k": 1.20, "tou_precool_start_h": 9.5, "tou_precool_min_oat_k": 291.0,
        }),
        ("B06_tou_pc_18", {
            "tou_precool_k": 1.80, "tou_precool_start_h": 8.5, "tou_precool_min_oat_k": 291.0,
        }),
        ("B07_mass_5_only", {
            "mass_w_per_m2k": 5.0,
        }),
        ("B08_nbr_5_mass_5", {
            "mass_w_per_m2k": 5.0, "neighbor_w_per_m_k": 5.0,
        }),
        ("B09_margin_015_10", {
            "base_margin": 0.015, "margin_sigma": 1.0, "max_margin": 0.25,
        }),
        ("B10_margin_025_14", {
            "base_margin": 0.025, "margin_sigma": 1.4, "max_margin": 0.30,
        }),
        ("B11_bayesian_occ", {
            "bayesian_empty": True, "bayesian_empty_p": 1e-4,
            "occ_min_samples": 4, "occ_release_cold": 10.0,
        }),
        ("B12_exact_p_rec_tou", {
            "exact_continuous_p": True, "exact_free_recirc": True, "dynamic_elec_weight": True,
        }),
        ("B13_combo_safe", safe_combo),
        ("B14_combo_bold", bold_combo),
        ("B15_combo_oat_ema", {**safe_combo, "water_mode": "oat_ema", "water_idle_steps": 2, "tou_precool_k": 1.10}),
        ("B16_combo_bold_m5", {**bold_combo, "mass_w_per_m2k": 5.0}),
        ("B17_combo_bold_nbr", {**bold_combo, "mass_w_per_m2k": 5.0, "neighbor_w_per_m_k": 4.0}),
    ]


def run_sharded_sweep(configs: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    worker_jobs = []
    total_workers = 0
    for sub, bldg, wth, steps, n_shards in TUNING_SCENARIOS:
        total_workers += n_shards
        shards: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in range(n_shards)]
        for i, c in enumerate(configs):
            shards[i % n_shards].append(c)
        for sid, sh in enumerate(shards):
            if sh:
                worker_jobs.append((sub, bldg, wth, steps, sid, sh))

    print(f"=== Deterministic Sharded Sweep: {len(configs)} configs x {len(TUNING_SCENARIOS)} scenarios ({total_workers} workers) ===", flush=True)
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
            "mean_c": round(float(np.mean([r["c_lb"] for r in rows])), 6),
            "mean_e": round(float(np.mean([r["e_lb"] for r in rows])), 6),
            "mean_cb": round(float(np.mean([r["cb_lb"] for r in rows])), 6),
            "mean_ahu_on_pct": round(float(np.mean([r["ahu_on_pct"] for r in rows])), 1),
            "mean_ms": round(float(np.mean([r["ms_step"] for r in rows])), 2),
            "per_scenario": {k: v["lb"] for k, v in row_map.items()},
            "per_scenario_c": {k: v["c_lb"] for k, v in row_map.items()},
            "config": cfg,
        })

    summary.sort(key=lambda x: x["mean_lb"])
    base_lb = next((s["mean_lb"] for s in summary if "baseline" in s["name"]), summary[-1]["mean_lb"])

    print("\n=== STAGE 2 DETERMINISTIC LEADERBOARD (Zero-Leakage Training Suite — Lower LB = Better) ===", flush=True)
    for rank, s in enumerate(summary, 1):
        delta = 100.0 * (s["mean_lb"] - base_lb) / max(base_lb, 1e-9)
        fb = s["per_scenario"].get("building_train_1/fairbanks_1", 0.0)
        ph = s["per_scenario"].get("building_train_1/phoenix_5", 0.0)
        at = s["per_scenario"].get("building_train_1/atlanta_2", 0.0)
        print(
            f"  #{rank:2d} {s['name']:22s} | Mean={s['mean_lb']:.6f} ({delta:+6.2f}%) | "
            f"C={s['mean_c']:.5f} E={s['mean_e']:.5f} Cb={s['mean_cb']:.5f} | "
            f"FB={fb:.5f} PHX={ph:.5f} ATL={at:.5f} | on={s['mean_ahu_on_pct']:4.1f}% | {s['mean_ms']:.2f}ms",
            flush=True,
        )

    out_path.write_text(
        json.dumps({"wall_s": round(time.perf_counter() - t0, 1), "summary": summary, "raw": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved sweep results to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


def stage3_configs() -> list[tuple[str, dict[str, Any]]]:
    base_clean = {
        "water_mode": "oat_ema",
        "water_idle_steps": 1,
        "water_eod_drop_h": 1.25,
        "pump_pressure_mult": 1.002,
        "bayesian_empty": True,
        "bayesian_empty_p": 3e-4,
        "occ_min_samples": 3,
        "occ_release_cold": 10.0,
        "base_margin": 0.015,
        "margin_sigma": 1.0,
        "max_margin": 0.25,
        "exact_continuous_p": False,
        "exact_free_recirc": True,
        "dynamic_elec_weight": True,
        "tou_precool_k": 0.0,
        "lead_early_buffer_steps": 1.0,
        "lead_base_hours": 0.12,
        "lead_hours_per_k": 0.095,
        "mass_w_per_m2k": 5.0,
    }
    return [
        ("C01_clean_m5", dict(base_clean)),
        ("C02_clean_m4", {**base_clean, "mass_w_per_m2k": 4.0}),
        ("C03_clean_m3", {**base_clean, "mass_w_per_m2k": 3.0}),
        ("C04_clean_m5_tight", {
            **base_clean,
            "base_margin": 0.010, "margin_sigma": 0.75, "max_margin": 0.20,
            "water_eod_drop_h": 1.75, "lead_early_buffer_steps": 0.5,
        }),
        ("C05_clean_m5_safe", {
            **base_clean,
            "base_margin": 0.022, "margin_sigma": 1.25, "max_margin": 0.30,
            "lead_early_buffer_steps": 1.5, "lead_base_hours": 0.16, "lead_hours_per_k": 0.105,
            "bayesian_empty_p": 1e-4, "occ_min_samples": 4,
        }),
        ("C06_clean_m5_dem", {
            **base_clean,
            "water_mode": "demand_exact", "water_eod_drop_h": 1.50,
            "water_demand_p_bar": 18.0, "water_margin_k": 2.0, "water_floor_k": 312.0,
        }),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage2", choices=["stage2", "stage3"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "sweep_stage2.json"))
    args = ap.parse_args()
    cfgs = stage3_configs() if args.stage == "stage3" else stage2_configs()
    run_sharded_sweep(cfgs, out_path=Path(args.out))


if __name__ == "__main__":
    main()

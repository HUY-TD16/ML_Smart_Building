#!/usr/bin/env python3
"""Deterministic Sharded Persistent-Env Ablation Sweep for V9 over `v8b`.

Strictly uses held-in TRAINING scenarios (`building_train_1`) with 100% locked
convection + occupancy RNG so held-out validation (`building_train_7`,
`building_train_8`, `minneapolis`) remains completely zero-leakage!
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

# Zero-leakage training suite:
# fairbanks_1 (744 steps = Sun + Mon Holiday + Tue Arctic Workday)
# phoenix_5   (576 steps = Sun + Mon Hot Desert Workday + Tue morning)
# atlanta_2   (456 steps = Sun + Mon Mild/Economizer Workday)
TUNING_SCENARIOS: list[tuple[str, str, str, int, int]] = [
    ("training_scenarios", "building_train_1", "fairbanks_1", 744, 3),
    ("training_scenarios", "building_train_1", "phoenix_5",   576, 2),
    ("training_scenarios", "building_train_1", "atlanta_2",   456, 2),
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
    from methods.my_method.policy_v9 import V9AdaptivePhysicsMLPolicy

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
    for idx, (name, cfg) in enumerate(configs, 1):
        _reset_deterministic(env)
        policy = V9AdaptivePhysicsMLPolicy(meta, spec, config=cfg)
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
        rel_zs = int(policy.stats["released_zone_steps"])
        ms_step = 1000.0 * act_s / max(1, len(rewards))

        row = {
            "name": name,
            "scenario": f"{building}/{weather}",
            "lb": round(lb, 6),
            "c_lb": round(c_lb, 6),
            "e_lb": round(e_lb, 6),
            "cb_lb": round(cb_lb, 6),
            "ahu_on_pct": round(on_pct, 1),
            "released_zs": rel_zs,
            "ms_step": round(ms_step, 2),
            "wall_s": round(wall_s, 1),
        }
        rows.append(row)
        print(
            f"  [{weather}#{shard_id} {idx}/{len(configs)}] {name:20s} | "
            f"LB={lb:.5f} (C={c_lb:.5f}, E={e_lb:.5f}, Cb={cb_lb:.5f}) "
            f"on={on_pct:4.1f}% rel={rel_zs:4d} | {ms_step:.2f}ms ({wall_s:.0f}s)",
            flush=True,
        )
        del policy

    del tracker, env, meta
    gc.collect()
    return rows


def stage1_configs() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("V00_v8b_baseline", {}),
        ("V01_per_zone_pre", {
            "per_zone_preheat": True, "preheat_zone_base_h": 0.12,
            "preheat_zone_h_per_k": 0.095, "lead_early_buffer_steps": 1.5,
        }),
        ("V02_per_zone_late", {
            "per_zone_preheat": True, "preheat_zone_base_h": 0.08,
            "preheat_zone_h_per_k": 0.085, "preheat_power_exp": 1.35, "lead_early_buffer_steps": 1.0,
        }),
        ("V03_bayes_occ_all", {
            "bayesian_occ_v2": True, "occ_v2_prior_weight": 2, "occ_v2_use_arrivals": True,
        }),
        ("V04_bayes_occ_dep", {
            "bayesian_occ_v2": True, "occ_v2_prior_weight": 2, "occ_v2_use_arrivals": False,
        }),
        ("V05_impl_ext_ua", {
            "implicit_ext_ua": True, "ext_ua_learn_rate": 0.02,
        }),
        ("V06_arx_blend_05", {
            "arx_blend_estimate": 0.5,
        }),
        ("V07_pump_eod_blr", {
            "pump_in_dispatch": True, "water_eod_drop_h": 1.75,
            "water_boost_k": 342.0, "water_oat_base_k": 332.0,
        }),
        ("V08_nbr4_mass65", {
            "neighbor_w_per_m_k": 4.0, "mass_w_per_m2k": 6.5,
        }),
        ("V09_margin_tight", {
            "base_margin": 0.030, "margin_sigma": 1.7, "max_margin": 0.35,
        }),
        ("V10_lin_preheat", {
            "use_smoothstep_startup": False,
        }),
        ("V11_all_combo", {
            "per_zone_preheat": True, "preheat_zone_base_h": 0.12,
            "preheat_zone_h_per_k": 0.095, "lead_early_buffer_steps": 1.5,
            "bayesian_occ_v2": True, "occ_v2_prior_weight": 2, "occ_v2_use_arrivals": True,
            "implicit_ext_ua": True, "ext_ua_learn_rate": 0.02,
            "pump_in_dispatch": True, "water_eod_drop_h": 1.75,
            "water_boost_k": 342.0, "water_oat_base_k": 332.0,
            "neighbor_w_per_m_k": 3.5, "mass_w_per_m2k": 6.8,
            "base_margin": 0.032, "margin_sigma": 1.8, "max_margin": 0.35,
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

    print(f"=== V9 Deterministic Sweep: {len(configs)} configs x {len(TUNING_SCENARIOS)} scenarios ({len(worker_jobs)} workers) ===", flush=True)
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
            "sum_rel_zs": int(sum(r["released_zs"] for r in rows)),
            "mean_ms": round(float(np.mean([r["ms_step"] for r in rows])), 2),
            "per_scenario": {k: v["lb"] for k, v in row_map.items()},
            "per_scenario_c": {k: v["c_lb"] for k, v in row_map.items()},
            "config": cfg,
        })

    summary.sort(key=lambda x: x["mean_lb"])
    base_lb = next((s["mean_lb"] for s in summary if "baseline" in s["name"]), summary[-1]["mean_lb"])

    print("\n=== V9 ABLATION LEADERBOARD (Zero-Leakage Training Suite — Lower LB = Better) ===", flush=True)
    for rank, s in enumerate(summary, 1):
        delta = 100.0 * (s["mean_lb"] - base_lb) / max(base_lb, 1e-9)
        fb = s["per_scenario"].get("building_train_1/fairbanks_1", 0.0)
        ph = s["per_scenario"].get("building_train_1/phoenix_5", 0.0)
        at = s["per_scenario"].get("building_train_1/atlanta_2", 0.0)
        print(
            f"  #{rank:2d} {s['name']:20s} | Mean={s['mean_lb']:.6f} ({delta:+6.2f}%) | "
            f"C={s['mean_c']:.5f} E={s['mean_e']:.5f} Cb={s['mean_cb']:.5f} | "
            f"FB={fb:.5f} PHX={ph:.5f} ATL={at:.5f} | on={s['mean_ahu_on_pct']:4.1f}% rel={s['sum_rel_zs']:4d} | {s['mean_ms']:.2f}ms",
            flush=True,
        )

    out_path.write_text(
        json.dumps({"wall_s": round(time.perf_counter() - t0, 1), "summary": summary, "raw": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved V9 sweep to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


def stage2_configs() -> list[tuple[str, dict[str, Any]]]:
    v9_core = {
        "per_zone_preheat": True,
        "preheat_zone_base_h": 0.10,
        "preheat_zone_h_per_k": 0.090,
        "preheat_power_exp": 1.25,
        "lead_early_buffer_steps": 1.5,
        "bayesian_occ_v2": True,
        "occ_v2_prior_weight": 2,
        "occ_v2_min_score": 0.58,
        "occ_v2_sep_ratio": 1.85,
        "occ_v2_use_arrivals": True,
        "base_margin": 0.032,
        "margin_sigma": 1.80,
        "max_margin": 0.35,
    }
    return [
        ("S00_v8b_baseline", {}),
        ("S01_v9_balanced", dict(v9_core)),
        ("S02_v9_safe_mgn", {
            **v9_core,
            "base_margin": 0.038, "margin_sigma": 1.95, "max_margin": 0.38,
            "preheat_zone_base_h": 0.12, "preheat_zone_h_per_k": 0.095, "preheat_power_exp": 1.15,
            "lead_early_buffer_steps": 1.75,
        }),
        ("S03_v9_late_aggr", {
            **v9_core,
            "base_margin": 0.028, "margin_sigma": 1.65, "max_margin": 0.32,
            "preheat_zone_base_h": 0.08, "preheat_zone_h_per_k": 0.085, "preheat_power_exp": 1.35,
            "lead_early_buffer_steps": 1.0,
            "water_eod_drop_h": 1.50,
        }),
        ("S04_v9_nbr3_m7", {
            **v9_core,
            "neighbor_w_per_m_k": 3.0, "mass_w_per_m2k": 7.0,
            "water_eod_drop_h": 1.50,
        }),
        ("S05_v9_arx30", {
            **v9_core,
            "arx_blend_estimate": 0.30,
        }),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage1", choices=["stage1", "stage2"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "sweep_v9_stage1.json"))
    args = ap.parse_args()
    cfgs = stage2_configs() if args.stage == "stage2" else stage1_configs()
    run_sweep(cfgs, out_path=Path(args.out))


if __name__ == "__main__":
    main()

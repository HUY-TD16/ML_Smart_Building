#!/usr/bin/env python3
"""Parallel Zero-Shot Benchmark Runner for all 3 SOTA Methods vs Baselines.

Evaluates policies strictly on held-out unseen validation scenarios (never seen
during training of Method 3), computing exact Kaggle Leaderboard scores:
    LB Score = -mean_reward_per_step  (lower is better)
along with exact breakdown of Comfort (0.6), Energy (0.2), Carbon (0.2),
Electricity USD, Gas USD, Carbon kg, Occupied vs Unoccupied loss, and
inference speed (ms/step).

Saves full benchmark table to `methods/benchmark_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
for p in (str(WORKSPACE_ROOT), str(COMP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Held-out zero-shot validation scenarios (unseen buildings & unseen minneapolis climate)
VALIDATION_SUITE_CORE: list[tuple[str, str, str]] = [
    # (subdir, building, weather)
    ("training_scenarios", "building_train_8", "phoenix_4"),       # Unseen bldg + Hot Desert
    ("training_scenarios", "building_train_8", "singapore_7"),     # Unseen bldg + Hot Tropical
    ("training_scenarios", "building_train_8", "atlanta_1"),       # Unseen bldg + Mild/Economizer
    ("training_scenarios", "building_train_8", "fairbanks_8"),     # Unseen bldg + Arctic Cold
    ("validation_scenarios", "building_train_8", "minneapolis_1"), # Unseen bldg + Unseen Winter
    ("validation_scenarios", "building_train_7", "minneapolis_1"), # OOD Poor Insulation + Unseen Winter
]

VALIDATION_SUITE_FULL: list[tuple[str, str, str]] = VALIDATION_SUITE_CORE + [
    ("training_scenarios", "building_train_8", "denver_6"),
    ("training_scenarios", "building_train_7", "phoenix_3"),
    ("training_scenarios", "building_train_7", "fairbanks_7"),
]

DEFAULT_POLICIES = [
    "pid",
    "pid_water",
    "method1_physics_g36",
    "method2_online_sysid_mpc",
    "method3_graph_residual_rl",
]


def _build_policy(policy_key: str, meta: dict[str, Any], action_spec: Any) -> Any:
    if policy_key == "pid":
        from smart_buildings.baselines.pid import PIDPolicy
        return PIDPolicy(meta, action_spec)
    if policy_key == "pid_water":
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        return PIDWaterResetPolicy(meta, action_spec)
    if policy_key == "all_off":
        from smart_buildings.baselines.all_off import AllOffPolicy
        return AllOffPolicy(meta, action_spec)
    if policy_key == "method1_physics_g36":
        from methods.method1_physics_g36.policy import PhysicsG36Policy
        return PhysicsG36Policy(meta, action_spec)
    if policy_key == "method2_online_sysid_mpc":
        from methods.method2_online_sysid_mpc.policy import OnlineSysIDMPCPolicy
        return OnlineSysIDMPCPolicy(meta, action_spec)
    if policy_key == "method3_graph_residual_rl":
        from methods.method3_graph_residual_rl.policy import GraphResidualRLPolicy
        return GraphResidualRLPolicy(meta, action_spec)
    if policy_key == "method4_heat_balance":
        from methods.method4.policy import Method4Policy
        return Method4Policy(meta, action_spec)
    if policy_key == "method5_apex_v8":
        from methods.method5.policy import Method5Policy
        return Method5Policy(meta, action_spec)
    if policy_key == "method6_neighbor_30m":
        from methods.method6.policy import Method6Policy
        return Method6Policy(meta, action_spec)
    if policy_key == "method7_sb_v3bugsaw":
        from methods.method7.policy import Method7Policy
        return Method7Policy(meta, action_spec)
    if policy_key == "my_method_v6":
        from methods.my_method.policy import MyMethodV6Policy
        return MyMethodV6Policy(meta, action_spec)
    if policy_key == "my_method_v7_clean":
        from methods.my_method.policy_v7 import MyMethodV7CleanPolicy
        return MyMethodV7CleanPolicy(meta, action_spec)
    if policy_key == "my_method_v7_safe":
        from methods.my_method.policy_v7 import MyMethodV7SafePolicy
        return MyMethodV7SafePolicy(meta, action_spec)
    if policy_key == "my_method_v7_pro":
        from methods.my_method.policy_v7 import MyMethodV7ProPolicy
        return MyMethodV7ProPolicy(meta, action_spec)
    if policy_key == "my_method_v7_pro_m6":
        from methods.my_method.policy_v7 import MyMethodV7ProM6Policy
        return MyMethodV7ProM6Policy(meta, action_spec)
    if policy_key == "my_method_v8b":
        from methods.my_method.policy_v9 import MyMethodV8bRefPolicy
        return MyMethodV8bRefPolicy(meta, action_spec)
    if policy_key == "my_method_v9_balanced":
        from methods.my_method.policy_v9 import MyMethodV9BalancedPolicy
        return MyMethodV9BalancedPolicy(meta, action_spec)
    if policy_key == "my_method_v9_safe":
        from methods.my_method.policy_v9 import MyMethodV9ChampSafePolicy
        return MyMethodV9ChampSafePolicy(meta, action_spec)
    if policy_key == "my_method_v9_champ":
        from methods.my_method.policy_v9 import MyMethodV9ChampPolicy
        return MyMethodV9ChampPolicy(meta, action_spec)
    if policy_key == "my_method_v9_champ_safe":
        from methods.my_method.policy_v9 import MyMethodV9ChampSafePolicy
        return MyMethodV9ChampSafePolicy(meta, action_spec)
    raise ValueError(f"Unknown policy: {policy_key}")


def _run_one_eval(job: tuple[str, str, str, str, int]) -> dict[str, Any]:
    subdir, building, weather, policy_key, num_steps = job
    os.chdir(COMP_ROOT)
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

    sdir = COMP_ROOT / "smart_buildings" / subdir / building / weather
    env = ev.load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    meta = ev.create_building_meta_data(env, sdir)
    spec = env.action_spec()

    t_init = time.perf_counter()
    policy = _build_policy(policy_key, meta, spec)
    init_ms = (time.perf_counter() - t_init) * 1000.0

    tracker.reset()
    obs = tracker.last_obs
    act_times: list[float] = []
    t_wall0 = time.perf_counter()

    for _ in range(num_steps):
        ta = time.perf_counter()
        raw_act = policy.get_action(obs)
        act_times.append(time.perf_counter() - ta)
        act = ev.validate_action(raw_act, spec)
        obs, _, term, trunc, _ = tracker.step(act)
        if term or trunc:
            break

    wall_s = time.perf_counter() - t_wall0
    rewards = np.asarray(tracker.rewards, dtype=float)
    occ = np.asarray(tracker.occupancy, dtype=float)
    rc = tracker.reward_components
    w_p, w_e, w_c = float(tracker.productivity_weight), float(tracker.energy_weight), float(tracker.carbon_weight)
    ws = w_p + w_e + w_c

    c_loss = np.array([-float(r.get("normalized_productivity_regret", 0.0)) * w_p / ws for r in rc])
    e_loss = np.array([float(r.get("normalized_energy_cost", 0.0)) * w_e / ws for r in rc])
    cb_loss = np.array([float(r.get("normalized_carbon_emission", 0.0)) * w_c / ws for r in rc])
    tot_loss = -rewards
    occ_mask = occ > 0.0
    unocc_mask = ~occ_mask

    elec_usd = float(sum(float(r.get("electricity_energy_cost", 0.0)) for r in rc))
    gas_usd = float(sum(float(r.get("natural_gas_energy_cost", 0.0)) for r in rc))
    carbon_kg = float(sum(float(r.get("carbon_emitted", 0.0)) for r in rc))

    import gc
    del policy, tracker, env, meta
    gc.collect()

    return {
        "scenario": f"{building}/{weather}",
        "subdir": subdir,
        "policy": policy_key,
        "steps": int(len(rewards)),
        "lb_score": round(float(np.mean(tot_loss)), 6),
        "total_reward": round(float(np.sum(rewards)), 3),
        "comfort_lb": round(float(np.mean(c_loss)), 6),
        "energy_lb": round(float(np.mean(e_loss)), 6),
        "carbon_lb": round(float(np.mean(cb_loss)), 6),
        "occ_loss_share_pct": round(100.0 * float(np.sum(tot_loss[occ_mask])) / max(float(np.sum(tot_loss)), 1e-9), 1),
        "unocc_loss_share_pct": round(100.0 * float(np.sum(tot_loss[unocc_mask])) / max(float(np.sum(tot_loss)), 1e-9), 1),
        "elec_usd": round(elec_usd, 2),
        "gas_usd": round(gas_usd, 2),
        "carbon_kg": round(carbon_kg, 1),
        "policy_ms_per_step": round(float(np.mean(act_times)) * 1000.0, 3),
        "init_ms": round(init_ms, 1),
        "wall_s": round(wall_s, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--suite", choices=["core", "full"], default="core")
    parser.add_argument("--steps", type=int, default=2016, help="Steps per episode (2016 = 1 full week, 8640 = 30 days)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel CPU workers")
    parser.add_argument("--out", type=Path, default=WORKSPACE_ROOT / "methods" / "benchmark_results.json")
    args = parser.parse_args()

    suite = VALIDATION_SUITE_CORE if args.suite == "core" else VALIDATION_SUITE_FULL

    jobs = [
        (subdir, bld, wth, pol, args.steps)
        for (subdir, bld, wth) in suite
        for pol in args.policies
    ]
    print(f"=== Running {len(jobs)} benchmark jobs ({len(suite)} scenarios x {len(args.policies)} policies, steps={args.steps}) with {args.workers} workers ===", flush=True)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one_eval, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            print(
                f"  [{done:2d}/{len(jobs)}] {res['scenario']:30s} | {res['policy']:26s} | "
                f"LB={res['lb_score']:.5f} (C={res['comfort_lb']:.5f}, E={res['energy_lb']:.5f}, Cb={res['carbon_lb']:.5f}) | "
                f"act={res['policy_ms_per_step']:.2f}ms | {res['wall_s']:.1f}s",
                flush=True,
            )

    # Sort deterministically
    scen_order = {f"{b}/{w}": i for i, (_, b, w) in enumerate(suite)}
    pol_order = {p: i for i, p in enumerate(args.policies)}
    results.sort(key=lambda r: (scen_order.get(r["scenario"], 99), pol_order.get(r["policy"], 99)))

    # Compute overall summary per policy
    summary_by_policy: dict[str, dict[str, Any]] = {}
    for pol in args.policies:
        sub = [r for r in results if r["policy"] == pol]
        summary_by_policy[pol] = {
            "mean_lb_score": round(float(np.mean([r["lb_score"] for r in sub])), 6),
            "mean_comfort_lb": round(float(np.mean([r["comfort_lb"] for r in sub])), 6),
            "mean_energy_lb": round(float(np.mean([r["energy_lb"] for r in sub])), 6),
            "mean_carbon_lb": round(float(np.mean([r["carbon_lb"] for r in sub])), 6),
            "mean_policy_ms_per_step": round(float(np.mean([r["policy_ms_per_step"] for r in sub])), 3),
            "total_elec_usd": round(float(sum(r["elec_usd"] for r in sub)), 2),
            "total_gas_usd": round(float(sum(r["gas_usd"] for r in sub)), 2),
            "total_carbon_kg": round(float(sum(r["carbon_kg"] for r in sub)), 1),
        }

    print("\n=== OVERALL ZERO-SHOT VALIDATION SUMMARY (Lower LB Score = Better) ===", flush=True)
    for pol, s in summary_by_policy.items():
        print(
            f"  {pol:26s} | Mean LB={s['mean_lb_score']:.5f} | "
            f"Comf={s['mean_comfort_lb']:.5f} | En={s['mean_energy_lb']:.5f} | "
            f"Carb={s['mean_carbon_lb']:.5f} | {s['mean_policy_ms_per_step']:.2f} ms/step",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {
                "steps": args.steps,
                "scenarios": [f"{b}/{w}" for _, b, w in suite],
                "summary_by_policy": summary_by_policy,
                "per_scenario": results,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            },
            f,
            indent=2,
        )
    print(f"\nSaved benchmark results to {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One-command local benchmark runner for V8 notebooks vs Methods 4-8 & V6/V7.

Loads policies DIRECTLY from the standalone Kaggle `.ipynb` notebooks (so you
test the exact code you will submit to Kaggle!) and compares them head-to-head
on the 6 held-out unseen validation scenarios (or a fast subset).

Examples:
  # 1. Fast smoke test (2 scenarios x 576 steps = 2 days, ~2-3 min):
  python methods/my_method/test_v8_local.py --fast

  # 2. Full 6-scenario unseen test (4 days = 1152 steps) comparing V8a/V8b/V8c vs Method 4 & 8:
  python methods/my_method/test_v8_local.py --policies v8a v8b v8c v7_pro method4 method8 --steps 1152

  # 3. Full showdown against ALL methods (4, 5, 6, 7, 8, v6, v7, v8a, v8b, v8c):
  python methods/my_method/test_v8_local.py --policies v8a v8b v8c v7_pro v6 method4 method5 method6 method7 method8 --steps 1152

  # 4. Full 30-day (8640 steps) Kaggle-length stress test on 1 scenario:
  python methods/my_method/test_v8_local.py --policies v8a method4 method8 --scenarios building_train_8/fairbanks_8 --steps 8640
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
METHODS_DIR = WORKSPACE_ROOT / "methods"
for p in (str(WORKSPACE_ROOT), str(COMP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# 6 held-out zero-shot unseen validation scenarios
ALL_SCENARIOS: list[tuple[str, str, str]] = [
    ("training_scenarios",   "building_train_8", "singapore_7"),   # Hot Tropical
    ("training_scenarios",   "building_train_8", "phoenix_4"),     # Hot Desert
    ("training_scenarios",   "building_train_8", "atlanta_1"),     # Mild / Economizer
    ("training_scenarios",   "building_train_8", "fairbanks_8"),   # Arctic Cold
    ("validation_scenarios", "building_train_8", "minneapolis_1"), # Unseen Winter
    ("validation_scenarios", "building_train_7", "minneapolis_1"), # OOD Poor Insulation + Winter
]

FAST_SCENARIOS: list[tuple[str, str, str]] = [
    ("training_scenarios",   "building_train_8", "phoenix_4"),
    ("validation_scenarios", "building_train_7", "minneapolis_1"),
]

# Notebook registry: key -> (notebook path, class name inside notebook)
NOTEBOOK_REGISTRY: dict[str, tuple[Path, str]] = {
    "v11":         (METHODS_DIR / "my_method" / "submit_v11_ml_champion.ipynb",       "V11MLChampionPolicy"),
    "v10":         (METHODS_DIR / "my_method" / "submit_v10_champion.ipynb",          "V10ChampionPolicy"),
    "v9":          (METHODS_DIR / "my_method" / "submit_v9_champion.ipynb",           "V9ChampionPolicy"),
    "physics_opt": (METHODS_DIR / "my_method" / "smartbuilding-physicsoptimal.ipynb", "PhysicsOptimalPolicy"),
    "v8a":         (METHODS_DIR / "my_method" / "submit_v8_apex_clean.ipynb",      "V8ApexCleanPolicy"),
    "v8b":     (METHODS_DIR / "my_method" / "submit_v8_dual_observer.ipynb", "V8DualObserverPolicy"),
    "v8c":     (METHODS_DIR / "my_method" / "submit_v8_ultra_eco.ipynb",     "V8UltraEcoPolicy"),
    "v7_pro":  (METHODS_DIR / "my_method" / "submit_v7_optimized.ipynb",     "V7ProHeatBalancePolicy"),
    "v6":      (METHODS_DIR / "my_method" / "submit_v6_pulse_and_coast.ipynb", "V6PulseAndCoastPolicy"),
    "method8": (METHODS_DIR / "method8"   / "smart-buildings-hot-storage340-nov14.ipynb", "WideHotStorageReservePolicy"),
}


def _install_kaggle_stub() -> None:
    """Stub `kaggle_evaluation.smart_buildings_inference_server` if grpc_tools isn't installed locally."""
    if "kaggle_evaluation.smart_buildings_inference_server" in sys.modules:
        return
    ke = types.ModuleType("kaggle_evaluation")
    sbis = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")

    class _Policy:
        def __init__(self, building_meta_data, action_spec=None):
            pass

    class _DummyServer:
        def __init__(self, cls):
            self.cls = cls

        def run(self, *args, **kwargs):
            return None

    sbis.Policy = _Policy
    sbis.SmartBuildingsInferenceServer = _DummyServer
    ke.smart_buildings_inference_server = sbis
    sys.modules["kaggle_evaluation"] = ke
    sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = sbis


def _load_policy_from_notebook(nb_path: Path, class_name: str, meta: dict[str, Any], spec: Any) -> Any:
    _install_kaggle_stub()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict[str, Any] = {"__name__": f"nb_{nb_path.stem}"}
    marker = "smart_buildings_inference_server.SmartBuildingsInferenceServer("

    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        if marker in src:
            src = src[: src.index(marker)]
        # Skip Kaggle data-root path check cells & server `.run(...)` tail
        filtered = []
        for line in src.splitlines():
            if "Attach the Smart Buildings competition data" in line:
                filtered.append("    DATA_ROOT = Path('.')")
                continue
            if "SmartBuildingsInferenceServer(" in line and ".run(" in line:
                break
            filtered.append(line)
        cell_code = "\n".join(filtered).strip()
        if cell_code:
            exec(compile(cell_code, f"{nb_path}#cell{idx}", "exec"), ns)

    cls = ns[class_name]
    return cls(meta, spec)


def _build_policy(policy_key: str, meta: dict[str, Any], spec: Any) -> Any:
    if policy_key in NOTEBOOK_REGISTRY:
        nb_path, cls_name = NOTEBOOK_REGISTRY[policy_key]
        return _load_policy_from_notebook(nb_path, cls_name, meta, spec)
    if policy_key == "method4":
        from methods.method4.policy import Method4Policy
        return Method4Policy(meta, spec)
    if policy_key == "method5":
        from methods.method5.policy import Method5Policy
        return Method5Policy(meta, spec)
    if policy_key == "method6":
        from methods.method6.policy import Method6Policy
        return Method6Policy(meta, spec)
    if policy_key == "method7":
        from methods.method7.policy import Method7Policy
        return Method7Policy(meta, spec)
    if policy_key == "pid_water":
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        return PIDWaterResetPolicy(meta, spec)
    raise ValueError(f"Unknown policy key: {policy_key}")


def _run_one(job: tuple[str, str, str, str, int]) -> dict[str, Any]:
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

    policy = _build_policy(policy_key, meta, spec)
    tracker.reset()
    obs = tracker.last_obs
    act_s = 0.0
    t0 = time.perf_counter()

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
    elec_usd = float(sum(float(r.get("electricity_energy_cost", 0.0)) for r in rc))
    gas_usd = float(sum(float(r.get("natural_gas_energy_cost", 0.0)) for r in rc))
    carbon_kg = float(sum(float(r.get("carbon_emitted", 0.0)) for r in rc))
    ms_step = 1000.0 * act_s / max(1, len(rewards))

    del policy, tracker, env, meta
    gc.collect()

    return {
        "scenario": f"{building}/{weather}",
        "policy": policy_key,
        "steps": int(len(rewards)),
        "lb": round(lb, 6),
        "c_lb": round(c_lb, 6),
        "e_lb": round(e_lb, 6),
        "cb_lb": round(cb_lb, 6),
        "elec_usd": round(elec_usd, 2),
        "gas_usd": round(gas_usd, 2),
        "carbon_kg": round(carbon_kg, 1),
        "ms_step": round(ms_step, 2),
        "wall_s": round(wall_s, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Local benchmark for V8 notebooks vs Methods 4-8.")
    ap.add_argument(
        "--policies",
        nargs="+",
        default=["v8a", "v8b", "v8c", "v7_pro", "method4", "method8"],
        help="Policies to evaluate (choices: v8a v8b v8c v7_pro v6 method4 method5 method6 method7 method8 pid_water)",
    )
    ap.add_argument("--steps", type=int, default=1152, help="Steps per scenario (288=1d, 1152=4d, 8640=30d)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes (keep <=5 on 16GB RAM)")
    ap.add_argument("--fast", action="store_true", help="Fast 2-scenario x 576-step check")
    ap.add_argument("--scenarios", nargs="+", default=None, help="Optional subset, e.g. building_train_8/phoenix_4")
    ap.add_argument("--out", default=str(METHODS_DIR / "my_method" / "v8_local_results.json"))
    args = ap.parse_args()

    if args.fast:
        scenarios = FAST_SCENARIOS
        steps = min(args.steps, 576) if args.steps == 1152 else args.steps
    elif args.scenarios:
        want = set(args.scenarios)
        scenarios = [s for s in ALL_SCENARIOS if f"{s[1]}/{s[2]}" in want]
        if not scenarios:
            raise ValueError(f"No matching scenarios in {want}. Available: {[f'{s[1]}/{s[2]}' for s in ALL_SCENARIOS]}")
        steps = args.steps
    else:
        scenarios = ALL_SCENARIOS
        steps = args.steps

    jobs = [(sub, b, w, p, steps) for sub, b, w in scenarios for p in args.policies]
    print(f"=== Running {len(jobs)} jobs ({len(scenarios)} scenarios x {len(args.policies)} policies, steps={steps}, workers={args.workers}) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            print(
                f"  [{i:2d}/{len(jobs)}] {r['scenario']:30s} | {r['policy']:10s} | "
                f"LB={r['lb']:.5f} (C={r['c_lb']:.5f}, E={r['e_lb']:.5f}, Cb={r['cb_lb']:.5f}) | "
                f"{r['ms_step']:.2f}ms | {r['wall_s']:.1f}s",
                flush=True,
            )

    summary = []
    for p in args.policies:
        pr = [r for r in rows if r["policy"] == p]
        summary.append({
            "policy": p,
            "mean_lb": round(float(np.mean([r["lb"] for r in pr])), 6),
            "mean_c": round(float(np.mean([r["c_lb"] for r in pr])), 6),
            "mean_e": round(float(np.mean([r["e_lb"] for r in pr])), 6),
            "mean_cb": round(float(np.mean([r["cb_lb"] for r in pr])), 6),
            "mean_ms": round(float(np.mean([r["ms_step"] for r in pr])), 2),
            "per_scenario": {r["scenario"]: r["lb"] for r in pr},
        })
    summary.sort(key=lambda x: x["mean_lb"])

    print("\n=== LOCAL BENCHMARK LEADERBOARD (Lower LB = Better) ===", flush=True)
    for rank, s in enumerate(summary, 1):
        print(
            f"  #{rank:2d} {s['policy']:10s} | Mean LB={s['mean_lb']:.6f} | "
            f"C={s['mean_c']:.5f} E={s['mean_e']:.5f} Cb={s['mean_cb']:.5f} | {s['mean_ms']:.2f} ms/step",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps({"steps": steps, "wall_s": round(time.perf_counter() - t0, 1), "summary": summary, "raw": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

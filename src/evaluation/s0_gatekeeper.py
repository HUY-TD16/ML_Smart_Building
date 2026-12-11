#!/usr/bin/env python3
"""Phase S0 — Forensic One-Flag Ablation (`ml_v7` vs `ml_v6`) & Unified Multi-Gate Verification.

Implements the S0 evaluation gates from `.agent/plan_sub_009.md`:
  - `--mode forensic`: Pinpoints which `ml_v7` flag (`ASHP`, `RECIRC_FLOWCAP`, `3NODE`) caused
    the `+0.00003` Kaggle Public LB regression vs `ml_v6` (0.00922), alongside `ml_v6_commissioned`.
  - `--mode gate`: Evaluates any policy set on `boiler6`, `boiler30`, or `ood12` with:
      * Mean Leaderboard Score + weighted decomposition (`W_Comf`, `W_Ener`, `W_Carb`)
      * `CVaR-20%` (`P10` Dulac-Arnold worst-20% tail risk)
      * Climate-Shift Breakdown (`P03` BEAVER)
      * Observer Physics Sign Consistency `ARC` (`P07` BuilDyn) & `MASE` vs Persistence (`P09` GenTL)
      * `boilerfix` Integrity Gap (`P04` Shieh & Fu PR #2)
      * Mean / p95 inference latency (`<= 2.2 ms/step` gate)

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.s0_gatekeeper --mode forensic --steps 2016 --jobs 4
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.s0_gatekeeper --mode gate --suite ood12 --policies ml_v6_strict_dominance,ml_v7_auto_plant_sysid,ml_v6_commissioned --steps 1440 --jobs 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT = REPO_ROOT / "starter_kit"
TRAIN_SCENARIOS_DIR = STARTER_KIT / "smart_buildings" / "training_scenarios"
OOD_SUITE_DIR = REPO_ROOT / "data" / "ood_multiplant_suite"
OUT_DIR = REPO_ROOT / "data"

for _p in (str(REPO_ROOT), str(STARTER_KIT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BOILER6_SCENARIOS = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_1", "phoenix_5"),
    ("building_train_4", "singapore_3"),
    ("building_train_7", "atlanta_8"),
]


def _discover_scenarios(suite: str) -> list[dict[str, str]]:
    if suite == "boiler6":
        items = []
        for bldg, weather in BOILER6_SCENARIOS:
            cfg = TRAIN_SCENARIOS_DIR / bldg / weather / "config.gin"
            if not cfg.exists():
                raise FileNotFoundError(f"Missing scenario config: {cfg}")
            climate = weather.split("_")[0]
            items.append({
                "name": f"{bldg}/{weather}",
                "climate": climate,
                "cfg_dir": str(cfg.parent),
            })
        return items

    if suite == "boiler30":
        items = []
        for cfg in sorted(TRAIN_SCENARIOS_DIR.glob("building_train_*/*/config.gin")):
            bldg = cfg.parent.parent.name
            weather = cfg.parent.name
            items.append({
                "name": f"{bldg}/{weather}",
                "climate": weather.split("_")[0],
                "cfg_dir": str(cfg.parent),
            })
        if not items:
            raise FileNotFoundError(f"No train scenarios found under {TRAIN_SCENARIOS_DIR}")
        return items

    if suite == "ood12":
        manifest_path = OOD_SUITE_DIR / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing {manifest_path}. Run `python -m src.evaluation.ood_multiplant_suite --generate` first."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = []
        for row in manifest:
            sc_name = row["name"]
            climate = str(row.get("weather_preset", sc_name.split("_")[-1])).split("_")[0]
            items.append({
                "name": sc_name,
                "climate": climate,
                "slice": str(row.get("slice", "OOD")),
                "cfg_dir": str(OOD_SUITE_DIR / sc_name),
            })
        return items

    raise ValueError(f"Unknown suite '{suite}'. Choose from: boiler6, boiler30, ood12")


def _instantiate_s0_policy(policy_name: str, meta: dict[str, Any], action_spec: Any) -> Any:
    from src.policies import CUSTOM_POLICIES
    from src.policies.ml_v7_auto_plant_sysid import MLV7AutoPlantSysIDPolicy

    if policy_name == "ml_v7_ashp_only":
        class MLV7AshpOnly(MLV7AutoPlantSysIDPolicy):
            name = "ml_v7_ashp_only"
            ENABLE_ASHP_SYSID = True
            ENABLE_RECIRC_FLOWCAP_SYSID = False
            ENABLE_3NODE_AND_OAT_FCST = False
        return MLV7AshpOnly(meta, action_spec)

    if policy_name == "ml_v7_recirc_only":
        class MLV7RecircOnly(MLV7AutoPlantSysIDPolicy):
            name = "ml_v7_recirc_only"
            ENABLE_ASHP_SYSID = False
            ENABLE_RECIRC_FLOWCAP_SYSID = True
            ENABLE_3NODE_AND_OAT_FCST = False
        return MLV7RecircOnly(meta, action_spec)

    if policy_name == "ml_v7_3node_only":
        class MLV7ThreeNodeOnly(MLV7AutoPlantSysIDPolicy):
            name = "ml_v7_3node_only"
            ENABLE_ASHP_SYSID = False
            ENABLE_RECIRC_FLOWCAP_SYSID = False
            ENABLE_3NODE_AND_OAT_FCST = True
        return MLV7ThreeNodeOnly(meta, action_spec)

    if policy_name not in CUSTOM_POLICIES:
        raise KeyError(f"Unknown policy '{policy_name}'. Available: {', '.join(sorted(CUSTOM_POLICIES))}")
    return CUSTOM_POLICIES[policy_name](meta, action_spec)


def _eval_one_s0_job(sc: dict[str, str], policy_name: str, steps: int) -> dict[str, Any]:
    os.chdir(STARTER_KIT)
    from smart_buildings import evaluate as sb

    cfg_dir = Path(sc["cfg_dir"])
    env = sb.load_hybrid_environment(cfg_dir / "config.gin")
    meta = sb.create_building_meta_data(env, cfg_dir)
    pol = _instantiate_s0_policy(policy_name, meta, env.action_spec())

    obs, _ = env.reset()
    latencies_ms: list[float] = []

    tot_loss = 0.0
    w_comf = 0.0
    w_ener = 0.0
    w_carb = 0.0

    # P07 BuilDyn ARC & P09 GenTL MASE on policy's internal 1-step observer (when available)
    arc_correct = 0
    arc_total = 0
    obs_abs_err = 0.0
    pers_abs_err = 0.0
    err_count = 0
    prev_seen: np.ndarray | None = None
    prev_pred_next: np.ndarray | None = None

    # P04 boilerfix billing gap diagnostic (mean positive setpoint-vs-tank delta when idle)
    hvac = env.building.simulator._hvac
    hws = hvac.hot_water_system
    is_ashp = type(hws._heat_source).__name__ == "AirSourceHeatPump"
    boiler_gap_sum = 0.0
    boiler_gap_steps = 0

    n_run = 0
    for _ in range(steps):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Capture 1-step observer prediction (if policy exposes `_zone_temperatures` + `seen` + `applied`)
        if prev_seen is not None and prev_pred_next is not None and hasattr(pol, "seen") and pol.seen is not None:
            curr_seen = np.asarray(pol.seen, dtype=np.float64)
            if curr_seen.shape == prev_seen.shape:
                dy_true = curr_seen - prev_seen
                dy_pred = prev_pred_next - prev_seen
                # ARC on non-trivial temperature moves (> 0.02 K)
                sig_mask = np.abs(dy_true) > 0.02
                if np.any(sig_mask):
                    arc_correct += int(np.sum((dy_true[sig_mask] * dy_pred[sig_mask]) > 0.0))
                    arc_total += int(np.sum(sig_mask))
                obs_abs_err += float(np.sum(np.abs(curr_seen - prev_pred_next)))
                pers_abs_err += float(np.sum(np.abs(dy_true)))
                err_count += int(curr_seen.size)

        if hasattr(pol, "seen") and pol.seen is not None and hasattr(pol, "_predict") and hasattr(pol, "applied") and pol.applied:
            prev_seen = np.asarray(pol.seen, dtype=np.float64).copy()
            try:
                rec = pol.applied[-1]
                prev_pred_next = np.asarray(
                    pol._predict(prev_seen, rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]),
                    dtype=np.float64,
                )
            except Exception:
                prev_pred_next = None

        obs, r, term, trunc, _ = env.step(act)
        ri = env.building.reward_info
        rr = env.reward_function.compute_reward(ri)
        sc_val = float(rr.reward_scale) if rr.reward_scale else 1.0

        tot_loss += abs(float(r))
        w_comf += abs(float(rr.productivity_weight) * float(rr.normalized_productivity_regret) * sc_val)
        w_ener += abs(float(rr.energy_cost_weight) * float(rr.normalized_energy_cost) * sc_val)
        w_carb += abs(float(rr.carbon_emission_weight) * float(rr.normalized_carbon_emission) * sc_val)
        n_run += 1

        if not is_ashp:
            t_sp = float(getattr(hws._heat_source, "supply_water_temperature_setpoint", 310.0))
            t_sens = float(getattr(hws, "supply_water_temperature_sensor", t_sp))
            boiler_gap_sum += abs(t_sp - t_sens)
            boiler_gap_steps += 1

        if term or trunc:
            break

    denom = max(n_run, 1)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "scenario": sc["name"],
        "climate": sc["climate"],
        "slice": sc.get("slice", "BOILER"),
        "policy": policy_name,
        "steps": n_run,
        "score": tot_loss / denom,
        "w_comf": w_comf / denom,
        "w_ener": w_ener / denom,
        "w_carb": w_carb / denom,
        "arc_pct": (100.0 * arc_correct / arc_total) if arc_total > 0 else float("nan"),
        "mase": (obs_abs_err / max(pers_abs_err, 1e-9)) if err_count > 0 else float("nan"),
        "boiler_gap_k": (boiler_gap_sum / boiler_gap_steps) if boiler_gap_steps > 0 else 0.0,
        "ms_mean": float(np.mean(lat_arr)) if lat_arr.size else 0.0,
        "ms_p95": float(np.percentile(lat_arr, 95)) if lat_arr.size else 0.0,
        "plant_detected_ashp": bool(getattr(pol, "is_ashp", False)),
        "true_is_ashp": bool(is_ashp),
    }


def _summarize_policy(rows: list[dict[str, Any]], ref_map: dict[str, float] | None) -> dict[str, Any]:
    scores = np.array([r["score"] for r in rows], dtype=np.float64)
    k_cvar = max(1, int(np.ceil(0.20 * scores.size)))
    cvar20 = float(np.mean(np.sort(scores)[-k_cvar:]))

    arc_vals = [r["arc_pct"] for r in rows if np.isfinite(r["arc_pct"])]
    mase_vals = [r["mase"] for r in rows if np.isfinite(r["mase"])]

    mean_score = float(np.mean(scores))
    delta_pct = float("nan")
    wins = losses = ties = 0
    if ref_map:
        ref_scores = np.array([ref_map[r["scenario"]] for r in rows], dtype=np.float64)
        delta_pct = 100.0 * (mean_score - float(np.mean(ref_scores))) / max(float(np.mean(ref_scores)), 1e-12)
        for r in rows:
            d = r["score"] - ref_map[r["scenario"]]
            if d < -1e-6:
                wins += 1
            elif d > 1e-6:
                losses += 1
            else:
                ties += 1

    by_climate: dict[str, float] = {}
    for cl in sorted({r["climate"] for r in rows}):
        by_climate[cl] = float(np.mean([r["score"] for r in rows if r["climate"] == cl]))

    ashp_acc = float(np.mean([r["plant_detected_ashp"] == r["true_is_ashp"] for r in rows])) * 100.0
    return {
        "mean_score": mean_score,
        "delta_vs_ref_pct": delta_pct,
        "w_l_t": f"{wins}W/{losses}L/{ties}T" if ref_map else "-",
        "w_comf": float(np.mean([r["w_comf"] for r in rows])),
        "w_ener": float(np.mean([r["w_ener"] for r in rows])),
        "w_carb": float(np.mean([r["w_carb"] for r in rows])),
        "cvar20": cvar20,
        "arc_pct": float(np.mean(arc_vals)) if arc_vals else float("nan"),
        "mase": float(np.mean(mase_vals)) if mase_vals else float("nan"),
        "boiler_gap_k": float(np.mean([r["boiler_gap_k"] for r in rows])),
        "ms_mean": float(np.mean([r["ms_mean"] for r in rows])),
        "ms_p95": float(np.max([r["ms_p95"] for r in rows])),
        "ashp_id_acc_pct": ashp_acc,
        "by_climate": by_climate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase S0 Forensic Ablation & Multi-Gate Evaluator")
    parser.add_argument("--mode", choices=["forensic", "gate"], default="forensic")
    parser.add_argument("--suite", choices=["boiler6", "boiler30", "ood12"], default="boiler6")
    parser.add_argument(
        "--policies",
        type=str,
        default="ml_v6_strict_dominance,ml_v7_auto_plant_sysid,ml_v6_commissioned",
        help="Comma-separated policy names (used in --mode gate)",
    )
    parser.add_argument("--steps", type=int, default=2016, help="Steps per scenario (2016=7d, 8640=30d)")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel worker processes")
    args = parser.parse_args()

    if args.mode == "forensic":
        policies = [
            "ml_v6_strict_dominance",
            "ml_v7_ashp_only",
            "ml_v7_recirc_only",
            "ml_v7_3node_only",
            "ml_v7_auto_plant_sysid",
            "ml_v6_commissioned",
        ]
    else:
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]

    scenarios = _discover_scenarios(args.suite)
    tasks = [(sc, pol) for pol in policies for sc in scenarios]
    print(f"[S0 Gatekeeper] mode={args.mode} | suite={args.suite} ({len(scenarios)} scenarios) | "
          f"policies={len(policies)} | steps={args.steps} | jobs={args.jobs}")

    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    if args.jobs <= 1:
        for sc, pol in tasks:
            res = _eval_one_s0_job(sc, pol, args.steps)
            results.append(res)
            print(f"  done: {pol:26s} | {sc['name']:30s} | score={res['score']:.5f} "
                  f"(C={res['w_comf']:.5f}) | {res['ms_mean']:.2f} ms")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            fut_map = {ex.submit(_eval_one_s0_job, sc, pol, args.steps): (sc, pol) for sc, pol in tasks}
            for fut in concurrent.futures.as_completed(fut_map):
                res = fut.result()
                results.append(res)
                print(f"  done: {res['policy']:26s} | {res['scenario']:30s} | score={res['score']:.5f} "
                      f"(C={res['w_comf']:.5f}) | {res['ms_mean']:.2f} ms")

    elapsed = time.perf_counter() - t_start
    ref_pol = "ml_v6_strict_dominance" if "ml_v6_strict_dominance" in policies else policies[0]
    ref_map = {r["scenario"]: r["score"] for r in results if r["policy"] == ref_pol}

    print("\n" + "=" * 118)
    print(f"S0 MULTI-GATE SUMMARY (suite={args.suite}, steps={args.steps}, ref={ref_pol}, elapsed={elapsed:.1f}s)")
    print("=" * 118)
    hdr = (
        f"{'Policy':26s} | {'Mean':>8s} | {'Delta':>7s} | {'W/L/T':>9s} | "
        f"{'W_Comf':>8s} | {'CVaR20':>8s} | {'ARC%':>6s} | {'MASE':>5s} | {'GapK':>5s} | {'ms(p95)':>11s} | {'ASHP%':>5s}"
    )
    print(hdr)
    print("-" * 118)

    summaries: dict[str, dict[str, Any]] = {}
    for pol in policies:
        p_rows = [r for r in results if r["policy"] == pol]
        s = _summarize_policy(p_rows, ref_map if pol != ref_pol else None)
        summaries[pol] = s
        d_str = f"{s['delta_vs_ref_pct']:+6.2f}%" if np.isfinite(s["delta_vs_ref_pct"]) else "   BASE"
        arc_str = f"{s['arc_pct']:5.1f}%" if np.isfinite(s["arc_pct"]) else "   n/a"
        mase_str = f"{s['mase']:5.3f}" if np.isfinite(s["mase"]) else "  n/a"
        print(
            f"{pol:26s} | {s['mean_score']:8.5f} | {d_str:>7s} | {s['w_l_t']:>9s} | "
            f"{s['w_comf']:8.5f} | {s['cvar20']:8.5f} | {arc_str:>6s} | {mase_str:>5s} | "
            f"{s['boiler_gap_k']:5.2f} | {s['ms_mean']:4.2f} ({s['ms_p95']:4.2f}) | {s['ashp_id_acc_pct']:5.1f}"
        )

    print("\nClimate-Shift Breakdown (Mean Score per Climate, P03 BEAVER):")
    climates = sorted({r["climate"] for r in results})
    print(f"{'Policy':26s} | " + " | ".join(f"{c:>10s}" for c in climates))
    print("-" * (29 + 13 * len(climates)))
    for pol in policies:
        bc = summaries[pol]["by_climate"]
        print(f"{pol:26s} | " + " | ".join(f"{bc.get(c, float('nan')):10.5f}" for c in climates))

    out_path = OUT_DIR / f"s0_gatekeeper_{args.mode}_{args.suite}_{args.steps}.json"
    out_path.write_text(json.dumps({"summaries": summaries, "rows": results}, indent=2), encoding="utf-8")
    print(f"\nSaved detailed S0 report -> {out_path}")


if __name__ == "__main__":
    main()

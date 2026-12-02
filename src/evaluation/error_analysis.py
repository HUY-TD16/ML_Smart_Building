#!/usr/bin/env python3
"""Step 2 Error Analysis: climate, weighted component, baseline gap, and time-series diagnostics.

Computes exact weighted leaderboard loss decomposition (`0.6*|Comfort| + 0.2*Energy + 0.2*Carbon`)
across all 5 climate stations, compares each scenario against `baseline_returns.json`, and
dissects `reward_components.csv`, `ahu_log.csv`, and `timeseries.csv` on worst-case slices.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.error_analysis starter_kit/results/v4_arctic_heat_full
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"
BASELINE_FILE = STARTER_KIT_DIR / "baseline_returns.json"
SCENARIOS_DIR = STARTER_KIT_DIR / "smart_buildings" / "training_scenarios"


def _parse_comfort_window(scen_key: str) -> tuple[float, float]:
    """Read `(heating_setpoint_day, cooling_setpoint_day)` in Kelvin from scenario `config.gin`."""
    gin_path = SCENARIOS_DIR / scen_key / "config.gin"
    lo_k, hi_k = 294.0, 297.0
    if not gin_path.exists():
        return lo_k, hi_k
    for line in gin_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("heating_setpoint_day"):
            lo_k = float(s.split("=")[1].strip())
        elif s.startswith("cooling_setpoint_day"):
            hi_k = float(s.split("=")[1].strip())
    return lo_k, hi_k


def _analyze_scenario_csvs(scen_dir: Path, lo_k: float, hi_k: float) -> dict[str, Any]:
    """Extract time-of-day loss, gas vs electric cost, OAT, AHU flow, and cold/hot zone stats."""
    rc_path = scen_dir / "reward_components.csv"
    ahu_path = scen_dir / "ahu_log.csv"
    ts_path = scen_dir / "timeseries.csv"

    # Bucket weighted step loss by local clock window: night, pre-cond (05-06), morning (06-09), core (09-19)
    buckets = {"night_19_05": 0.0, "pre_05_06": 0.0, "morn_06_09": 0.0, "work_09_19": 0.0}
    bucket_comf = {"night_19_05": 0.0, "pre_05_06": 0.0, "morn_06_09": 0.0, "work_09_19": 0.0}
    elec_cost_sum = 0.0
    gas_cost_sum = 0.0
    n_steps = 0

    if rc_path.exists():
        with open(rc_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                n_steps += 1
                ts = row["timestamp"]
                hour = int(ts[11:13])
                # Step loss = -agent_reward (non-negative; weights 0.6/0.2/0.2 already applied)
                step_loss = -float(row["agent_reward"])
                w_comf = 0.6 * abs(float(row["normalized_productivity_regret"]))
                elec_cost_sum += float(row["electricity_energy_cost"])
                gas_cost_sum += float(row["natural_gas_energy_cost"])
                if 5 <= hour < 6:
                    b = "pre_05_06"
                elif 6 <= hour < 9:
                    b = "morn_06_09"
                elif 9 <= hour < 19:
                    b = "work_09_19"
                else:
                    b = "night_19_05"
                buckets[b] += step_loss
                bucket_comf[b] += w_comf

    denom = max(n_steps, 1)
    buckets = {k: v / denom for k, v in buckets.items()}
    bucket_comf = {k: v / denom for k, v in bucket_comf.items()}

    # Weather & AHU flow diagnostics (Kelvin -> Celsius for readability; flow in m^3/s)
    oat_c_mean, oat_c_min, oat_c_max = float("nan"), float("nan"), float("nan")
    flow_mean, run_frac = float("nan"), float("nan")
    start_date = ""
    if ahu_path.exists():
        oats: list[float] = []
        flows: list[float] = []
        runs: list[float] = []
        with open(ahu_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            flow_cols: list[str] | None = None
            run_cols: list[str] | None = None
            for idx, row in enumerate(reader):
                if idx == 0:
                    start_date = row["timestamp"][:10]
                    flow_cols = [c for c in row if c.startswith("ahu_flow_rates_")]
                    run_cols = [c for c in row if c.startswith("ahu_run_cmds_")]
                oats.append(float(row["outside_air"]) - 273.15)
                flows.append(sum(float(row[c]) for c in (flow_cols or [])))
                runs.append(1.0 if any(float(row[c]) > 0.5 for c in (run_cols or [])) else 0.0)
        if oats:
            oat_arr = np.asarray(oats, dtype=np.float64)
            oat_c_mean, oat_c_min, oat_c_max = float(oat_arr.mean()), float(oat_arr.min()), float(oat_arr.max())
            flow_mean = float(np.mean(flows))
            run_frac = float(np.mean(runs))

    # Occupied thermal violation direction from timeseries.csv (zone_k_temp in Kelvin)
    cold_deg_steps = 0.0
    hot_deg_steps = 0.0
    quad_cold_frac = 0.0
    occ_zone_steps = 0
    min_occ_zone_k = float("inf")
    max_occ_zone_k = float("-inf")
    worst_cold_zone = ""
    worst_hot_zone = ""

    if ts_path.exists():
        with open(ts_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            z_cols: list[str] = []
            z_cold_sum: np.ndarray | None = None
            z_hot_sum: np.ndarray | None = None
            quad_cnt = 0
            for idx, row in enumerate(reader):
                if idx == 0:
                    z_cols = [c for c in row if c.startswith("zone_") and c.endswith("_temp")]
                    z_cold_sum = np.zeros(len(z_cols), dtype=np.float64)
                    z_hot_sum = np.zeros(len(z_cols), dtype=np.float64)
                if float(row["occupancy"]) <= 0.0 or not z_cols:
                    continue
                temps = np.asarray([float(row[c]) for c in z_cols], dtype=np.float64)
                cold = np.maximum(0.0, lo_k - temps)
                hot = np.maximum(0.0, temps - hi_k)
                assert z_cold_sum is not None and z_hot_sum is not None
                z_cold_sum += cold
                z_hot_sum += hot
                cold_deg_steps += float(cold.sum())
                hot_deg_steps += float(hot.sum())
                # Quadratic productivity penalty kicks in > 5.0 K outside [lo_k, hi_k]
                quad_cnt += int(np.sum((cold > 5.0) | (hot > 5.0)))
                occ_zone_steps += temps.size
                min_occ_zone_k = min(min_occ_zone_k, float(temps.min()))
                max_occ_zone_k = max(max_occ_zone_k, float(temps.max()))

            if z_cols and z_cold_sum is not None and z_hot_sum is not None and occ_zone_steps > 0:
                worst_cold_zone = f"{z_cols[int(np.argmax(z_cold_sum))]} ({z_cold_sum.max() / (occ_zone_steps / len(z_cols)):.2f}K avg)"
                worst_hot_zone = f"{z_cols[int(np.argmax(z_hot_sum))]} ({z_hot_sum.max() / (occ_zone_steps / len(z_cols)):.2f}K avg)"
                quad_cold_frac = quad_cnt / float(occ_zone_steps)

    tot_deg = max(cold_deg_steps + hot_deg_steps, 1e-9)
    return {
        "start_date": start_date,
        "oat_c_mean": oat_c_mean,
        "oat_c_min": oat_c_min,
        "oat_c_max": oat_c_max,
        "flow_mean": flow_mean,
        "run_frac": run_frac,
        "elec_cost_usd": elec_cost_sum,
        "gas_cost_usd": gas_cost_sum,
        "buckets": buckets,
        "bucket_comf": bucket_comf,
        "cold_share_pct": 100.0 * cold_deg_steps / tot_deg if (cold_deg_steps + hot_deg_steps) > 0 else 0.0,
        "hot_share_pct": 100.0 * hot_deg_steps / tot_deg if (cold_deg_steps + hot_deg_steps) > 0 else 0.0,
        "mean_occ_cold_k": cold_deg_steps / max(occ_zone_steps, 1),
        "mean_occ_hot_k": hot_deg_steps / max(occ_zone_steps, 1),
        "quad_viol_pct": 100.0 * quad_cold_frac,
        "min_occ_zone_c": min_occ_zone_k - 273.15 if np.isfinite(min_occ_zone_k) else float("nan"),
        "max_occ_zone_c": max_occ_zone_k - 273.15 if np.isfinite(max_occ_zone_k) else float("nan"),
        "worst_cold_zone": worst_cold_zone,
        "worst_hot_zone": worst_hot_zone,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=STARTER_KIT_DIR / "results" / "v4_arctic_heat_full",
        help="Path to evaluation results directory",
    )
    parser.add_argument("--policy", default=None, help="Policy name (auto-detected if omitted)")
    parser.add_argument("--top-n", type=int, default=10, help="Number of worst scenarios for deep dive")
    args = parser.parse_args()

    root = args.results_dir
    if not root.exists() and (STARTER_KIT_DIR / root).exists():
        root = STARTER_KIT_DIR / root

    summaries = sorted(root.glob("building_*/*/*/summary.json"))
    if not summaries:
        print(f"No summary.json found under {root}")
        return 1

    policies = sorted({f.parts[-2] for f in summaries})
    policy = args.policy or policies[0]
    baselines = json.loads(BASELINE_FILE.read_text(encoding="utf-8")) if BASELINE_FILE.exists() else {}

    records: list[dict[str, Any]] = []
    for f in summaries:
        if f.parts[-2] != policy:
            continue
        scen = f"{f.parts[-4]}/{f.parts[-3]}"
        building, weather = f.parts[-4], f.parts[-3]
        climate = weather.rsplit("_", 1)[0]
        s = json.loads(f.read_text(encoding="utf-8"))
        steps = max(int(s.get("total_steps", 8640)), 1)

        w_c = float(s.get("productivity_weight", 0.6))
        w_e = float(s.get("energy_weight", 0.2))
        w_g = float(s.get("carbon_weight", 0.2))

        score = abs(float(s["total_reward"])) / steps
        comf_w = w_c * abs(float(s["total_normalized_productivity_regret"])) / steps
        ener_w = w_e * float(s["total_normalized_energy_cost"]) / steps
        carb_w = w_g * float(s["total_normalized_carbon_emission"]) / steps

        b_dict = baselines.get(scen, {})
        pid_w_score = abs(float(b_dict["pid_water"])) / 8640.0 if "pid_water" in b_dict else float("nan")
        best_base_name = max(b_dict, key=b_dict.get) if b_dict else "n/a"
        best_base_score = abs(float(b_dict[best_base_name])) / 8640.0 if b_dict else float("nan")

        lo_k, hi_k = _parse_comfort_window(scen)
        diag = _analyze_scenario_csvs(f.parent, lo_k, hi_k)

        records.append({
            "scenario": scen,
            "building": building,
            "weather": weather,
            "climate": climate,
            "steps": steps,
            "score": score,
            "comf_w": comf_w,
            "ener_w": ener_w,
            "carb_w": carb_w,
            "pid_water": pid_w_score,
            "delta_pid_water": score - pid_w_score,
            "best_base_name": best_base_name,
            "best_base_score": best_base_score,
            "delta_best_base": score - best_base_score,
            **diag,
        })

    n_scen = len(records)
    tot_score = sum(r["score"] for r in records) / n_scen
    tot_comf = sum(r["comf_w"] for r in records) / n_scen
    tot_ener = sum(r["ener_w"] for r in records) / n_scen
    tot_carb = sum(r["carb_w"] for r in records) / n_scen
    tot_pidw = sum(r["pid_water"] for r in records) / n_scen

    print("\n" + "=" * 108)
    print(f"STEP 2 ERROR ANALYSIS — POLICY: `{policy}` ({n_scen} scenarios, lower is better)")
    print("=" * 108)
    print(
        f"Overall Leaderboard Score : {tot_score:.5f}  (vs pid_water: {tot_pidw:.5f}, delta: {tot_score - tot_pidw:+.5f})\n"
        f"  - Weighted Comfort (0.6): {tot_comf:.5f}  ({100.0 * tot_comf / tot_score:5.1f}% of total loss)\n"
        f"  - Weighted Energy  (0.2): {tot_ener:.5f}  ({100.0 * tot_ener / tot_score:5.1f}% of total loss)\n"
        f"  - Weighted Carbon  (0.2): {tot_carb:.5f}  ({100.0 * tot_carb / tot_score:5.1f}% of total loss)"
    )

    # --- TABLE 1: BY 5 CLIMATES ---
    by_clim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_clim[r["climate"]].append(r)

    print("\n--- 1. BREAKDOWN BY 5 CLIMATE REGIMES (WEIGHTED CONTRIBUTIONS) ---")
    hdr1 = (
        f"{'Climate':<11} | {'N':>2} | {'MeanScore':>9} | {'%TotLoss':>8} | "
        f"{'W_Comf (0.6)':>14} | {'W_Ener (0.2)':>14} | {'W_Carb (0.2)':>14} | "
        f"{'pid_water':>9} | {'Delta':>8} | {'W/L vs pid_w':>12}"
    )
    print(hdr1)
    print("-" * len(hdr1))
    sum_all_scores = sum(r["score"] for r in records)
    for clim, rows in sorted(by_clim.items(), key=lambda kv: -sum(x["score"] for x in kv[1])):
        m_s = sum(x["score"] for x in rows) / len(rows)
        m_c = sum(x["comf_w"] for x in rows) / len(rows)
        m_e = sum(x["ener_w"] for x in rows) / len(rows)
        m_g = sum(x["carb_w"] for x in rows) / len(rows)
        m_pw = sum(x["pid_water"] for x in rows) / len(rows)
        share_tot = 100.0 * sum(x["score"] for x in rows) / sum_all_scores
        wins = sum(1 for x in rows if x["score"] < x["pid_water"])
        losses = len(rows) - wins
        print(
            f"{clim:<11} | {len(rows):>2d} | {m_s:>9.5f} | {share_tot:>7.1f}% | "
            f"{m_c:>7.5f} ({100*m_c/m_s:>4.0f}%) | {m_e:>7.5f} ({100*m_e/m_s:>4.0f}%) | "
            f"{m_g:>7.5f} ({100*m_g/m_s:>4.0f}%) | {m_pw:>9.5f} | {m_s - m_pw:>+8.5f} | {wins:>5d}W / {losses:<4d}L"
        )

    # --- TABLE 2: BY BUILDING ---
    by_bldg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_bldg[r["building"]].append(r)

    print("\n--- 2. BREAKDOWN BY BUILDING ---")
    hdr_b = (
        f"{'Building':<17} | {'N':>2} | {'MeanScore':>9} | {'%TotLoss':>8} | "
        f"{'W_Comf':>8} | {'W_Ener':>8} | {'W_Carb':>8} | {'pid_water':>9} | {'Delta':>8} | {'W/L':>7}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    for bldg, rows in sorted(by_bldg.items(), key=lambda kv: -sum(x["score"] for x in kv[1])):
        m_s = sum(x["score"] for x in rows) / len(rows)
        m_c = sum(x["comf_w"] for x in rows) / len(rows)
        m_e = sum(x["ener_w"] for x in rows) / len(rows)
        m_g = sum(x["carb_w"] for x in rows) / len(rows)
        m_pw = sum(x["pid_water"] for x in rows) / len(rows)
        share_tot = 100.0 * sum(x["score"] for x in rows) / sum_all_scores
        wins = sum(1 for x in rows if x["score"] < x["pid_water"])
        print(
            f"{bldg:<17} | {len(rows):>2d} | {m_s:>9.5f} | {share_tot:>7.1f}% | "
            f"{m_c:>8.5f} | {m_e:>8.5f} | {m_g:>8.5f} | {m_pw:>9.5f} | {m_s - m_pw:>+8.5f} | {wins}W/{len(rows)-wins}L"
        )

    # --- TABLE 3: ALL 30 SCENARIOS SORTED BY SCORE ---
    print("\n--- 3. ALL SCENARIOS RANKED WORST-TO-BEST (WITH WEATHER & BASELINE COMPARISON) ---")
    hdr2 = (
        f"{'Scenario':<28} | {'Start':<10} | {'OAT(C) avg[min,max]':<20} | {'Score':>8} | "
        f"{'W_Comf':>7} | {'W_Ener':>7} | {'W_Carb':>7} | {'pid_w':>7} | {'Delta':>8} | {'Cold%':>5}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for r in sorted(records, key=lambda x: -x["score"]):
        oat_str = f"{r['oat_c_mean']:>5.1f}[{r['oat_c_min']:>5.1f},{r['oat_c_max']:>5.1f}]"
        print(
            f"{r['scenario']:<28} | {r['start_date']:<10} | {oat_str:<20} | {r['score']:>8.5f} | "
            f"{r['comf_w']:>7.5f} | {r['ener_w']:>7.5f} | {r['carb_w']:>7.5f} | "
            f"{r['pid_water']:>7.5f} | {r['delta_pid_water']:>+8.5f} | {r['cold_share_pct']:>4.0f}%"
        )

    # --- TABLE 4: DEEP DIVE ON TOP-N WORST SCENARIOS ---
    print(f"\n--- 4. TIME-OF-DAY, FUEL & ZONE THERMAL DIAGNOSTICS (TOP {args.top_n} WORST SCENARIOS) ---")
    hdr3 = (
        f"{'Scenario':<28} | {'Night':>7} | {'05-06':>7} | {'06-09':>7} | {'09-19':>7} | "
        f"{'Elec($)':>8} | {'Gas($)':>8} | {'OccMinC':>7} | {'Quad%':>5} | {'Flow':>5} | {'WorstColdZone'}"
    )
    print(hdr3)
    print("-" * len(hdr3))
    for r in sorted(records, key=lambda x: -x["score"])[: args.top_n]:
        b = r["buckets"]
        print(
            f"{r['scenario']:<28} | {b['night_19_05']:>7.5f} | {b['pre_05_06']:>7.5f} | "
            f"{b['morn_06_09']:>7.5f} | {b['work_09_19']:>7.5f} | "
            f"{r['elec_cost_usd']:>8.0f} | {r['gas_cost_usd']:>8.0f} | "
            f"{r['min_occ_zone_c']:>7.1f} | {r['quad_viol_pct']:>4.1f}% | {r['flow_mean']:>5.2f} | {r['worst_cold_zone']}"
        )
    print("=" * 108 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Deep error analysis for pid_water across all evaluated scenarios.

Breaks down reward into:
  1) Comfort (0.6) vs Energy (0.2) vs Carbon (0.2)
  2) Occupied vs Unoccupied timesteps
  3) Hourly profile (0..23h) to pinpoint morning ramp-up / transition losses
  4) Worst-zone vs median-zone temperature spread (heating/cooling conflicts)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings" / "smart_buildings" / "results"


def analyze_scenario(policy_dir: Path) -> dict | None:
    summary_file = policy_dir / "summary.json"
    ts_file = policy_dir / "timeseries.csv"
    rc_file = policy_dir / "reward_components.csv"
    if not (summary_file.exists() and ts_file.exists() and rc_file.exists()):
        return None

    with open(summary_file) as f:
        summary = json.load(f)

    ts = pd.read_csv(ts_file)
    rc = pd.read_csv(rc_file)
    n = min(len(ts), len(rc))
    ts = ts.iloc[:n].copy()
    rc = rc.iloc[:n].copy()

    w_p = summary.get("productivity_weight", 0.6)
    w_e = summary.get("energy_weight", 0.2)
    w_c = summary.get("carbon_weight", 0.2)
    w_sum = w_p + w_e + w_c

    # Per-step weighted losses (positive magnitudes, sum == -reward)
    comfort_loss = -rc["normalized_productivity_regret"].to_numpy(dtype=float) * (w_p / w_sum)
    energy_loss = rc["normalized_energy_cost"].to_numpy(dtype=float) * (w_e / w_sum)
    carbon_loss = rc["normalized_carbon_emission"].to_numpy(dtype=float) * (w_c / w_sum)
    total_loss = -ts["reward"].to_numpy(dtype=float)

    occ = ts["occupancy"].to_numpy(dtype=float)
    occ_mask = occ > 0.0
    unocc_mask = ~occ_mask

    # Parse local hour from ISO timestamp (keep original local offset)
    hours = pd.to_datetime(ts["timestamp"].str.slice(0, 19)).dt.hour.to_numpy()

    # Transition window: first 12 steps (1 hour) after occupancy transitions 0 -> >0
    occ_start = np.zeros(n, dtype=bool)
    occ_start[1:] = (occ[1:] > 0) & (occ[:-1] == 0)
    ramp_mask = np.zeros(n, dtype=bool)
    for idx in np.where(occ_start)[0]:
        ramp_mask[idx : min(n, idx + 12)] = True

    # Hourly mean total loss & comfort loss
    hourly_comfort = {int(h): float(comfort_loss[hours == h].sum()) for h in range(24)}
    hourly_energy_carbon = {
        int(h): float((energy_loss[hours == h] + carbon_loss[hours == h]).sum())
        for h in range(24)
    }
    top3_comfort_hours = sorted(hourly_comfort.items(), key=lambda kv: kv[1], reverse=True)[:3]

    # Zone spread (max - min across zones during occupied steps)
    zone_cols = [c for c in ts.columns if c.startswith("zone_") and c.endswith("_temp")]
    zone_temps = ts[zone_cols].to_numpy(dtype=float) if zone_cols else np.zeros((n, 1))
    occ_spread = (
        float(np.mean(np.ptp(zone_temps[occ_mask], axis=1))) if occ_mask.any() else 0.0
    )
    occ_max_spread = (
        float(np.max(np.ptp(zone_temps[occ_mask], axis=1))) if occ_mask.any() else 0.0
    )

    tot_sum = float(total_loss.sum()) or 1e-9
    c_sum = float(comfort_loss.sum())
    e_sum = float(energy_loss.sum())
    cb_sum = float(carbon_loss.sum())

    return {
        "scenario": f"{policy_dir.parents[1].name}/{policy_dir.parent.name}",
        "policy": policy_dir.name,
        "lb_score": float(-summary["avg_reward"]),
        "total_loss": tot_sum,
        "comfort_loss": c_sum,
        "comfort_pct": 100.0 * c_sum / tot_sum,
        "energy_loss": e_sum,
        "energy_pct": 100.0 * e_sum / tot_sum,
        "carbon_loss": cb_sum,
        "carbon_pct": 100.0 * cb_sum / tot_sum,
        "occ_loss_pct": 100.0 * float(total_loss[occ_mask].sum()) / tot_sum,
        "unocc_loss_pct": 100.0 * float(total_loss[unocc_mask].sum()) / tot_sum,
        "unocc_energy_carbon_pct_of_ec": 100.0
        * float((energy_loss[unocc_mask] + carbon_loss[unocc_mask]).sum())
        / max(e_sum + cb_sum, 1e-9),
        "morning_ramp_1h_comfort_pct": 100.0
        * float(comfort_loss[ramp_mask].sum())
        / max(c_sum, 1e-9),
        "top3_comfort_hours": [(h, round(v, 2)) for h, v in top3_comfort_hours],
        "mean_occ_zone_spread_K": occ_spread,
        "max_occ_zone_spread_K": occ_max_spread,
        "hourly_comfort": hourly_comfort,
        "hourly_energy_carbon": hourly_energy_carbon,
    }


def main() -> None:
    rows = []
    for pdir in sorted(RESULTS_ROOT.glob("*/*/pid_water")):
        res = analyze_scenario(pdir)
        if res is not None:
            rows.append(res)

    if not rows:
        print("No pid_water results found yet.")
        return

    print(
        f"{'Scenario':32s} | {'LB':>7s} | {'Comf%':>5s} {'Enrg%':>5s} {'Carb%':>5s} | "
        f"{'Occ%':>5s} {'Unoc%':>5s} | {'UnocEC%':>7s} | {'Ramp1h%':>7s} | {'Sprd(K)':>7s} | Top Comfort Hours"
    )
    print("-" * 130)
    for r in rows:
        hrs = ", ".join(f"{h:02d}h:{v:.1f}" for h, v in r["top3_comfort_hours"])
        print(
            f"{r['scenario']:32s} | {r['lb_score']:7.5f} | "
            f"{r['comfort_pct']:5.1f} {r['energy_pct']:5.1f} {r['carbon_pct']:5.1f} | "
            f"{r['occ_loss_pct']:5.1f} {r['unocc_loss_pct']:5.1f} | "
            f"{r['unocc_energy_carbon_pct_of_ec']:7.1f} | "
            f"{r['morning_ramp_1h_comfort_pct']:7.1f} | "
            f"{r['mean_occ_zone_spread_K']:7.2f} | {hrs}"
        )

    out_path = WORKSPACE_ROOT / "phase1" / "pid_water_error_analysis.json"
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved detailed analysis to {out_path}")


if __name__ == "__main__":
    main()

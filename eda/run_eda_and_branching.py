#!/usr/bin/env python3
"""Parallel Comprehensive EDA and Counterfactual Decision-Branching Analysis.

Produces:
  1. Structural EDA across all 6 buildings (zones, AHUs, materials, perimeter vs interior, ms/step).
  2. Weather EDA across all 6 weather stations (min/median/max, diurnal swing, AHU inert %, economizer %).
  3. Observation & Action Space Anatomy.
  4. Parallel Counterfactual Decision-Branching experiments: from IDENTICAL states at 5 critical
     operating regimes, branch into distinct control actions and track trajectories of
     comfort regret, energy cost, carbon emission, and zone temperatures.

Saves all quantitative results to `eda/eda_results.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
sys.path.insert(0, str(COMP_ROOT))


def _get_zone_temps_k(obs: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    norm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
    mean, std = norm["sample_mean"], norm["sample_std"]
    return np.array([obs[i] * std + mean for i in meta["zone_temp_indices"]], dtype=float)


def _get_oat_k(obs: np.ndarray, meta: dict[str, Any]) -> float:
    for i, n in enumerate(meta["observation_field_names"]):
        if "outside_air_temperature_sensor" in n:
            return float(obs[i])
    return float("nan")


def make_custom_action(
    meta: dict[str, Any],
    ahu_on: int,
    hwp_on: int,
    supply_temp_norm: float,
    static_pressure_norm: float,
    recirc_norm: float,
    water_temp_norm: float,
    water_dp_norm: float,
    damper_norm: float,
    reheat_norm: float,
) -> dict[str, np.ndarray]:
    cont = np.zeros(meta["n_continuous_action"], dtype=np.float32)
    disc = np.zeros(meta["n_discrete_action"], dtype=np.int32)
    num_ahus = len(meta["temp_indices"])
    for i in range(num_ahus):
        disc[i] = ahu_on
    disc[num_ahus] = hwp_on

    for idx in meta["temp_indices"]:
        cont[idx] = supply_temp_norm
    for idx in meta["recirculation_indices"]:
        cont[idx] = recirc_norm
    for idx in meta["water_indices"]:
        cont[idx] = water_temp_norm

    p_idx = meta["pressure_indices"]
    for idx in p_idx[:num_ahus]:
        cont[idx] = static_pressure_norm
    if len(p_idx) > num_ahus:
        cont[p_idx[-1]] = water_dp_norm

    for _vav, d in meta["zone_action_indices"].items():
        if "supply_air_damper_percentage_command" in d:
            cont[d["supply_air_damper_percentage_command"]] = damper_norm
        if "reheat_valve_percentage_command" in d:
            cont[d["reheat_valve_percentage_command"]] = reheat_norm

    return {"continuous_action": cont, "discrete_action": disc}


def _apply_named_branch(branch_id: str, meta: dict[str, Any], obs: np.ndarray, k: int, pol: Any) -> dict[str, np.ndarray]:
    if branch_id == "all_off":
        return make_custom_action(meta, 0, 0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
    if branch_id == "pid_water":
        return pol.get_action(obs)
    if branch_id == "pid_water_hwp_off":
        act = pol.get_action(obs)
        act["discrete_action"] = act["discrete_action"].copy()
        act["continuous_action"] = act["continuous_action"].copy()
        num_ahus = len(meta["temp_indices"])
        act["discrete_action"][num_ahus] = 0
        if len(meta["pressure_indices"]) > num_ahus:
            act["continuous_action"][meta["pressure_indices"][-1]] = -1.0
        for idx in meta["water_indices"]:
            act["continuous_action"][idx] = -1.0
        return act
    if branch_id == "minfan_widedamper_cold":
        return make_custom_action(meta, 1, 0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0)
    if branch_id == "maxfan_halfdamper_cold":
        return make_custom_action(meta, 1, 0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, -1.0)
    if branch_id == "bad_recirc0_hot_oa":
        return make_custom_action(meta, 1, 0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0)
    if branch_id == "warm_sat_295k_minfan":
        return make_custom_action(meta, 1, 0, 0.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0)
    if branch_id == "maxrecirc70_chiller":
        return make_custom_action(meta, 1, 0, -0.5, -1.0, 1.0, -1.0, -1.0, 0.6, -1.0)
    if branch_id == "full_oa0_freecool":
        return make_custom_action(meta, 1, 0, 0.5, -1.0, -1.0, -1.0, -1.0, 0.6, -1.0)
    if branch_id == "pid_lowsp_widedamper":
        act = pol.get_action(obs)
        act["continuous_action"] = act["continuous_action"].copy()
        num_ahus = len(meta["temp_indices"])
        for idx in meta["pressure_indices"][:num_ahus]:
            act["continuous_action"][idx] = -1.0
        for _vav, d in meta["zone_action_indices"].items():
            if "supply_air_damper_percentage_command" in d:
                act["continuous_action"][d["supply_air_damper_percentage_command"]] = 1.0
        return act
    if branch_id == "fbk_off_until_6am":
        if k < 18:
            return make_custom_action(meta, 0, 0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
        return pol.get_action(obs)
    if branch_id == "fbk_preheat_5am":
        if k < 6:
            return make_custom_action(meta, 0, 0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
        if k < 18:
            return make_custom_action(meta, 1, 1, 1.0, -0.4, 1.0, 1.0, 1.0, 1.0, 1.0)
        return pol.get_action(obs)
    if branch_id == "fbk_hotwater_lowfan":
        return make_custom_action(meta, 1, 1, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    if branch_id == "fbk_coolwater_highfan":
        return make_custom_action(meta, 1, 1, 1.0, 1.0, 1.0, -0.75, 1.0, 1.0, 1.0)
    if branch_id == "phx_night_freecool_2am_5am":
        if k < 72:
            return make_custom_action(meta, 0, 0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
        return make_custom_action(meta, 1, 0, -0.5, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0)
    raise ValueError(f"Unknown branch_id: {branch_id}")


def _run_one_branch_worker(job: tuple) -> dict[str, Any]:
    """Worker executing warmup + one counterfactual branch."""
    case_name, scenario_rel, warmup_steps, branch_steps, label, branch_id = job
    os.chdir(COMP_ROOT)
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

    sdir = COMP_ROOT / "smart_buildings" / "training_scenarios" / scenario_rel
    env = ev.load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    meta = ev.create_building_meta_data(env, sdir)
    spec = env.action_spec()

    tracker.reset()
    obs = tracker.last_obs
    warmup_pol = PIDWaterResetPolicy(meta, spec)
    for _ in range(warmup_steps):
        act = warmup_pol.get_action(obs)
        obs, _, term, trunc, _ = tracker.step(act)
        if term or trunc:
            break

    zt0 = _get_zone_temps_k(obs, meta)
    oat0 = _get_oat_k(obs, meta)
    ts0 = str(tracker.timestamps[-1]) if tracker.timestamps else ""
    start_state = {
        "timestamp": ts0,
        "oat_C": round(oat0 - 273.15, 2),
        "mean_zone_C": round(float(np.mean(zt0)) - 273.15, 2),
        "min_zone_C": round(float(np.min(zt0)) - 273.15, 2),
        "max_zone_C": round(float(np.max(zt0)) - 273.15, 2),
    }

    start_idx = len(tracker.rewards)
    worst_dev_k = []
    for k in range(branch_steps):
        act = _apply_named_branch(branch_id, meta, obs, k, warmup_pol)
        obs, _, term, trunc, _ = tracker.step(act)
        zt = _get_zone_temps_k(obs, meta)
        dev = np.maximum(0.0, np.maximum(294.0 - zt, zt - 297.0))
        worst_dev_k.append(float(np.max(dev)))
        if term or trunc:
            break

    b_rewards = np.array(tracker.rewards[start_idx:], dtype=float)
    b_rc = tracker.reward_components[start_idx:]
    b_occ = np.array(tracker.occupancy[start_idx:], dtype=float)
    w_p, w_e, w_c = float(tracker.productivity_weight), float(tracker.energy_weight), float(tracker.carbon_weight)
    ws = w_p + w_e + w_c

    c_losses = [-float(r.get("normalized_productivity_regret", 0.0)) * w_p / ws for r in b_rc]
    e_losses = [float(r.get("normalized_energy_cost", 0.0)) * w_e / ws for r in b_rc]
    cb_losses = [float(r.get("normalized_carbon_emission", 0.0)) * w_c / ws for r in b_rc]
    elec_usd = [float(r.get("electricity_energy_cost", 0.0)) for r in b_rc]
    gas_usd = [float(r.get("natural_gas_energy_cost", 0.0)) for r in b_rc]
    carbon_kg = [float(r.get("carbon_emitted", 0.0)) for r in b_rc]
    losses = -b_rewards
    zt_end = _get_zone_temps_k(obs, meta)

    return {
        "case": case_name,
        "scenario": scenario_rel,
        "label": label,
        "warmup_steps": warmup_steps,
        "branch_steps": branch_steps,
        "start_state": start_state,
        "metrics": {
            "mean_step_loss_LB": round(float(np.mean(losses)), 5),
            "total_loss": round(float(np.sum(losses)), 3),
            "comfort_loss": round(float(np.sum(c_losses)), 3),
            "energy_loss": round(float(np.sum(e_losses)), 3),
            "carbon_loss": round(float(np.sum(cb_losses)), 3),
            "elec_usd": round(float(np.sum(elec_usd)), 2),
            "gas_usd": round(float(np.sum(gas_usd)), 2),
            "carbon_kg": round(float(np.sum(carbon_kg)), 2),
            "end_mean_zone_C": round(float(np.mean(zt_end)) - 273.15, 2),
            "end_min_zone_C": round(float(np.min(zt_end)) - 273.15, 2),
            "end_max_zone_C": round(float(np.max(zt_end)) - 273.15, 2),
            "max_worst_dev_K": round(float(np.max(worst_dev_k)), 2),
            "mean_occ": round(float(np.mean(b_occ)), 1),
        },
    }


def _eda_one_building(yml_str: str) -> dict[str, Any]:
    os.chdir(COMP_ROOT)
    from scipy.ndimage import binary_dilation
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    with open(yml_str) as f:
        cfg = yaml.safe_load(f)
    bname = cfg["name"]
    sdir = sorted((COMP_ROOT / "smart_buildings" / "training_scenarios" / bname).iterdir())[0]
    fp = np.load(sdir / "floor_plan.npy")
    zm = np.load(sdir / "zone_map.npy")

    env = ev.load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, sdir)

    ext_mask = fp == 2
    if not ext_mask.any():
        ext_mask = fp == np.max(fp)
    near_ext = binary_dilation(ext_mask, iterations=2)
    unique_zm = sorted([int(x) for x in np.unique(zm) if x > 0])
    zone_areas_m2, perim_zones = [], 0
    for zid in unique_zm:
        zmask = zm == zid
        zone_areas_m2.append(float(zmask.sum()) * 0.04)
        if (zmask & near_ext).any():
            perim_zones += 1

    obs, _ = env.reset()
    pol = PIDWaterResetPolicy(meta, env.action_spec())
    # Warmup 2 steps for JIT/cache, then time 10 steps
    for _ in range(2):
        obs, _, _, _, _ = env.step(pol.get_action(obs))
    t0 = time.perf_counter()
    for _ in range(10):
        obs, _, _, _, _ = env.step(pol.get_action(obs))
    ms_per_step = (time.perf_counter() - t0) / 10.0 * 1000.0

    mat = cfg["materials"]
    ext_k = mat["exterior_cv_conductivity"]
    u_eff = 1.0 / (0.1 / ext_k + 0.299)
    cap_mj = mat["exterior_cv_density"] * mat["exterior_cv_heat_capacity"] / 1e6

    return {
        "building": bname,
        "floors": cfg["floor_plan"]["num_floors"],
        "shape": cfg["floor_plan"]["building_shape"],
        "num_ahus": len(meta["ahu_zone_assignments"]),
        "num_zones": len(meta["zone_temp_indices"]),
        "obs_dim": len(meta["observation_field_names"]),
        "n_discrete_action": meta["n_discrete_action"],
        "n_continuous_action": meta["n_continuous_action"],
        "occupants_per_zone": cfg["simulation"]["occupants_per_zone"],
        "total_max_occupants": cfg["simulation"]["occupants_per_zone"] * len(meta["zone_temp_indices"]),
        "ext_conductivity": round(ext_k, 4),
        "facade_U_W_m2K": round(u_eff, 3),
        "envelope_cap_MJ_m3K": round(cap_mj, 3),
        "floor_plan_shape": list(fp.shape),
        "mean_zone_area_m2": round(float(np.mean(zone_areas_m2)), 1),
        "min_zone_area_m2": round(float(np.min(zone_areas_m2)), 1),
        "max_zone_area_m2": round(float(np.max(zone_areas_m2)), 1),
        "perimeter_zones": perim_zones,
        "interior_zones": len(unique_zm) - perim_zones,
        "ms_per_step": round(ms_per_step, 1),
    }


def eda_weather() -> list[dict[str, Any]]:
    csv_dir = COMP_ROOT / "smart_buildings" / "weather" / "csv"
    rows = []
    for csv_path in sorted(csv_dir.glob("*.csv")):
        station = csv_path.stem
        df = pd.read_csv(csv_path)
        temp_col = next((c for c in df.columns if any(k in c.lower() for k in ("temp", "t_out", "air"))), df.columns[-1])
        vals = df[temp_col].dropna().to_numpy(dtype=float)
        vals_c = vals - 273.15 if np.median(vals) > 150.0 else vals
        diurnal = float("nan")
        try:
            dts = pd.to_datetime(df[df.columns[0]], errors="coerce")
            tmp = pd.DataFrame({"d": dts.dt.date, "t": vals_c}).dropna()
            daily = tmp.groupby("d")["t"].agg(["min", "max"])
            diurnal = float((daily["max"] - daily["min"]).mean())
        except Exception:
            pass
        rows.append({
            "station": station,
            "min_C": round(float(np.min(vals_c)), 1),
            "p10_C": round(float(np.percentile(vals_c, 10)), 1),
            "median_C": round(float(np.median(vals_c)), 1),
            "mean_C": round(float(np.mean(vals_c)), 1),
            "p90_C": round(float(np.percentile(vals_c, 90)), 1),
            "max_C": round(float(np.max(vals_c)), 1),
            "mean_diurnal_swing_C": round(diurnal, 1) if np.isfinite(diurnal) else None,
            "pct_ahu_inert_below_m6_8C": round(100.0 * float(np.mean(vals_c < -6.8)), 1),
            "pct_econ_band_m6_8_to_20_8C": round(100.0 * float(np.mean((vals_c >= -6.8) & (vals_c <= 20.85))), 1),
            "pct_hot_above_25C": round(100.0 * float(np.mean(vals_c > 25.0)), 1),
            "pct_extreme_above_35C": round(100.0 * float(np.mean(vals_c > 35.0)), 1),
        })
    return rows


def find_weekday_step(scenario_rel: str, target_hour: int, min_day: int = 1) -> int:
    os.chdir(COMP_ROOT)
    from smart_buildings import evaluate as ev

    sdir = COMP_ROOT / "smart_buildings" / "training_scenarios" / scenario_rel
    env = ev.load_hybrid_environment(sdir / "config.gin")
    ts = env.current_simulation_timestamp
    local_ts = ts.tz_convert("US/Pacific") if ts.tzinfo else ts
    for step in range(min_day * 288, (min_day + 7) * 288):
        t = local_ts + pd.Timedelta(minutes=5 * step)
        if t.weekday() < 5 and t.hour == target_hour and t.minute == 0:
            return step
    return min_day * 288


def main() -> None:
    t0 = time.perf_counter()
    os.chdir(COMP_ROOT)
    print("=== 1. Building Structural EDA (parallel across 6 buildings) ===", flush=True)
    ymls = [str(p) for p in sorted((COMP_ROOT / "smart_buildings" / "buildings").glob("*.yaml"))]
    with ProcessPoolExecutor(max_workers=6) as pool:
        buildings_eda = list(pool.map(_eda_one_building, ymls))
    for b in buildings_eda:
        print(
            f"  {b['building']:16s} | {b['floors']}F | {b['num_ahus']} AHU | {b['num_zones']:2d} zones "
            f"(perim={b['perimeter_zones']:2d}, int={b['interior_zones']:2d}) | obs={b['obs_dim']:3d} | "
            f"act=({b['n_discrete_action']}d,{b['n_continuous_action']:3d}c) | U={b['facade_U_W_m2K']:.2f} | "
            f"{b['ms_per_step']:5.1f} ms/step",
            flush=True,
        )

    print("\n=== 2. Weather EDA ===", flush=True)
    weather_eda = eda_weather()
    for s in weather_eda:
        print(
            f"  {s['station']:12s} | [{s['min_C']:5.1f}, {s['max_C']:4.1f}]C (med={s['median_C']:4.1f}C, "
            f"swing={s['mean_diurnal_swing_C']}C) | AHU_inert={s['pct_ahu_inert_below_m6_8C']:4.1f}% | "
            f"Econ={s['pct_econ_band_m6_8_to_20_8C']:4.1f}% | Hot>25={s['pct_hot_above_25C']:4.1f}%",
            flush=True,
        )

    print("\n=== 3. Counterfactual Decision-Branching (parallel across 10 workers) ===", flush=True)
    w_phx_peak = find_weekday_step("building_train_8/phoenix_4", 14, min_day=1)
    w_atl = find_weekday_step("building_train_8/atlanta_1", 13, min_day=1)
    w_fbk_ramp = find_weekday_step("building_train_8/fairbanks_8", 4, min_day=1) + 6  # 04:30
    w_fbk_night = find_weekday_step("building_train_8/fairbanks_8", 20, min_day=1)
    w_phx_night = find_weekday_step("building_train_8/phoenix_4", 20, min_day=1)

    jobs = [
        # Case 1: Hot Peak Phoenix 14:00->17:00
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "A_All_Off_Coast", "all_off"),
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "B_PID_Water_Baseline", "pid_water"),
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "C_PID_Water_HWP_OFF", "pid_water_hwp_off"),
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "D_MinFan200Pa_WideDamper_ColdSAT", "minfan_widedamper_cold"),
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "E_MaxFan2000Pa_HalfDamper_ColdSAT", "maxfan_halfdamper_cold"),
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "F_BadRecirc0_HotOutsideAir", "bad_recirc0_hot_oa"),
        ("1_Hot_Peak_Phoenix_14h_17h", "building_train_8/phoenix_4", w_phx_peak, 36, "G_WarmSAT295K_MinFan", "warm_sat_295k_minfan"),
        # Case 2: Mild Cooling Economizer Atlanta 13:00->16:00
        ("2_Mild_Economizer_Atlanta_13h_16h", "building_train_8/atlanta_1", w_atl, 36, "A_All_Off_Coast", "all_off"),
        ("2_Mild_Economizer_Atlanta_13h_16h", "building_train_8/atlanta_1", w_atl, 36, "B_PID_Water_Baseline", "pid_water"),
        ("2_Mild_Economizer_Atlanta_13h_16h", "building_train_8/atlanta_1", w_atl, 36, "C_PID_Water_HWP_OFF", "pid_water_hwp_off"),
        ("2_Mild_Economizer_Atlanta_13h_16h", "building_train_8/atlanta_1", w_atl, 36, "D_MaxRecirc70_ChillerCool", "maxrecirc70_chiller"),
        ("2_Mild_Economizer_Atlanta_13h_16h", "building_train_8/atlanta_1", w_atl, 36, "E_FullOA0_FreeCool", "full_oa0_freecool"),
        ("2_Mild_Economizer_Atlanta_13h_16h", "building_train_8/atlanta_1", w_atl, 36, "F_PID_LowSP_WideDamper", "pid_lowsp_widedamper"),
        # Case 3: Deep Winter Morning Ramp Fairbanks 04:30->09:30
        ("3_Winter_MorningRamp_Fairbanks_0430_0930", "building_train_8/fairbanks_8", w_fbk_ramp, 60, "A_All_Off_Full5h", "all_off"),
        ("3_Winter_MorningRamp_Fairbanks_0430_0930", "building_train_8/fairbanks_8", w_fbk_ramp, 60, "B_PID_Water_Baseline", "pid_water"),
        ("3_Winter_MorningRamp_Fairbanks_0430_0930", "building_train_8/fairbanks_8", w_fbk_ramp, 60, "C_Shutoff_Until_0600_Then_PID", "fbk_off_until_6am"),
        ("3_Winter_MorningRamp_Fairbanks_0430_0930", "building_train_8/fairbanks_8", w_fbk_ramp, 60, "D_Preheat_0500_Then_PID", "fbk_preheat_5am"),
        ("3_Winter_MorningRamp_Fairbanks_0430_0930", "building_train_8/fairbanks_8", w_fbk_ramp, 60, "E_MaxWater350K_MinFan200Pa", "fbk_hotwater_lowfan"),
        ("3_Winter_MorningRamp_Fairbanks_0430_0930", "building_train_8/fairbanks_8", w_fbk_ramp, 60, "F_CoolWater315K_MaxFan2000Pa", "fbk_coolwater_highfan"),
        # Case 4: Unoccupied Winter Night Fairbanks 20:00->05:00
        ("4_Unocc_WinterNight_Fairbanks_20h_05h", "building_train_8/fairbanks_8", w_fbk_night, 108, "A_Full_Shutoff_ZeroCost", "all_off"),
        ("4_Unocc_WinterNight_Fairbanks_20h_05h", "building_train_8/fairbanks_8", w_fbk_night, 108, "B_PID_Water_Maintain_EcoBand", "pid_water"),
        # Case 5: Unoccupied Hot Night Phoenix 20:00->05:00
        ("5_Unocc_HotNight_Phoenix_20h_05h", "building_train_8/phoenix_4", w_phx_night, 108, "A_Full_Shutoff_ZeroCost", "all_off"),
        ("5_Unocc_HotNight_Phoenix_20h_05h", "building_train_8/phoenix_4", w_phx_night, 108, "B_PID_Water_Maintain_EcoBand", "pid_water"),
        ("5_Unocc_HotNight_Phoenix_20h_05h", "building_train_8/phoenix_4", w_phx_night, 108, "C_Night_FreeCool_02h_05h", "phx_night_freecool_2am_5am"),
    ]

    with ProcessPoolExecutor(max_workers=10) as pool:
        raw_results = list(pool.map(_run_one_branch_worker, jobs))

    grouped: dict[str, dict[str, Any]] = {}
    for item in raw_results:
        cname = item["case"]
        if cname not in grouped:
            grouped[cname] = {
                "case": cname,
                "scenario": item["scenario"],
                "warmup_steps": item["warmup_steps"],
                "branch_steps": item["branch_steps"],
                "branch_start_state": item["start_state"],
                "branches": {},
            }
        grouped[cname]["branches"][item["label"]] = item["metrics"]

    for cname, cdata in grouped.items():
        st = cdata["branch_start_state"]
        print(f"\n--- {cname} | Start: {st['timestamp']} | OAT={st['oat_C']}C | MeanT={st['mean_zone_C']}C [{st['min_zone_C']},{st['max_zone_C']}] ---", flush=True)
        for lbl, m in cdata["branches"].items():
            print(
                f"  {lbl:34s} | LB={m['mean_step_loss_LB']:.5f} | Tot={m['total_loss']:6.2f} "
                f"(C={m['comfort_loss']:5.2f}, E={m['energy_loss']:5.2f}, Cb={m['carbon_loss']:5.2f}) | "
                f"El=${m['elec_usd']:5.1f} Gas=${m['gas_usd']:4.1f} | "
                f"EndT={m['end_mean_zone_C']:5.2f}C [{m['end_min_zone_C']:5.1f},{m['end_max_zone_C']:5.1f}]",
                flush=True,
            )

    out_path = WORKSPACE_ROOT / "eda" / "eda_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.perf_counter() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(
            {
                "buildings": buildings_eda,
                "weather": weather_eda,
                "branching_experiments": list(grouped.values()),
                "elapsed_sec": elapsed,
            },
            f,
            indent=2,
        )
    print(f"\nDone! Saved EDA & branching results to {out_path} in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()

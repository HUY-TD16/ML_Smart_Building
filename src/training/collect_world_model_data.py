#!/usr/bin/env python3
"""Generate synthetic buildings/scenarios and collect mixed trajectories for Stage 4 World Model.

Uses `run_floor_generator` & `scenario_generator` to create diverse unseen buildings
outside `starter_kit/smart_buildings/` (in `data/`), then collects mixed trajectories
(70% `v7_online_sysid` + 30% controlled exploration) with strict Leave-Buildings-Out splits.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.training.collect_world_model_data
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"
for p in (str(REPO_ROOT), str(STARTER_KIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smart_buildings import evaluate as sb_eval  # noqa: E402
from smart_buildings.run_floor_generator import build_config  # noqa: E402
from smart_buildings.smart_control.utils.config_generator import BUILDING_SHAPES  # noqa: E402
from smart_buildings.smart_control.utils.materials import draw_materials  # noqa: E402
from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    generate_scenario_from_config,
    load_scenario_from_parts,
)
from src.features.online_sysid import COIL_WATER_TO_AIR_RATIO, VAV_MAX_DISCHARGE_K  # noqa: E402
from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA  # noqa: E402
from src.policies.v7_online_sysid import V7OnlineSysIDPolicy  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
SYNTH_BUILDINGS_DIR = DATA_DIR / "synthetic_buildings"
SYNTH_SCENARIOS_DIR = DATA_DIR / "synthetic_scenarios"
WEATHER_DIR = STARTER_KIT_DIR / "smart_buildings" / "weather"
TRAIN_SCENARIOS_DIR = STARTER_KIT_DIR / "smart_buildings" / "training_scenarios"


def generate_synthetic_scenarios(
    n_buildings: int = 10,
    start_seed: int = 500,
    weathers: tuple[str, ...] = ("fairbanks_1", "phoenix_5", "singapore_8", "atlanta_2", "denver_7", "minneapolis_1"),
) -> list[tuple[str, str, Path]]:
    """Generate `n_buildings` synthetic buildings and pair each with 2 climates."""
    SYNTH_BUILDINGS_DIR.mkdir(parents=True, exist_ok=True)
    SYNTH_SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    materials_batch = draw_materials(random.Random(start_seed), n_buildings)
    scenarios: list[tuple[str, str, Path]] = []

    seed = start_seed
    idx = 0
    while idx < n_buildings:
        name = f"synth_bldg_{seed}"
        shape = BUILDING_SHAPES[idx % len(BUILDING_SHAPES)]
        b_yaml = SYNTH_BUILDINGS_DIR / f"{name}.yaml"
        if not b_yaml.exists():
            cfg = build_config(seed=seed, name=name, building_shape=shape, materials=materials_batch[idx])
            with open(b_yaml, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

        # Pair each synthetic building with 2 contrasting climates
        w_pair = [weathers[(idx * 2) % len(weathers)], weathers[(idx * 2 + 1) % len(weathers)]]
        valid = True
        bldg_scens: list[tuple[str, str, Path]] = []
        for w_name in w_pair:
            scen_dir = SYNTH_SCENARIOS_DIR / name / w_name
            if not (scen_dir / "config.gin").exists():
                w_yaml = WEATHER_DIR / f"{w_name}.yaml"
                old_cwd = os.getcwd()
                try:
                    os.chdir(STARTER_KIT_DIR)
                    sc_cfg = load_scenario_from_parts(
                        b_yaml.as_posix(),
                        w_yaml.as_posix(),
                        output_base_dir=SYNTH_SCENARIOS_DIR.as_posix(),
                    )
                    generate_scenario_from_config(sc_cfg)
                    gin_path = scen_dir / "config.gin"
                    if gin_path.exists():
                        gin_path.write_text(
                            gin_path.read_text(encoding="utf-8").replace("\\", "/"),
                            encoding="utf-8",
                        )
                except ValueError as exc:
                    print(f"  [Skip seed {seed}] {exc}")
                    valid = False
                    break
                finally:
                    os.chdir(old_cwd)
            bldg_scens.append((name, w_name, scen_dir))

        if valid:
            scenarios.extend(bldg_scens)
            idx += 1
        else:
            b_yaml.unlink(missing_ok=True)
        seed += 1

    return scenarios


def _extract_zone_features(
    temps_k: np.ndarray,
    oat_k: float,
    sa_k: float,
    d_temps_prev: np.ndarray,
    ema_4h_k: np.ndarray,
    theta: np.ndarray,
    fr: np.ndarray,
    reh: np.ndarray,
    phi_1: np.ndarray,
    running: bool,
    comfort_now: bool,
    hour: float,
) -> np.ndarray:
    """Build building-invariant `(n_zones, 16)` feature matrix for one AHU."""
    n_z = temps_k.shape[0]
    t_ahu_mean = float(np.mean(temps_k))
    run_f = 1.0 if running else 0.0
    c_f = 1.0 if comfort_now else 0.0
    ang = 2.0 * np.pi * (hour / 24.0)
    sin_h, cos_h = float(np.sin(ang)), float(np.cos(ang))

    feats = np.empty((n_z, 16), dtype=np.float32)
    feats[:, 0] = temps_k - 295.0
    feats[:, 1] = temps_k - oat_k
    feats[:, 2] = (temps_k - sa_k) * run_f
    feats[:, 3] = temps_k - t_ahu_mean
    feats[:, 4] = np.clip(d_temps_prev, -3.0, 3.0)
    feats[:, 5] = ema_4h_k - temps_k
    feats[:, 6] = np.log(np.clip(theta[:, 0], 0.05, 10.0))
    feats[:, 7] = np.log(np.clip(theta[:, 1], 0.05, 10.0))
    feats[:, 8] = np.log(np.clip(theta[:, 2], 1e-4, 0.2))
    feats[:, 9] = theta[:, 3]
    feats[:, 10] = theta[:, 4]
    feats[:, 11] = fr * run_f
    feats[:, 12] = reh * run_f
    feats[:, 13] = phi_1 * run_f
    feats[:, 14] = run_f
    feats[:, 15] = c_f
    # Note: sin_h / cos_h can be added if needed, keeping compact 16-dim physics features
    _ = sin_h, cos_h
    return feats


def _collect_one_scenario(args: tuple[str, str, str, int, int, float]) -> dict[str, Any]:
    """Roll out one scenario and return zone + power transition arrays."""
    b_name, w_name, scen_dir_str, steps, seed, explore_prob = args
    rng = np.random.default_rng(seed)
    scen_dir = Path(scen_dir_str).resolve()

    os.chdir(STARTER_KIT_DIR)
    env = sb_eval.load_hybrid_environment(scen_dir / "config.gin")
    meta = sb_eval.create_building_meta_data(env, scen_dir)
    act_spec = env.action_spec()

    policy = V7OnlineSysIDPolicy(meta, act_spec)
    policy.reset()
    obs_raw, _ = env.reset()
    obs = np.asarray(obs_raw, dtype=np.float32)

    n_ahus = len(policy.ahu_controllers)
    ema_4h: dict[int, np.ndarray] = {}
    prev_temps: dict[int, np.ndarray] = {}
    d_temps_prev: dict[int, np.ndarray] = {}

    zone_X_list: list[np.ndarray] = []
    zone_y_res_list: list[np.ndarray] = []
    zone_y_true_list: list[np.ndarray] = []
    power_X_list: list[np.ndarray] = []
    power_y_list: list[np.ndarray] = []

    ou_noise = np.zeros(meta["n_continuous_action"], dtype=np.float32)

    for step_idx in range(steps):
        action = policy.get_action(obs)
        disc = np.asarray(action["discrete_action"], dtype=np.int32).copy()
        cont = np.asarray(action["continuous_action"], dtype=np.float32).copy()

        # Controlled exploration (30% of steps get OU/discrete perturbations)
        if rng.random() < explore_prob:
            ou_noise = 0.7 * ou_noise + 0.35 * rng.normal(0.0, 1.0, size=cont.shape).astype(np.float32)
            cont = np.clip(cont + ou_noise, -1.0, 1.0)
            if rng.random() < 0.15:
                k_flip = int(rng.integers(0, n_ahus))
                disc[k_flip] = 1 - disc[k_flip]

        # Snapshot pre-step states per AHU
        oat_k = policy._read_oat_kelvin(obs, policy.ahu_controllers[0])
        oat_val = float(oat_k) if (oat_k is not None and np.isfinite(oat_k)) else 293.15
        water_k = policy._read_water_temp_kelvin(obs)
        comfort_now = float(obs[policy.comfort_now_idx]) > 0.5 if policy.comfort_now_idx is not None else False
        hour = float(policy._current_hour(obs))

        pre_ahu: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, bool]] = []
        total_fr = 0.0
        fan_p1 = 0.0
        fan_p3 = 0.0
        cool_load = 0.0
        cool_load_oat = 0.0
        reh_load = 0.0
        n_run_ahu = 0
        total_zones = 0
        all_temps_sum = 0.0

        for i, ctrl in enumerate(policy.ahu_controllers):
            z_temps = policy._denorm_zone_temps(obs, ctrl["zone_temp_idxs"])
            n_z = z_temps.size
            if i not in ema_4h:
                ema_4h[i] = z_temps.copy()
                prev_temps[i] = z_temps.copy()
                d_temps_prev[i] = np.zeros(n_z, dtype=np.float64)
            else:
                ema_4h[i] = (47.0 / 48.0) * ema_4h[i] + (1.0 / 48.0) * z_temps
                d_temps_prev[i] = z_temps - prev_temps[i]
                prev_temps[i] = z_temps.copy()

            run_i = bool(disc[ctrl["run_discrete_idx"]] > 0)
            damp = np.array([
                0.5 * (float(cont[idx]) + 1.0) if idx is not None else 0.1
                for idx in ctrl["damper_act_idxs"]
            ], dtype=np.float64)
            reh = np.array([
                0.5 * (float(cont[idx]) + 1.0) if idx is not None else 0.0
                for idx in ctrl["reheat_act_idxs"]
            ], dtype=np.float64)
            scales = policy._vav_flow_scales(obs, i, n_z)
            p_idx = ctrl["pressure_idx"]
            pa = max(MIN_RUNNING_STATIC_PA, 0.5 * (float(cont[p_idx]) + 1.0) * policy.static_pa_max) if (run_i and p_idx is not None) else 0.0
            sa_sp = policy.sa_temp_min_k + 0.5 * (float(cont[ctrl["temp_idx"]]) + 1.0) * (policy.sa_temp_max_k - policy.sa_temp_min_k)
            rec_idx = ctrl["recirc_idx"]
            recirc_cmd = 0.5 * (float(cont[rec_idx]) + 1.0) if rec_idx is not None else 0.70
            recirc_act = min(float(policy._ahu_extra[i]["max_recirc_est"]), recirc_cmd)

            pa_denom = max(policy.static_pa_max, 500.0)
            sqrt_p = float(np.sqrt(max(pa, MIN_RUNNING_STATIC_PA) / pa_denom)) if run_i else 0.0
            fr = np.clip(damp, 0.10, 1.0) * scales * sqrt_p if run_i else np.zeros(n_z, dtype=np.float64)
            t_ret = float(np.mean(z_temps))
            t_mix = recirc_act * t_ret + (1.0 - recirc_act) * oat_val
            sa_k = min(t_mix, sa_sp) if run_i else t_ret

            raw_reh = COIL_WATER_TO_AIR_RATIO * np.clip(reh, 0.0, 1.0) * max(0.0, water_k - sa_k)
            cap_reh = fr * max(0.0, VAV_MAX_DISCHARGE_K - sa_k)
            phi_1 = np.minimum(raw_reh, cap_reh) if run_i else np.zeros(n_z, dtype=np.float64)

            pre_ahu.append((z_temps, fr, reh, phi_1, sa_k, pa, recirc_act, run_i))

            total_zones += n_z
            all_temps_sum += float(np.sum(z_temps))
            if run_i:
                n_run_ahu += 1
                sum_fr = float(np.sum(fr))
                total_fr += sum_fr
                p_norm = pa / 1000.0
                fan_p1 += sum_fr * p_norm
                fan_p3 += sum_fr * (p_norm ** 1.5)
                c_ld = sum_fr * max(0.0, t_mix - sa_k)
                cool_load += c_ld
                cool_load_oat += c_ld * max(0.0, oat_val - 285.0) / 10.0
                reh_load += float(np.sum(phi_1))

        pump_run = 1.0 if (0 <= policy.water_discrete_idx < policy.n_discrete and disc[policy.water_discrete_idx] > 0) else 0.0
        water_sp = 310.0 + 0.5 * (float(cont[policy.water_temp_idx]) + 1.0) * 40.0 if policy.water_temp_idx is not None else water_k

        # Step simulator
        next_obs_raw, *_ = env.step({"discrete_action": disc, "continuous_action": cont})
        next_obs = np.asarray(next_obs_raw, dtype=np.float32)

        ri = env.get_reward_info()
        elec_w = float(env.reward_function._sum_electricity_energy_rate(ri))
        gas_w = float(env.reward_function._sum_natural_gas_energy_rate(ri))

        # Skip first 6 warmup steps for cleaner SysID targets, keep rest
        if step_idx >= 6:
            for i, ctrl in enumerate(policy.ahu_controllers):
                z_temps, fr, reh, phi_1, sa_k, pa, recirc_act, run_i = pre_ahu[i]
                next_z = policy._denorm_zone_temps(next_obs, ctrl["zone_temp_idxs"])
                true_dz = next_z - z_temps
                theta = policy.sysid_models[i].theta

                # Physics prediction from EKF
                phi_2 = oat_val - z_temps
                c_flag = 1.0 if comfort_now else 0.0
                if run_i:
                    imp_denom = 1.0 + theta[:, 0] * fr
                    pred_dz = (
                        theta[:, 0] * fr * (sa_k - z_temps)
                        + theta[:, 1] * phi_1
                        + theta[:, 2] * phi_2
                        + theta[:, 3] * (1.0 - c_flag)
                        + theta[:, 4] * c_flag
                    ) / imp_denom
                else:
                    pred_dz = theta[:, 2] * phi_2 + theta[:, 3] * (1.0 - c_flag) + theta[:, 4] * c_flag

                res_dz = true_dz - pred_dz
                if np.all(np.isfinite(res_dz)) and np.all(np.abs(true_dz) < 8.0):
                    z_feat = _extract_zone_features(
                        z_temps, oat_val, sa_k, d_temps_prev[i], ema_4h[i],
                        theta, fr, reh, phi_1, run_i, comfort_now, hour,
                    )
                    zone_X_list.append(z_feat)
                    zone_y_res_list.append(res_dz.astype(np.float32))
                    zone_y_true_list.append(true_dz.astype(np.float32))

            p_feat = np.array([
                total_fr,
                fan_p1,
                fan_p3,
                cool_load,
                cool_load_oat,
                reh_load,
                pump_run * max(0.0, water_sp - 295.0) / 50.0,
                float(n_run_ahu),
                float(total_zones),
                pump_run,
                (oat_val - 273.15) / 20.0,
                (all_temps_sum / max(1, total_zones) - 295.0),
            ], dtype=np.float32)
            power_X_list.append(p_feat)
            power_y_list.append(np.array([elec_w, gas_w], dtype=np.float32))
        obs = next_obs

    return {
        "building": b_name,
        "weather": w_name,
        "zone_X": np.concatenate(zone_X_list, axis=0),
        "zone_y_res": np.concatenate(zone_y_res_list, axis=0),
        "zone_y_true": np.concatenate(zone_y_true_list, axis=0),
        "power_X": np.stack(power_X_list, axis=0),
        "power_y": np.stack(power_y_list, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Stage 4 World Model training dataset.")
    parser.add_argument("--n-synth", type=int, default=8, help="Number of synthetic buildings to generate.")
    parser.add_argument("--steps", type=int, default=576, help="Steps per scenario (576 = 2 days).")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--out", type=str, default=str(DATA_DIR / "world_model_dataset.npz"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[DataGen] Generating {args.n_synth} synthetic buildings...")
    synth_scens = generate_synthetic_scenarios(n_buildings=args.n_synth)

    # Include real training buildings 1..4 (hold out building_train_5 & 6 + last 2 synth buildings!)
    real_scens: list[tuple[str, str, Path]] = []
    for b_idx in (1, 2, 3, 4):
        b_dir = TRAIN_SCENARIOS_DIR / f"building_train_{b_idx}"
        if b_dir.exists():
            for w_dir in sorted(b_dir.iterdir())[:2]:
                if (w_dir / "config.gin").exists():
                    real_scens.append((f"building_train_{b_idx}", w_dir.name, w_dir))

    all_scens = synth_scens + real_scens
    print(f"[DataGen] Collecting {len(all_scens)} scenarios x {args.steps} steps using {args.jobs} workers...")

    tasks = [
        (b, w, str(p), args.steps, 42 + idx, 0.30)
        for idx, (b, w, p) in enumerate(all_scens)
    ]

    results: list[dict[str, Any]] = []
    if args.jobs <= 1:
        for t in tasks:
            res = _collect_one_scenario(t)
            results.append(res)
            print(
                f"  done {res['building']}/{res['weather']}: "
                f"zone_samples={res['zone_X'].shape[0]}, power_samples={res['power_X'].shape[0]}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(_collect_one_scenario, t): t for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                print(
                    f"  done {res['building']}/{res['weather']}: "
                    f"zone_samples={res['zone_X'].shape[0]}, power_samples={res['power_X'].shape[0]}",
                    flush=True,
                )

    # Concatenate with building_id labels for Leave-Buildings-Out CV
    bldgs = np.concatenate([np.full(r["zone_X"].shape[0], r["building"]) for r in results])
    p_bldgs = np.concatenate([np.full(r["power_X"].shape[0], r["building"]) for r in results])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        zone_X=np.concatenate([r["zone_X"] for r in results], axis=0),
        zone_y_res=np.concatenate([r["zone_y_res"] for r in results], axis=0),
        zone_y_true=np.concatenate([r["zone_y_true"] for r in results], axis=0),
        zone_buildings=bldgs,
        power_X=np.concatenate([r["power_X"] for r in results], axis=0),
        power_y=np.concatenate([r["power_y"] for r in results], axis=0),
        power_buildings=p_bldgs,
    )
    dt = time.perf_counter() - t0
    print(f"[DataGen] Saved dataset to {out_path} in {dt:.1f}s")


if __name__ == "__main__":
    main()

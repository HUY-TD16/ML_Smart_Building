#!/usr/bin/env python3
"""Train Hybrid Grey-Box + Neural Residual Graph Thermal World Model.

Evaluates strictly on Leave-Buildings-Out splits AND tests 1-hour (12-step) open-loop
rollout error on completely unseen buildings (`building_train_5`, `building_train_6`).

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.training.train_world_model
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"
for p in (str(REPO_ROOT), str(STARTER_KIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smart_buildings import evaluate as sb_eval  # noqa: E402
from src.features.online_sysid import COIL_WATER_TO_AIR_RATIO, VAV_MAX_DISCHARGE_K  # noqa: E402
from src.models.world_model import GraphThermalWorldModel  # noqa: E402
from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA  # noqa: E402
from src.policies.v7_online_sysid import V7OnlineSysIDPolicy  # noqa: E402

DATA_DIR = REPO_ROOT / "data"


def evaluate_unseen_1h_rollout(
    wm: GraphThermalWorldModel,
    building_name: str = "building_train_5",
    weather_name: str = "phoenix_4",
    steps: int = 288,
) -> tuple[float, float, float]:
    """Run 1-hour (12-step) open-loop rollout accuracy check on an unseen building."""
    scen_dir = STARTER_KIT_DIR / "smart_buildings" / "training_scenarios" / building_name / weather_name
    if not (scen_dir / "config.gin").exists():
        return float("nan"), float("nan"), float("nan")

    old_cwd = os.getcwd()
    try:
        os.chdir(STARTER_KIT_DIR)
        env = sb_eval.load_hybrid_environment(scen_dir / "config.gin")
        meta = sb_eval.create_building_meta_data(env, scen_dir)
        act_spec = env.action_spec()
        policy = V7OnlineSysIDPolicy(meta, act_spec)
        policy.reset()
        obs_raw, _ = env.reset()
        obs = np.asarray(obs_raw, dtype=np.float32)

        # Record true trajectory first
        traj: list[dict] = []
        for _ in range(steps):
            act = policy.get_action(obs)
            disc = np.asarray(act["discrete_action"], dtype=np.int32)
            cont = np.asarray(act["continuous_action"], dtype=np.float32)
            oat_k = policy._read_oat_kelvin(obs, policy.ahu_controllers[0])
            oat_val = float(oat_k) if (oat_k is not None and np.isfinite(oat_k)) else 293.15
            water_k = policy._read_water_temp_kelvin(obs)
            c_now = float(obs[policy.comfort_now_idx]) > 0.5 if policy.comfort_now_idx is not None else False

            step_ahus = []
            tot_fr = fan_p1 = fan_p3 = c_ld = c_ld_oat = r_ld = 0.0
            n_run = tot_z = 0
            all_t_sum = 0.0
            for i, ctrl in enumerate(policy.ahu_controllers):
                zt = policy._denorm_zone_temps(obs, ctrl["zone_temp_idxs"])
                nz = zt.size
                run_i = bool(disc[ctrl["run_discrete_idx"]] > 0)
                damp = np.array([0.5 * (float(cont[idx]) + 1.0) if idx is not None else 0.1 for idx in ctrl["damper_act_idxs"]])
                reh = np.array([0.5 * (float(cont[idx]) + 1.0) if idx is not None else 0.0 for idx in ctrl["reheat_act_idxs"]])
                scales = policy._vav_flow_scales(obs, i, nz)
                p_idx = ctrl["pressure_idx"]
                pa = max(MIN_RUNNING_STATIC_PA, 0.5 * (float(cont[p_idx]) + 1.0) * policy.static_pa_max) if (run_i and p_idx is not None) else 0.0
                sa_sp = policy.sa_temp_min_k + 0.5 * (float(cont[ctrl["temp_idx"]]) + 1.0) * (policy.sa_temp_max_k - policy.sa_temp_min_k)
                rec_idx = ctrl["recirc_idx"]
                rec_cmd = 0.5 * (float(cont[rec_idx]) + 1.0) if rec_idx is not None else 0.70
                rec_act = min(float(policy._ahu_extra[i]["max_recirc_est"]), rec_cmd)
                pa_denom = max(policy.static_pa_max, 500.0)
                sqrt_p = float(np.sqrt(max(pa, MIN_RUNNING_STATIC_PA) / pa_denom)) if run_i else 0.0
                fr = np.clip(damp, 0.10, 1.0) * scales * sqrt_p if run_i else np.zeros(nz)
                t_ret = float(np.mean(zt))
                t_mix = rec_act * t_ret + (1.0 - rec_act) * oat_val
                sa_k = min(t_mix, sa_sp) if run_i else t_ret
                raw_reh = COIL_WATER_TO_AIR_RATIO * np.clip(reh, 0.0, 1.0) * max(0.0, water_k - sa_k)
                cap_reh = fr * max(0.0, VAV_MAX_DISCHARGE_K - sa_k)
                phi_1 = np.minimum(raw_reh, cap_reh) if run_i else np.zeros(nz)
                step_ahus.append((zt, fr, reh, sa_k, run_i, policy.sysid_models[i].theta.copy()))
                tot_z += nz
                all_t_sum += float(np.sum(zt))
                if run_i:
                    n_run += 1
                    sfr = float(np.sum(fr))
                    tot_fr += sfr
                    pn = pa / 1000.0
                    fan_p1 += sfr * pn
                    fan_p3 += sfr * (pn ** 1.5)
                    cl = sfr * max(0.0, t_mix - sa_k)
                    c_ld += cl
                    c_ld_oat += cl * max(0.0, oat_val - 285.0) / 10.0
                    r_ld += float(np.sum(phi_1))
            p_run = 1.0 if (0 <= policy.water_discrete_idx < policy.n_discrete and disc[policy.water_discrete_idx] > 0) else 0.0
            w_sp = 310.0 + 0.5 * (float(cont[policy.water_temp_idx]) + 1.0) * 40.0 if policy.water_temp_idx is not None else water_k

            next_obs_raw, *_ = env.step({"discrete_action": disc, "continuous_action": cont})
            obs = np.asarray(next_obs_raw, dtype=np.float32)
            ri = env.get_reward_info()
            elec_w = float(env.reward_function._sum_electricity_energy_rate(ri))
            gas_w = float(env.reward_function._sum_natural_gas_energy_rate(ri))
            p_feat = np.array([tot_fr, fan_p1, fan_p3, c_ld, c_ld_oat, r_ld,
                               p_run * max(0.0, w_sp - 295.0) / 50.0, float(n_run), float(tot_z),
                               p_run, (oat_val - 273.15) / 20.0, (all_t_sum / max(1, tot_z) - 295.0)], dtype=np.float64)
            traj.append({"ahus": step_ahus, "oat": oat_val, "water": water_k, "c_now": c_now, "p_feat": p_feat, "elec": elec_w, "gas": gas_w})
    finally:
        os.chdir(old_cwd)

    # Evaluate 12-step (1-hour) rollout after warmup (t >= 36)
    rollout_errs: list[float] = []
    for t0 in range(36, len(traj) - 13, 6):
        for i in range(len(traj[t0]["ahus"])):
            zt = traj[t0]["ahus"][i][0][None, :].copy()
            d_prev = (traj[t0]["ahus"][i][0] - traj[t0 - 1]["ahus"][i][0])[None, :].copy()
            ema = zt.copy()
            th = traj[t0]["ahus"][i][5]
            for h in range(12):
                _, fr, reh, sa_k, run_i, _ = traj[t0 + h]["ahus"][i]
                next_zt = wm.predict_zone_step_batch(
                    zt,
                    np.array([[traj[t0 + h]["oat"]]]),
                    np.array([[sa_k]]),
                    d_prev,
                    ema,
                    th,
                    fr[None, :],
                    reh[None, :],
                    np.array([[traj[t0 + h]["water"]]]),
                    np.array([[1.0 if run_i else 0.0]]),
                    np.array([[1.0 if traj[t0 + h]["c_now"] else 0.0]]),
                )
                d_prev = next_zt - zt
                ema = (47.0 / 48.0) * ema + (1.0 / 48.0) * next_zt
                zt = next_zt
            true_t12 = traj[t0 + 12]["ahus"][i][0]
            rollout_errs.append(float(np.mean(np.abs(zt[0] - true_t12))))

    p_feats = np.stack([x["p_feat"] for x in traj[36:]], axis=0)
    pred_e, pred_g = wm.predict_power_batch(p_feats)
    true_e = np.array([x["elec"] for x in traj[36:]])
    true_g = np.array([x["gas"] for x in traj[36:]])
    e_err = float(np.mean(np.abs(pred_e - true_e)) / max(1.0, np.mean(true_e)))
    g_err = float(np.mean(np.abs(pred_g - true_g)) / max(1.0, np.mean(true_g))) if np.mean(true_g) > 100.0 else 0.0
    return float(np.mean(rollout_errs)), e_err, g_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 4 Graph Thermal World Model.")
    parser.add_argument("--data", type=str, default=str(DATA_DIR / "world_model_dataset.npz"))
    parser.add_argument("--out", type=str, default=str(DATA_DIR / "world_model_weights.npz"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = np.load(args.data, allow_pickle=False)
    z_X = ds["zone_X"].astype(np.float64)
    z_y_res = ds["zone_y_res"].astype(np.float64)
    z_b = ds["zone_buildings"]
    p_X = ds["power_X"].astype(np.float64)
    p_y = ds["power_y"].astype(np.float64)
    p_b = ds["power_buildings"]

    val_bldgs = {"building_train_4"}
    z_val_mask = np.isin(z_b, list(val_bldgs))
    p_val_mask = np.isin(p_b, list(val_bldgs))

    print(f"[TrainWM] Zone samples: train={np.sum(~z_val_mask)}, val={np.sum(z_val_mask)}")
    print(f"[TrainWM] Power samples: train={np.sum(~p_val_mask)}, val={np.sum(p_val_mask)}")

    z_scaler = StandardScaler()
    z_X_tr = z_scaler.fit_transform(z_X[~z_val_mask])
    z_X_va = z_scaler.transform(z_X[z_val_mask])

    z_mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="tanh",
        alpha=1e-3,
        batch_size=512,
        learning_rate_init=1e-3,
        max_iter=80,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
        verbose=False,
    )
    z_mlp.fit(z_X_tr, z_y_res[~z_val_mask])
    phys_mae = float(np.mean(np.abs(z_y_res[z_val_mask])))
    hyb_mae = float(np.mean(np.abs(z_y_res[z_val_mask] - z_mlp.predict(z_X_va))))
    print(f"[TrainWM] Val 1-step Zone MAE: GreyBox={phys_mae:.4f} K -> Hybrid={hyb_mae:.4f} K")

    # Physics-informed non-negative zero-intercept Ridge on active load features [0..6]
    # Guarantees Elec=0 & Gas=0 when all AHUs/pumps are OFF and zero OOD extrapolation spikes
    p_X_phys_tr = p_X[~p_val_mask, :7]
    p_X_phys_va = p_X[p_val_mask, :7]

    e_reg = Ridge(alpha=1.0, fit_intercept=False, positive=True, random_state=42)
    e_reg.fit(p_X_phys_tr, p_y[~p_val_mask, 0])
    e_pred_va = np.maximum(0.0, e_reg.predict(p_X_phys_va))
    e_rel = float(np.mean(np.abs(e_pred_va - p_y[p_val_mask, 0])) / max(1.0, np.mean(p_y[p_val_mask, 0])))

    g_reg = Ridge(alpha=1.0, fit_intercept=False, positive=True, random_state=42)
    g_reg.fit(p_X_phys_tr, p_y[~p_val_mask, 1])
    g_pred_va = np.maximum(0.0, g_reg.predict(p_X_phys_va))
    g_rel = float(np.mean(np.abs(g_pred_va - p_y[p_val_mask, 1])) / max(1.0, np.mean(p_y[p_val_mask, 1])))
    print(f"[TrainWM] Val Power RelMAE (Phys-Ridge): Elec={e_rel*100:.2f}%, Gas={g_rel*100:.2f}%")

    e_coef = np.zeros(p_X.shape[1], dtype=np.float64)
    e_coef[:7] = e_reg.coef_
    g_coef = np.zeros(p_X.shape[1], dtype=np.float64)
    g_coef[:7] = g_reg.coef_

    wm = GraphThermalWorldModel({
        "z_mean": z_scaler.mean_,
        "z_scale": z_scaler.scale_,
        "z_weights": z_mlp.coefs_,
        "z_biases": z_mlp.intercepts_,
        "p_mean": np.zeros(p_X.shape[1], dtype=np.float64),
        "p_scale": np.ones(p_X.shape[1], dtype=np.float64),
        "e_weights": [e_coef.reshape(-1, 1)],
        "e_biases": [np.zeros(1, dtype=np.float64)],
        "g_weights": [g_coef.reshape(-1, 1)],
        "g_biases": [np.zeros(1, dtype=np.float64)],
    })
    wm.save_npz(args.out)
    print(f"[TrainWM] Saved weights to {args.out} in {time.perf_counter() - t0:.1f}s")

    # Gatekeeper verification on completely unseen buildings (building_train_5 & 6)
    for bldg in ("building_train_5", "building_train_6"):
        b_dir = STARTER_KIT_DIR / "smart_buildings" / "training_scenarios" / bldg
        if b_dir.exists():
            wth = sorted(d.name for d in b_dir.iterdir() if (d / "config.gin").exists())[0]
            mae_1h, ee, ge = evaluate_unseen_1h_rollout(wm, bldg, wth, steps=144)
            print(f"[Gatekeeper OOD] {bldg}/{wth}: 1h Rollout MAE={mae_1h:.4f} K (<0.25K), ElecErr={ee*100:.2f}%, GasErr={ge*100:.2f}%")


if __name__ == "__main__":
    main()

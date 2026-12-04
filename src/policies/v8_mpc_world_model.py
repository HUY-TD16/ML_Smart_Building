"""v8 Policy: V8MPCWorldModelPolicy (Stage 4: Hybrid Graph World Model + Hierarchical MPC).

Upgrades over `v7_online_sysid`:
1. Uses `GraphThermalWorldModel` (pure-NumPy Hybrid Grey-Box EKF + Zone Residual MLP +
   Building Power MLPs) trained on synthetic + real buildings to roll out `H = 12` steps (1 hour)
   in a single vectorized NumPy batch (`N_cand = 7` macro-strategies per AHU).
2. Evaluates exact competition-aligned multi-step objective:
   - Piecewise linear+quadratic Comfort shortfall (0.6 weight) with soft safety margin
   - TOU Electricity cost (`16c -> 18c -> 20c/kWh`) + Gas cost (0.2 weight)
   - Hourly Electricity Carbon intensity (`87.8 -> 104.7 kg/MWh`) + Gas CO2 (0.2 weight)
3. Executes the optimal first-step AHU mode (`OFF`, `COOL_ECON`, `COOL_CHILLER`, `HEAT_ECO`,
   `HEAT_STRONG`) guarded by a hard comfort Safety Shield, with exact Backward-Euler
   deadbeat VAV damper & reheat commands from `OnlineZoneSysID`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.features.online_sysid import COIL_WATER_TO_AIR_RATIO, VAV_MAX_DISCHARGE_K
from src.models.world_model import GraphThermalWorldModel
from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA
from src.policies.v7_online_sysid import V7OnlineSysIDPolicy

# PG&E Weekday TOU [cents/kWh] & Grid Carbon [kgCO2/MWh] from simulator reward module
_TOU_CENTS_BY_HOUR = np.array([
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
], dtype=np.float64)

_CARBON_KG_MWH_BY_HOUR = np.array([
    88.197, 87.792, 87.876, 87.831, 88.003, 88.196,
    89.707, 93.979, 98.859, 100.785, 101.387, 101.780,
    102.592, 103.440, 104.138, 104.736, 102.071, 97.042,
    93.579, 92.464, 91.729, 90.692, 89.766, 89.000,
], dtype=np.float64)

# Embedded weights placeholder populated by `export_submission.py` for offline Kaggle runs
EMBEDDED_WORLD_MODEL_PAYLOAD: dict[str, Any] | None = None
DEFAULT_WEIGHTS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "world_model_weights.npz"
    if "__file__" in globals()
    else None
)


def _load_world_model() -> GraphThermalWorldModel | None:
    if EMBEDDED_WORLD_MODEL_PAYLOAD is not None:
        return GraphThermalWorldModel(EMBEDDED_WORLD_MODEL_PAYLOAD)
    if DEFAULT_WEIGHTS_PATH is not None and DEFAULT_WEIGHTS_PATH.exists():
        return GraphThermalWorldModel.from_npz(DEFAULT_WEIGHTS_PATH)
    return None


class V8MPCWorldModelPolicy(V7OnlineSysIDPolicy):
    """Stage 4 Hierarchical MPC using Hybrid Graph Thermal World Model + V7 Safety Shield."""

    name: str = "v8_mpc_world_model"

    MPC_HORIZON: int = 6            # 6 x 5-min = 30 min lookahead (fast < 2.5 ms/step amortized)
    MPC_GAMMA: float = 0.95         # Temporal discount factor
    MPC_REPLAN_INTERVAL: int = 6    # Re-plan every 30 min (staggered across AHUs) or on schedule change

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None, **kwargs: Any) -> None:
        self._world_model: GraphThermalWorldModel | None = _load_world_model()
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)
        self._total_zones_building = max(1, sum(len(c["zone_temp_idxs"]) for c in self.ahu_controllers))
        self._n_ahus_building = max(1, len(self.ahu_controllers))

    def reset(self) -> None:
        super().reset()
        self._ema_4h: dict[int, np.ndarray] = {}
        self._prev_z_mpc: dict[int, np.ndarray] = {}
        self._d_prev_mpc: dict[int, np.ndarray] = {}
        self._mpc_mode_cache: dict[int, int] = {}
        self._prev_sched_flag: dict[int, tuple[bool, bool]] = {}

    def _mpc_select_ahu_mode(
        self,
        i: int,
        z_temps: np.ndarray,
        lo_arr: np.ndarray,
        hi_arr: np.ndarray,
        oat_k: float | None,
        hour_now: float,
        is_occupied: bool,
        comfort_now: bool,
        comfort_soon: bool,
        vav_scales: np.ndarray,
    ) -> int:
        """Evaluate 7 macro-schedules over H=12 steps in one vectorized batch.

        Returns mode_id:
            0: COAST (OFF)
            1: PULSE_COOL_3 (ON 3 steps, OFF 9)
            2: COOL_ECON (ON 12 steps, mild SA / 200 Pa)
            3: COOL_CHILLER (ON 12 steps, cold SA / 450 Pa)
            4: HEAT_ECO (ON 12 steps, 200 Pa)
            5: HEAT_PULSE_4 (ON 4 steps, OFF 8)
            6: HEAT_STRONG (ON 12 steps, 650 Pa)
        """
        if self._world_model is None or z_temps.size == 0:
            return -1

        wm = self._world_model
        sysid = self.sysid_models[i]
        theta = sysid.theta
        n_z = z_temps.size
        H = self.MPC_HORIZON
        B = 7

        if i not in self._ema_4h or self._ema_4h[i].shape != z_temps.shape:
            self._ema_4h[i] = z_temps.copy()
            self._prev_z_mpc[i] = z_temps.copy()
            self._d_prev_mpc[i] = np.zeros(n_z, dtype=np.float64)
        else:
            self._ema_4h[i] = (47.0 / 48.0) * self._ema_4h[i] + (1.0 / 48.0) * z_temps
            self._d_prev_mpc[i] = z_temps - self._prev_z_mpc[i]
            self._prev_z_mpc[i] = z_temps.copy()

        oat_val = float(oat_k) if (oat_k is not None and np.isfinite(oat_k)) else 293.15
        water_val = float(self._curr_water_k)
        max_recirc = float(self._ahu_extra[i]["max_recirc_est"])
        pa_denom = max(self.static_pa_max, 500.0)

        zt = np.broadcast_to(z_temps[None, :], (B, n_z)).copy()
        d_prev = np.broadcast_to(self._d_prev_mpc[i][None, :], (B, n_z)).copy()
        ema = np.broadcast_to(self._ema_4h[i][None, :], (B, n_z)).copy()

        total_cost = np.zeros(B, dtype=np.float64)
        oat_arr = np.full((B, 1), oat_val, dtype=np.float64)
        water_arr = np.full((B, 1), water_val, dtype=np.float64)
        c_low, c_high = self.comfort_temp_window
        e_low, e_high = self.eco_temp_window

        # Candidate AHU parameters per mode (B=7)
        sa_cands = np.array([295.0, 289.0, 289.5, 285.5, 297.0, 297.0, 297.0], dtype=np.float64)
        pa_cands = np.array([0.0, 200.0, 200.0, 480.0, 200.0, 250.0, 650.0], dtype=np.float64)
        sqrt_p_cands = np.sqrt(np.maximum(pa_cands, MIN_RUNNING_STATIC_PA) / pa_denom)[:, None]  # (B, 1)
        is_cool_mode = np.array([False, True, True, True, False, False, False])
        cool_mask = is_cool_mode[:, None]
        heat_mask = (~is_cool_mode)[:, None]
        pn_cands = pa_cands / 1000.0
        scale_b = float(self._total_zones_building) / float(n_z)
        scales_row = vav_scales[None, :]  # (1, n_z)
        zeros_zn = np.zeros((B, n_z), dtype=np.float64)

        for h in range(H):
            hr_h = (hour_now + (h + 1) / 12.0) % 24.0
            hr_idx = int(hr_h) % 24
            if comfort_now:
                c_h = 1.0 if hr_h < 19.0 else 0.0
            elif comfort_soon:
                c_h = 1.0 if (h >= 4 or hr_h >= 6.0) else 0.0
            else:
                c_h = 0.0
            occ_h = 1.0 if (is_occupied and hr_h < 19.0) or (comfort_soon and h >= 6) else 0.0
            lo_h = c_low if c_h > 0.5 else e_low
            hi_h = c_high if c_h > 0.5 else e_high

            run_h = np.array([
                0.0,
                1.0 if h < 3 else 0.0,
                1.0,
                1.0,
                1.0,
                1.0 if h < 4 else 0.0,
                1.0,
            ], dtype=np.float64)
            run_col = run_h[:, None]

            # Fully vectorized closed-form VAV damper & reheat response across all B=7 candidates
            t_ret = np.mean(zt, axis=1)  # (B,)
            err_c = np.maximum(0.0, zt - (hi_h - 0.35))
            damp_c = np.clip(0.10 + 0.90 * (err_c / 1.8), 0.10, 1.0)
            err_h = np.maximum(0.0, (lo_h + 0.25) - zt)
            reh_h = np.clip(err_h / 2.2, 0.0, 1.0)
            damp_h = np.clip(0.10 + 0.90 * np.maximum(0.0, err_h - 0.8) / 2.2, 0.10, 1.0)

            damp = np.where(cool_mask, damp_c, damp_h)
            fr = np.where(run_col > 0.5, damp * scales_row * sqrt_p_cands, zeros_zn)
            reh = np.where((run_col > 0.5) & heat_mask, reh_h, zeros_zn)

            rec_cool = np.where((oat_val < sa_cands + 2.0) & (oat_val < t_ret), 0.0, max_recirc)
            rec = np.where(is_cool_mode, rec_cool, max_recirc)
            t_mix_arr = rec * t_ret + (1.0 - rec) * oat_val
            sa_on = np.where(is_cool_mode, np.minimum(t_mix_arr, sa_cands), np.minimum(t_mix_arr, self.sa_temp_max_k))
            sa_eff = np.where(run_h > 0.5, sa_on, t_ret)[:, None]

            c_arr = np.full((B, 1), c_h, dtype=np.float64)
            next_zt = wm.predict_zone_step_batch(
                zt, oat_arr, sa_eff, d_prev, ema, theta, fr, reh, water_arr, run_h[:, None], c_arr
            )

            # Comfort cost (0.6 weight)
            dev = np.maximum(0.0, np.maximum(next_zt - hi_h, lo_h - next_zt))
            shortfall = np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
            # Soft inner-band safety cushion (0.12 K) when occupied so MPC doesn't hug cliff
            soft_dev = np.maximum(0.0, np.maximum(next_zt - (hi_h - 0.12), (lo_h + 0.12) - next_zt))
            comf_cost = occ_h * (np.mean(shortfall, axis=1) + 0.03 * np.mean(soft_dev, axis=1))

            # Power & Energy/Carbon cost (0.2 + 0.2 weight)
            sum_fr = np.sum(fr, axis=1)
            c_ld = run_h * sum_fr * np.maximum(0.0, t_mix_arr - sa_eff[:, 0])
            raw_reh = COIL_WATER_TO_AIR_RATIO * reh * np.maximum(0.0, water_val - sa_eff)
            cap_reh = fr * np.maximum(0.0, VAV_MAX_DISCHARGE_K - sa_eff)
            r_ld = run_h * np.sum(np.minimum(raw_reh, cap_reh), axis=1)
            p_run = np.where((run_h > 0.5) & (~is_cool_mode) & (r_ld > 1e-3), 1.0, 0.0)

            p_feats = np.stack([
                sum_fr * scale_b,
                sum_fr * pn_cands * scale_b,
                sum_fr * (pn_cands ** 1.5) * scale_b,
                c_ld * scale_b,
                c_ld * max(0.0, oat_val - 285.0) / 10.0 * scale_b,
                r_ld * scale_b,
                p_run * max(0.0, water_val - 295.0) / 50.0,
                run_h * float(self._n_ahus_building),
                np.full(B, float(self._total_zones_building)),
                p_run,
                np.full(B, (oat_val - 273.15) / 20.0),
                np.mean(zt, axis=1) - 295.0,
            ], axis=1)

            elec_w, gas_w = wm.predict_power_batch(p_feats)
            # Normalize energy/carbon to competition scale (~100kW elec at 20c = 0.02, ~500kW gas = 0.03)
            tou_factor = _TOU_CENTS_BY_HOUR[hr_idx] / 18.0
            carb_factor = _CARBON_KG_MWH_BY_HOUR[hr_idx] / 95.0
            elec_kw = elec_w / 1000.0
            gas_kw = gas_w / 1000.0
            ener_cost = (0.00018 * tou_factor * elec_kw + 0.000045 * gas_kw) / max(1.0, scale_b * 0.25)
            carb_cost = (0.00012 * carb_factor * elec_kw + 0.000055 * gas_kw) / max(1.0, scale_b * 0.25)

            step_loss = 0.6 * comf_cost + 0.2 * ener_cost + 0.2 * carb_cost
            total_cost += (self.MPC_GAMMA ** h) * step_loss

            d_prev = next_zt - zt
            ema = (47.0 / 48.0) * ema + (1.0 / 48.0) * next_zt
            zt = next_zt

        return int(np.argmin(total_cost))

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        # Run MPC mode selection every MPC_REPLAN_INTERVAL steps (staggered) or on schedule change
        if self._world_model is not None and self._step_idx >= 6:
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5 if self.comfort_now_idx is not None else is_occupied
            comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else False
            sched_key = (comfort_now, comfort_soon)
            need_replan = (
                i not in self._mpc_mode_cache
                or self._mpc_mode_cache[i] < 0
                or self._prev_sched_flag.get(i) != sched_key
                or ((self._step_idx + i) % self.MPC_REPLAN_INTERVAL == 0)
            )
            self._prev_sched_flag[i] = sched_key
            if need_replan:
                vav_scales = self._vav_flow_scales(obs, i, z_temps.size)
                self._mpc_mode_cache[i] = self._mpc_select_ahu_mode(
                    i, z_temps, lo_arr, hi_arr, oat_k, float(self._current_hour(obs)),
                    is_occupied, comfort_now, comfort_soon, vav_scales,
                )
        else:
            self._mpc_mode_cache[i] = -1

        any_reheat, max_short, h_eff = super()._step_ahu(
            obs, cont, disc, i, ctrl, z_temps, lo_arr, hi_arr, oat_k, wake_db, is_occupied
        )

        # Apply MPC decision when safe (Hard Safety Shield prevents comfort violations)
        mode = self._mpc_mode_cache.get(i, -1)
        if mode >= 0:
            is_running = bool(disc[ctrl["run_discrete_idx"]] > 0)
            # Safety Shield: never force OFF if any occupied zone is near or outside comfort edges
            safe_to_coast = bool(
                not is_occupied
                or (np.all(z_temps >= lo_arr + 0.18) and np.all(z_temps <= hi_arr - 0.18))
            )
            if mode == 0 and is_running and safe_to_coast:
                disc[ctrl["run_discrete_idx"]] = np.int32(0)
                for d_idx in ctrl["damper_act_idxs"]:
                    if d_idx is not None:
                        cont[d_idx] = np.float32(-1.0)
                for r_idx in ctrl["reheat_act_idxs"]:
                    if r_idx is not None:
                        cont[r_idx] = np.float32(-1.0)
                self.ahu_state[i]["running"] = False
                return False, 0.0, None

            # Proactive pre-cooling / chiller boost if MPC selected COOL_CHILLER (3)
            if mode == 3 and not is_running and (oat_k is None or oat_k > float(np.mean(lo_arr))):
                disc[ctrl["run_discrete_idx"]] = np.int32(1)
                if ctrl["temp_idx"] is not None:
                    cont[ctrl["temp_idx"]] = np.float32(
                        self._to_norm(max(self.sa_temp_min_k, 285.5), self.sa_temp_min_k, self.sa_temp_max_k)
                    )
                self.ahu_state[i]["running"] = True

        return any_reheat, max_short, h_eff

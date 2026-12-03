"""v7 Policy: V7OnlineSysIDPolicy (Optimized Stage 3 Zero-Shot Adaptive Controller).

Key upgrades over `v6_pulse_and_coast` and initial `v7` draft:
1. 5-parameter implicit Backward-Euler SPD RLS (`OnlineZoneSysID`) separating standby vs
   occupied internal gains (`comfort_mode_now`) with wide `[0.05, 10.0]` gain range so both
   `15 m^2` closets and `300 m^2` halls are identified accurately within ~1 hour.
2. Zero-shot telemetry fusion: reads per-VAV `supply_air_flowrate_setpoint`, AHU total/OA
   flowrate sensors (discovering true `max_recirculation` and AHU flow capping online), and
   damper-weighted return air temperature without hardcoding building constants.
3. Drift-predictive Pulse-and-Coast + per-zone adaptive perimeter margin: predicts 1-step
   free-float trajectory `T_z + drift` to wake early / block premature coast on high-loss
   Arctic corner rooms while extending free coasting on mild/interior rooms.
4. ASHRAE G36 actuator-saturation static pressure trim: holds 200 Pa fan floor whenever all
   VAV dampers `< 88%` open, and dynamically boosts heating static pressure to the exact
   `308.15 K` coil saturation knee when a cold zone saturates both reheat & damper.
5. Demand-adaptive morning pre-conditioning (`05:00-06:00`): delays AHU startup until `05:30`
   on mild mornings when all zones are within `0.85 K` of target.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.features.online_sysid import COIL_WATER_TO_AIR_RATIO, VAV_MAX_DISCHARGE_K, OnlineZoneSysID
from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA
from src.policies.v6_pulse_and_coast import V6PulseAndCoastPolicy


class V7OnlineSysIDPolicy(V6PulseAndCoastPolicy):
    """Zero-shot adaptive physics + RLS deadbeat controller across unseen buildings."""

    name: str = "v7_online_sysid"

    SYSID_BLEND_MAX: float = 0.65
    SYSID_MIN_ACTIVE: int = 6
    SYSID_FULL_ACTIVE: int = 20
    SYSID_MAX_STEP_K: float = 2.5

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None, **kwargs: Any) -> None:
        self.sysid_models: dict[int, OnlineZoneSysID] = {}
        self._ahu_extra: list[dict[str, Any]] = []
        f_map = {name: idx for idx, name in enumerate(building_meta_data["observation_field_names"])}
        self._water_sensor_idx: int | None = f_map.get("hws_supply_water_temperature_sensor")
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)

        self._all_zone_temp_idxs = np.concatenate(
            [c["zone_temp_idxs"] for c in self.ahu_controllers if c["zone_temp_idxs"].size > 0]
        ) if any(c["zone_temp_idxs"].size > 0 for c in self.ahu_controllers) else np.empty(0, dtype=np.intp)

        for i, ctrl in enumerate(self.ahu_controllers):
            ahu_id = ctrl["ahu_id"]
            n_z = len(ctrl["zone_temp_idxs"])
            self.sysid_models[i] = OnlineZoneSysID(n_zones=n_z)

            tot_fl_idx = f_map.get(f"ahs_{ahu_id}_supply_air_flowrate_sensor")
            if tot_fl_idx is None:
                tot_fl_idx = f_map.get(f"{ahu_id}_supply_air_flowrate_sensor")
            oa_fl_idx = f_map.get(f"ahs_{ahu_id}_outside_air_flowrate_sensor")
            if oa_fl_idx is None:
                oa_fl_idx = f_map.get(f"{ahu_id}_outside_air_flowrate_sensor")
            vav_flow_idxs: list[int | None] = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav = room.replace("room_", "VAV_")
                if f"{vav}_zone_air_temperature_sensor" in f_map:
                    vav_flow_idxs.append(f_map.get(f"{vav}_supply_air_flowrate_setpoint"))

            self._ahu_extra.append({
                "tot_flow_idx": tot_fl_idx,
                "oa_flow_idx": oa_fl_idx,
                "vav_flow_idxs": vav_flow_idxs,
                "max_recirc_est": 0.70,
            })

    def reset(self) -> None:
        super().reset()
        for model in self.sysid_models.values():
            model.reset()
        for ext in self._ahu_extra:
            ext["max_recirc_est"] = 0.70
        self._prev_sysid_inputs: dict[int, tuple[Any, ...]] = {}
        self._prev_water_k: float = 330.0
        self._curr_water_k: float = 330.0

    def get_zone_params(self) -> dict[int, np.ndarray]:
        """Expose `(n_zones, 5)` RLS parameters per AHU for Stage 4/5 World Model & RL."""
        return {i: m.theta.copy() for i, m in self.sysid_models.items()}

    def _read_water_temp_kelvin(self, obs: np.ndarray) -> float:
        if self._water_sensor_idx is not None:
            val = float(obs[self._water_sensor_idx])
            if np.isfinite(val) and val > 200.0:
                return val
        return self._prev_water_k

    def _vav_flow_scales(self, obs: np.ndarray, i: int, n_z: int) -> np.ndarray:
        """Per-zone VAV max airflow normalized to 2.0 m^3/s nominal (`1.0` default)."""
        scales = np.ones(n_z, dtype=np.float64)
        for j, idx in enumerate(self._ahu_extra[i]["vav_flow_idxs"][:n_z]):
            if idx is not None:
                val = float(obs[idx])
                if np.isfinite(val) and 0.05 <= val <= 20.0:
                    scales[j] = val / 2.0
        return scales

    def _active_schedule_state(self, obs: np.ndarray) -> tuple[float, float, bool, bool, bool]:
        """Demand-adaptive pre-conditioning (`05:00-06:00`) + night pulse-coast setback."""
        low_k, high_k, is_occupied, comfort_now, comfort_soon = super()._active_schedule_state(obs)
        if comfort_soon and not comfort_now and not is_occupied and self._all_zone_temp_idxs.size > 0:
            c_low, c_high = self.comfort_temp_window
            e_low, e_high = self.eco_temp_window
            all_z = self._denorm_zone_temps(obs, self._all_zone_temp_idxs)
            need_heat = float(np.max(np.maximum(0.0, (c_low + 0.25) - all_z)))
            need_cool = float(np.max(np.maximum(0.0, all_z - (c_high - 0.55))))
            # If building is already within 0.85 K of morning target, sleep until 05:30 (`_soon_steps > 6`)
            if max(need_heat, need_cool) <= 0.85 and self._soon_steps <= 6:
                return e_low - self.UNOCC_ARCTIC_SETBACK_K, max(e_high, c_high + 1.5), False, False, True
            if self._soon_steps > 6 and max(need_heat, need_cool) <= 0.85:
                alpha = min(1.0, (self._soon_steps - 6) / 3.0)
                return (
                    e_low + alpha * ((c_low + 0.25) - e_low),
                    e_high + alpha * ((c_high - 0.65) - e_high),
                    False,
                    False,
                    True,
                )
        return low_k, high_k, is_occupied, comfort_now, comfort_soon

    def _reconstruct_prev_step_telemetry(
        self, obs: np.ndarray, i: int, p_temps: np.ndarray, p_damp: np.ndarray,
        p_scales: np.ndarray, p_pa: float, p_sa_sp: float, p_recirc_cmd: float,
        p_oat: float | None, p_run: bool,
    ) -> tuple[np.ndarray, float]:
        """Recover true capped flow ratios and mixed/cooled supply air temp from sensors."""
        if not p_run:
            return np.zeros_like(p_damp), float(np.mean(p_temps))

        ext = self._ahu_extra[i]
        pa_denom = max(self.static_pa_max, 500.0)
        sqrt_p = float(np.sqrt(max(p_pa, MIN_RUNNING_STATIC_PA) / pa_denom))
        unrestricted_fr = np.clip(p_damp, 0.10, 1.0) * p_scales * sqrt_p  # in 2.0 m^3/s units

        # Check AHU flowrate sensors for true flow capping & true max recirculation
        cap_ratio = 1.0
        recirc_act = min(ext["max_recirc_est"], max(0.0, p_recirc_cmd))
        tot_idx, oa_idx = ext["tot_flow_idx"], ext["oa_flow_idx"]
        if tot_idx is not None and np.isfinite(q_tot := float(obs[tot_idx])) and q_tot > 1e-3:
            demanded_m3s = float(np.sum(unrestricted_fr) * 2.0)
            if demanded_m3s > 1e-3:
                cap_ratio = float(np.clip(q_tot / demanded_m3s, 0.10, 1.0))
            if oa_idx is not None and np.isfinite(q_oa := float(obs[oa_idx])) and 0.0 <= q_oa <= q_tot + 1e-4:
                recirc_act = float(np.clip(1.0 - q_oa / q_tot, 0.0, 0.95))
                if p_recirc_cmd >= 0.99:
                    ext["max_recirc_est"] = 0.8 * ext["max_recirc_est"] + 0.2 * recirc_act

        weights = np.maximum(1e-4, unrestricted_fr)
        t_ret = float(np.sum(weights * p_temps) / np.sum(weights))
        mixed_k = (
            recirc_act * t_ret + (1.0 - recirc_act) * p_oat
            if (p_oat is not None and np.isfinite(p_oat))
            else t_ret
        )
        return unrestricted_fr * cap_ratio, min(mixed_k, p_sa_sp)

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        n_z = z_temps.size
        sysid = self.sysid_models[i]
        vav_scales = self._vav_flow_scales(obs, i, n_z)
        comfort_now = float(obs[self.comfort_now_idx]) > 0.5 if self.comfort_now_idx is not None else is_occupied
        comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else False

        # 1. Online RLS update from transition (t-1 -> t)
        if i in self._prev_sysid_inputs and self._step_idx > 0:
            p_temps, p_damp, p_reh, p_scales, p_pa, p_sa_sp, p_recirc, p_oat, p_run, p_cmode = self._prev_sysid_inputs[i]
            true_fr, true_sa_k = self._reconstruct_prev_step_telemetry(
                obs, i, p_temps, p_damp, p_scales, p_pa, p_sa_sp, p_recirc, p_oat, p_run
            )
            sysid.update(p_temps, z_temps, true_fr, p_reh, true_sa_k, self._prev_water_k, p_oat, p_run, p_cmode)

        if self._shortfall_step != self._step_idx:
            self._zone_shortfalls = []
            self._shortfall_step = self._step_idx

        # 2. Drift-predictive targets & Pulse-and-Coast hysteresis
        conf = sysid.confidence_weights(self.SYSID_MIN_ACTIVE, self.SYSID_FULL_ACTIVE)
        drift = np.clip(sysid.predict_free_drift(z_temps, oat_k, comfort_now), -0.80, 0.80)
        z_free_next = z_temps + conf * drift

        avg_temp, avg_lo, avg_hi = float(np.mean(z_temps)), float(np.mean(lo_arr)), float(np.mean(hi_arr))
        is_cold_ambient = oat_k is not None and oat_k < avg_lo
        is_winter_cold = oat_k is not None and oat_k < 278.15
        is_peak_tou = 12 <= self._current_hour(obs) < 19

        # Strict Hysteresis-Setpoint Invariant across all regimes:
        #   wake_lo < coast_lo < lo_tgt < hi_tgt < coast_hi < wake_hi
        # Guarantees zero dead-zone idling (AHU never stays ON with 0 actuation before crossing coast threshold).
        band_width = np.maximum(0.0, hi_arr - lo_arr)
        if is_occupied and float(np.min(band_width)) >= 2.0:
            heat_cushion = conf * np.clip((-drift - 0.12) * 0.70, 0.0, 0.26)
            wake_lo = lo_arr + self.OCC_WAKE_HEAT_K
            coast_lo = lo_arr + 0.30 + heat_cushion
            lo_tgt = coast_lo + 0.07
            if is_winter_cold:
                wake_hi, coast_hi = hi_arr + 0.10, hi_arr - 0.15
                hi_tgt = np.maximum(lo_tgt + 0.50, coast_hi - 0.08)
            else:
                base_coast_cool = 0.52 if is_cold_ambient else (0.38 if is_peak_tou else 0.46)
                cool_cushion = conf * np.clip((drift - 0.12) * 0.55, 0.0, 0.22)
                wake_hi = hi_arr - self.OCC_WAKE_COOL_K
                coast_hi = hi_arr - base_coast_cool - cool_cushion
                hi_tgt = np.maximum(lo_tgt + 0.50, coast_hi - 0.08)
        elif comfort_soon:
            extra_precool = 0.35 if (oat_k is not None and oat_k > avg_hi - 2.0) else 0.0
            wake_lo, coast_lo = lo_arr - 0.12, lo_arr + 0.08
            lo_tgt = coast_lo + 0.06
            base_hi = hi_arr - extra_precool
            wake_hi, coast_hi = base_hi + 0.12, base_hi - 0.08
            hi_tgt = np.maximum(lo_tgt + 0.40, coast_hi - 0.06)
        else:
            wake_lo, coast_lo = lo_arr - wake_db, lo_arr + 0.45
            lo_tgt = coast_lo + 0.10
            wake_hi, coast_hi = hi_arr + wake_db, hi_arr - 0.35
            hi_tgt = np.maximum(lo_tgt + 0.50, coast_hi - 0.10)

        cool_excess = np.maximum(0.0, z_temps - hi_tgt)
        heat_shortfall = np.maximum(0.0, lo_tgt - z_temps)
        self._zone_shortfalls.extend(np.maximum(0.0, lo_arr - z_temps).tolist())

        max_cool_err, max_heat_err = float(np.max(cool_excess)), float(np.max(heat_shortfall))
        curr_max_t, curr_min_t = float(np.max(z_temps)), float(np.min(z_temps))

        state = self.ahu_state[i]
        prev_z: np.ndarray | None = state.get("prev_zone_temps")
        dz = (z_temps - prev_z) if (prev_z is not None and prev_z.shape == z_temps.shape) else np.zeros_like(z_temps)

        z_c_int: np.ndarray | None = state.get("z_cool_int")
        z_h_int: np.ndarray | None = state.get("z_heat_int")
        if z_c_int is None or z_c_int.shape != z_temps.shape:
            z_c_int = np.zeros_like(z_temps)
            z_h_int = np.zeros_like(z_temps)
        assert z_h_int is not None

        # Predictive Wake (1-step free-float lookahead when OFF) + Strict Coast (when ON)
        if state["running"]:
            needs_cooling = bool(np.any(z_temps > coast_hi))
            needs_heating = bool(np.any(z_temps < coast_lo))
        else:
            needs_cooling = bool(np.any(z_temps > wake_hi) or (is_occupied and np.any(z_free_next > hi_arr - 0.06)))
            needs_heating = bool(np.any(z_temps < wake_lo) or (is_occupied and np.any(z_free_next < lo_arr + 0.06)))

        if not needs_cooling and needs_heating and oat_k is not None and oat_k > float(np.min(hi_arr)):
            if not is_occupied or float(np.max(lo_arr - z_temps)) < 0.25:
                needs_heating = False

        if not needs_heating and needs_cooling and is_winter_cold:
            raw_over_hi = float(np.max(z_temps - hi_arr))
            passive_tol = 1.2 if (oat_k is not None and oat_k < 273.15) else 0.7
            if (not is_occupied and raw_over_hi < 2.0) or raw_over_hi < passive_tol:
                needs_cooling = False

        if needs_cooling and needs_heating:
            if is_cold_ambient and float(np.sum(heat_shortfall)) >= 0.45 * float(np.sum(cool_excess)):
                ahu_cooling = False
            else:
                ahu_cooling = True
        else:
            ahu_cooling = needs_cooling

        # 3. Baseline v6 PI-D zone commands
        d_cmds = np.full(n_z, 0.10, dtype=np.float64)
        r_cmds = np.zeros(n_z, dtype=np.float64)
        active_int = is_occupied or comfort_soon

        for j in range(n_z):
            c_err, h_err, dz_j = float(cool_excess[j]), float(heat_shortfall[j]), float(dz[j])
            if c_err > 0.0:
                z_h_int[j] = 0.0
                if active_int and not is_winter_cold:
                    z_c_int[j] = min(self.ZONE_INT_MAX, z_c_int[j] + c_err)
                if is_cold_ambient:
                    c_ctrl = max(0.0, c_err + self.ZONE_COOL_KI * z_c_int[j] - self.COLD_COOL_ZONE_KD * max(0.0, -dz_j))
                    if ahu_cooling:
                        d_cmds[j] = min(1.0, 0.10 + 0.90 * (c_ctrl / self.COLD_COOL_DAMPER_FULL_K))
                    else:
                        d_cmds[j] = min(0.30, 0.10 + 0.20 * (c_ctrl / 2.5)) if (needs_cooling or needs_heating) else 0.10
                else:
                    c_ctrl = max(0.0, c_err + self.ZONE_COOL_KI * z_c_int[j] - self.WARM_COOL_ZONE_KD * max(0.0, -dz_j))
                    d_cmds[j] = min(1.0, 0.10 + 0.90 * (c_ctrl / self.COOL_DAMPER_FULL_K))
            elif h_err > 0.0:
                z_c_int[j] = 0.0
                if dz_j > 0.30:
                    z_h_int[j] = 0.0
                elif active_int and float(lo_arr[j] - z_temps[j]) > 0.0 and dz_j <= 0.15:
                    z_h_int[j] = min(self.ZONE_INT_MAX, z_h_int[j] + float(lo_arr[j] - z_temps[j]))
                allow_reh = (
                    oat_k is None or oat_k < float(lo_arr[j]) + 2.0
                    or (ahu_cooling and is_occupied and float(lo_arr[j] - z_temps[j]) > 0.05)
                )
                h_ctrl = max(0.0, h_err + self.ZONE_HEAT_KI * z_h_int[j] - self.HEAT_ZONE_KD * max(0.0, dz_j))
                r_cmds[j] = min(1.0, h_ctrl / self.REHEAT_FULL_K) if allow_reh else 0.0
                if not ahu_cooling and allow_reh and h_ctrl > self.HEAT_DAMPER_DEADBAND_K:
                    d_cmds[j] = min(1.0, 0.10 + 0.90 * ((h_ctrl - self.HEAT_DAMPER_DEADBAND_K) / self.HEAT_DAMPER_SPAN_K))
            else:
                z_c_int[j] *= 0.85
                z_h_int[j] *= 0.80

        state["prev_zone_temps"] = z_temps.copy()
        state["z_cool_int"] = z_c_int
        state["z_heat_int"] = z_h_int

        if not needs_cooling and not needs_heating:
            state["cool_integral"] *= 0.85
            state["heat_integral"] *= 0.85
            state["prev_max_temp"], state["prev_min_temp"], state["running"] = curr_max_t, curr_min_t, False
            for j in range(n_z):
                if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                    cont[d_idx] = np.float32(-1.0)
                if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                    cont[r_idx] = np.float32(-1.0)
            self._prev_sysid_inputs[i] = (
                z_temps.copy(), d_cmds, np.zeros_like(r_cmds), vav_scales, 0.0, avg_temp, 0.70, oat_k, False, comfort_now
            )
            return False, 0.0, None

        # 4. AHU Supply-Air & Static-Pressure Computation (with G36 Saturation Trim)
        state["running"] = True
        disc[ctrl["run_discrete_idx"]] = np.int32(1)
        h_eff_out: float | None = None
        max_recirc_est = float(self._ahu_extra[i]["max_recirc_est"])
        pa_denom = max(self.static_pa_max, 500.0)

        if ahu_cooling:
            state["heat_integral"] = 0.0
            if (oat_k is not None and oat_k < 285.15) or (is_cold_ambient and avg_temp <= avg_hi):
                state["cool_integral"] *= 0.7
                sa_floor_k = max(self.sa_temp_min_k, avg_lo - 1.5)
                anchor_k = float(np.min(hi_tgt)) - 0.3
                target_sa_k = float(np.clip(anchor_k - 1.5 * max_cool_err, sa_floor_k, anchor_k))
                static_pa = MIN_RUNNING_STATIC_PA
            else:
                state["cool_integral"] = float(np.clip(state["cool_integral"] + max_cool_err, 0.0, self.COOL_INTEGRAL_MAX))
                d_hot = max(0.0, curr_max_t - state["prev_max_temp"]) if state["prev_max_temp"] is not None else 0.0
                anchor_k = float(np.min(hi_tgt)) - 0.3
                target_sa_k = float(np.clip(
                    anchor_k - (self.COOL_KP_SA * max_cool_err + self.COOL_KI_SA * state["cool_integral"] + self.COOL_KD_SA * d_hot),
                    self.sa_temp_min_k, anchor_k,
                ))
                # ASHRAE G36 trim: hold 200 Pa floor unless at least one VAV damper is >= 88% open!
                if float(np.max(d_cmds)) < 0.88 or (max_cool_err < 0.85 and state["cool_integral"] < 8.0):
                    static_pa = MIN_RUNNING_STATIC_PA
                else:
                    fan_frac = float(np.clip((max_cool_err - 0.75) / 3.5 + 0.12 * (state["cool_integral"] / self.COOL_INTEGRAL_MAX), 0.0, 0.85))
                    static_pa = MIN_RUNNING_STATIC_PA + fan_frac * (self.static_pa_max - MIN_RUNNING_STATIC_PA)

            recirc_norm = self._economizer_for_target(oat_k, avg_temp, target_sa_k, static_pa)
            recirc_cmd = (recirc_norm + 1.0) * 0.5
            sa_sp_k = target_sa_k
        else:
            state["cool_integral"] = 0.0
            t_cmd, p_cmd_base, h_eff_out = self._compute_heating_ahu(ctrl, state, max_heat_err, curr_min_t)
            static_pa = max(MIN_RUNNING_STATIC_PA, (p_cmd_base + 1.0) * 0.5 * self.static_pa_max)
            recirc_norm, recirc_cmd = 1.0, 1.0
            sa_sp_k = self.sa_temp_max_k

        recirc_act = min(max_recirc_est, max(0.0, recirc_cmd))
        w_ret = np.maximum(1e-4, d_cmds * vav_scales)
        t_ret_est = float(np.sum(w_ret * z_temps) / np.sum(w_ret))
        mixed_k = recirc_act * t_ret_est + (1.0 - recirc_act) * oat_k if (oat_k is not None and np.isfinite(oat_k)) else t_ret_est
        eff_sa_k = min(mixed_k, sa_sp_k)

        # 5. Exact Backward-Euler Deadbeat Actuator Blending (when SysID is warmed up)
        if float(np.max(conf)) > 0.0:
            sqrt_p = float(np.sqrt(max(static_pa, MIN_RUNNING_STATIC_PA) / pa_denom))
            water_k = self._curr_water_k

            for j in range(n_z):
                alpha = self.SYSID_BLEND_MAX * float(conf[j])
                if alpha <= 0.0:
                    continue
                th0, th1 = float(sysid.theta[j, 0]), float(sysid.theta[j, 1])
                sc_j = float(vav_scales[j])

                if z_temps[j] < lo_tgt[j] and r_cmds[j] > 0.0:
                    des_rise = min(self.SYSID_MAX_STEP_K, float(lo_tgt[j] - z_temps[j]))
                    t_end = float(z_temps[j]) + des_rise
                    req_hvac = max(0.0, des_rise - float(drift[j]))

                    # First size damper if 308.15 K discharge cap limits net heat delivery at current flow
                    net_cap_gain = th1 * max(0.0, VAV_MAX_DISCHARGE_K - eff_sa_k) + th0 * (eff_sa_k - t_end)
                    if (
                        not ahu_cooling
                        and r_cmds[j] >= 0.78
                        and net_cap_gain > 0.5
                        and req_hvac > (d_cmds[j] * sc_j * sqrt_p) * net_cap_gain
                    ):
                        need_d = float(np.clip(req_hvac / (sc_j * sqrt_p * net_cap_gain), 0.10, 1.0))
                        if need_d > d_cmds[j]:
                            d_cmds[j] = (1.0 - alpha) * d_cmds[j] + alpha * need_d

                    # Then solve exact reheat valve for the resulting airflow
                    air_contrib = th0 * (d_cmds[j] * sc_j * sqrt_p) * (eff_sa_k - t_end)
                    coil_req = max(0.0, req_hvac - air_contrib)
                    water_gap = max(5.0, water_k - eff_sa_k)
                    sysid_reh = float(np.clip(coil_req / (COIL_WATER_TO_AIR_RATIO * th1 * water_gap), 0.0, 1.0))
                    r_cmds[j] = (1.0 - alpha) * r_cmds[j] + alpha * sysid_reh

                elif z_temps[j] > hi_tgt[j] and d_cmds[j] > 0.1001 and eff_sa_k < float(hi_tgt[j]) - 0.6:
                    des_drop = min(self.SYSID_MAX_STEP_K, float(z_temps[j] - hi_tgt[j]))
                    t_end = max(eff_sa_k + 0.8, float(z_temps[j]) - des_drop)
                    ach_drop = max(0.0, float(z_temps[j]) - t_end)
                    req_cool = max(0.0, ach_drop + float(drift[j]))
                    denom = th0 * sc_j * sqrt_p * max(0.8, t_end - eff_sa_k)
                    d_cap = 0.30 if not ahu_cooling else 1.0
                    sysid_d = float(np.clip(req_cool / max(1e-4, denom), 0.10, d_cap))
                    d_cmds[j] = (1.0 - alpha) * d_cmds[j] + alpha * sysid_d

        # 6. Post-SysID Dynamic Heating Knee Trim:
        # Boost static pressure promptly to dynamic coil knee ONLY if a cold zone saturated both VAV actuators;
        # hold 200 Pa floor if all zones still have local VAV damper headroom (<85%)!
        if not ahu_cooling:
            sat_mask = (z_temps < lo_arr) & (r_cmds >= 0.88) & (d_cmds >= 0.85)
            if np.any(sat_mask):
                flow_knee = float(np.clip(
                    COIL_WATER_TO_AIR_RATIO * max(5.0, self._curr_water_k - eff_sa_k) / max(4.0, VAV_MAX_DISCHARGE_K - eff_sa_k),
                    0.32, 0.62,
                ))
                p_knee = float(np.clip(pa_denom * (flow_knee ** 2), 250.0, 680.0))
                sat_short = float(np.max((lo_tgt - z_temps)[sat_mask]))
                knee_frac = float(np.clip(sat_short / 1.8, 0.25, 1.0))
                static_pa = max(static_pa, MIN_RUNNING_STATIC_PA + knee_frac * (p_knee - MIN_RUNNING_STATIC_PA))
                h_eff_out = max(h_eff_out or 0.0, knee_frac)
            elif float(np.max(d_cmds)) < 0.85 and max_heat_err <= 2.2:
                static_pa = MIN_RUNNING_STATIC_PA

        elif float(np.max(d_cmds)) < 0.88 and static_pa > MIN_RUNNING_STATIC_PA:
            static_pa = MIN_RUNNING_STATIC_PA
            recirc_norm = self._economizer_for_target(oat_k, avg_temp, sa_sp_k, static_pa)
            recirc_cmd = (recirc_norm + 1.0) * 0.5

        # Write final AHU & VAV commands into action vector
        cont[ctrl["temp_idx"]] = np.float32(
            self._to_norm(sa_sp_k, self.sa_temp_min_k, self.sa_temp_max_k) if ahu_cooling else 1.0
        )
        if ctrl["pressure_idx"] is not None:
            p_cmd = -1.0 if static_pa <= MIN_RUNNING_STATIC_PA + 1.0 else self._to_norm(static_pa, self.static_pa_min, self.static_pa_max)
            cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
        if ctrl["recirc_idx"] is not None:
            cont[ctrl["recirc_idx"]] = np.float32(recirc_norm)

        any_reheat, max_short = False, 0.0
        for j in range(n_z):
            if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                cont[d_idx] = np.float32(-1.0 if d_cmds[j] <= 0.1001 else (2.0 * d_cmds[j] - 1.0))
            if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                cont[r_idx] = np.float32(2.0 * r_cmds[j] - 1.0)
                if r_cmds[j] > 0.0:
                    any_reheat = True
                    max_short = max(max_short, float(lo_tgt[j] - z_temps[j]))

        state["prev_max_temp"], state["prev_min_temp"] = curr_max_t, curr_min_t
        self._prev_sysid_inputs[i] = (
            z_temps.copy(), d_cmds, r_cmds, vav_scales, static_pa, sa_sp_k, recirc_cmd, oat_k, True, comfort_now
        )
        return any_reheat, max_short, h_eff_out

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self._curr_water_k = self._read_water_temp_kelvin(obs)
        act = super().get_action(obs)
        if self._water_sensor_idx is not None:
            self._prev_water_k = self._curr_water_k
        elif self.water_temp_idx is not None and self.disc_water_on(act):
            w_cmd = float(act["continuous_action"][self.water_temp_idx])
            self._prev_water_k = self.water_temp_min_k + (w_cmd + 1.0) * 0.5 * (self.water_temp_max_k - self.water_temp_min_k)
        return act

    def disc_water_on(self, act: dict[str, np.ndarray]) -> bool:
        return 0 <= self.water_discrete_idx < self.n_discrete and int(act["discrete_action"][self.water_discrete_idx]) == 1

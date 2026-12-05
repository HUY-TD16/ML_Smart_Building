"""Kaggle submission for `v6_pulse_and_coast` (NeurIPS 2026 Smart Buildings)."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np




class V2ScheduleOccupancyPolicy:
    """Standalone physics base controller (NumPy-only, subclassed by v3 and v4)."""

    name: str = "v2_schedule_occ"

    WAKE_DEADBAND_OCCUPIED_K: float = 0.10
    WAKE_DEADBAND_UNOCCUPIED_K: float = 0.30
    HOLIDAY_EMPTY_STEPS: int = 8       # 40 min in comfort_mode_now with 0 occupants -> holiday
    PRECONDITION_RAMP_STEPS: int = 10  # 50 min ramp during 05:00-06:00 comfort_mode_soon
    UNOCCUPIED_COOL_RELAX_K: float = 2.5
    WATER_RESET_FULL_K: float = 4.0

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        kp: float = 0.5,
        ki: float = 0.02,
        kd: float = 0.1,
        integral_limit: float = 10.0,
        zone_damper_full_k: float = 2.0,
        reheat_full_k: float = 2.0,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        # Temperature windows in Kelvin: (heating_setpoint_k, cooling_setpoint_k)
        self.comfort_temp_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_temp_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        # Action space: cont (3K + 2 + 2V,) float32 in [-1, 1], disc (K + 1,) int32 in {0, 1}
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        self.obs_norm_meta = building_meta_data.get("observation_normalization_metadata", {})
        self.act_norm_meta = building_meta_data.get("action_normalization_metadata", {})

        zt_norm = self.obs_norm_meta.get("zone_air_temperature_sensor", {"sample_mean": 295.0, "sample_std": 5.0})
        self.zone_temp_mean, self.zone_temp_std = float(zt_norm["sample_mean"]), float(zt_norm["sample_std"])
        oat_norm = self.obs_norm_meta.get("outside_air_temperature_sensor", {"sample_mean": 295.0, "sample_std": 10.0})
        self.oat_mean, self.oat_std = float(oat_norm["sample_mean"]), float(oat_norm["sample_std"])

        self.sa_temp_min_k, self.sa_temp_max_k = self._action_bounds("supply_air_temperature_setpoint", 285.0, 305.0)
        self.static_pa_min, self.static_pa_max = self._action_bounds("supply_air_static_pressure_setpoint", 0.0, 2000.0)
        self.water_temp_min_k, self.water_temp_max_k = self._action_bounds("supply_water_temperature_setpoint", 310.0, 350.0)

        f_map = {name: i for i, name in enumerate(self.field_names)}
        self.hod_sin_idx, self.hod_cos_idx = f_map.get("hod_sin_000"), f_map.get("hod_cos_000")
        self.dow_sin_idx, self.dow_cos_idx = f_map.get("dow_sin_000"), f_map.get("dow_cos_000")
        self.comfort_now_idx = f_map.get("comfort_mode_now")
        self.comfort_soon_idx = f_map.get("comfort_mode_soon")
        self.num_occupants_idx = f_map.get("num_occupants")

        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral_limit = integral_limit
        self.zone_damper_full_k = zone_damper_full_k
        self.reheat_full_k = reheat_full_k

        self._build_ahu_mapping(f_map)
        self.reset()

    def _action_bounds(self, keyword: str, d_min: float, d_max: float) -> tuple[float, float]:
        for key, b in self.act_norm_meta.items():
            if keyword in key:
                return float(b["min_native_value"]), float(b["max_native_value"])
        return d_min, d_max

    def _build_ahu_mapping(self, f_map: Mapping[str, int]) -> None:
        ahu_ids = sorted(
            self.ahu_zone_assignments.keys(),
            key=lambda s: int(m.group(1)) if (m := re.search(r"(\d+)", s)) else 0,
        )
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        self.ahu_controllers: list[dict[str, Any]] = []

        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            z_temp, z_lo, z_hi, d_act, r_act = [], [], [], [], []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav = room.replace("room_", "VAV_")
                t_field = f"{vav}_zone_air_temperature_sensor"
                if t_field not in f_map:
                    continue
                acts = self.zone_action_indices.get(vav, {})
                z_temp.append(f_map[t_field])
                z_lo.append(f_map.get(f"{vav}_zone_air_heating_temperature_setpoint_sensor"))
                z_hi.append(f_map.get(f"{vav}_zone_air_cooling_temperature_setpoint_sensor"))
                d_act.append(acts.get("supply_air_damper_percentage_command"))
                r_act.append(acts.get("reheat_valve_percentage_command"))

            # Gotcha: `ahs_ahu_N_...` leaves OAT in raw Kelvin; standalone `ahu_N_...` is z-scored.
            oat_idx = f_map.get(f"ahs_{ahu_id}_outside_air_temperature_sensor")
            oat_norm = f"{ahu_id}_outside_air_temperature_sensor" in self.obs_norm_meta
            if oat_idx is None:
                oat_idx = f_map.get(f"{ahu_id}_outside_air_temperature_sensor")
                oat_norm = oat_idx is not None and "outside_air_temperature_sensor" in self.obs_norm_meta

            self.ahu_controllers.append({
                "ahu_id": ahu_id,
                "temp_idx": self.temp_indices[i],
                "pressure_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                "recirc_idx": self.recirculation_indices[i] if i < len(self.recirculation_indices) else None,
                "run_discrete_idx": i,
                "oat_idx": oat_idx,
                "oat_is_normalized": oat_norm,
                "zone_temp_idxs": np.asarray(z_temp, dtype=np.intp),
                "zone_lo_idxs": z_lo,
                "zone_hi_idxs": z_hi,
                "damper_act_idxs": d_act,
                "reheat_act_idxs": r_act,
            })

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1

    def reset(self) -> None:
        self.ahu_state = {
            i: {
                "integral": 0.0, "cool_integral": 0.0, "heat_integral": 0.0,
                "prev_error": 0.0, "prev_max_temp": None, "prev_min_temp": None, "running": False,
            }
            for i in range(self.n_ahu)
        }
        self._zero_occ_level = 0.0
        self._comfort_empty_steps = 0
        self._soon_steps = 0
        self._step_idx = 0

    def _denorm_zone_temps(self, obs: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        return obs[idxs].astype(np.float64) * self.zone_temp_std + self.zone_temp_mean

    def _read_oat_kelvin(self, obs: np.ndarray, ctrl: Mapping[str, Any]) -> float | None:
        idx = ctrl["oat_idx"]
        if idx is None or not np.isfinite(val := float(obs[idx])):
            return None
        return val * self.oat_std + self.oat_mean if (ctrl["oat_is_normalized"] or val < 150.0) else val

    def _active_schedule_state(self, obs: np.ndarray) -> tuple[float, float, bool, bool, bool]:
        """Returns `(low_k, high_k, is_occupied, comfort_now, comfort_soon)`."""
        if self.comfort_now_idx is not None:
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            h_ang = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx])) % (2.0 * np.pi)
            d_ang = float(np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx])) % (2.0 * np.pi)
            hour, day = int(24.0 * h_ang / (2.0 * np.pi)), int(7.0 * d_ang / (2.0 * np.pi))
            comfort_now = (day < 5) and (self.morning_start_hour <= hour < self.evening_start_hour)

        comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else False

        if self.num_occupants_idx is None:
            is_occupied = comfort_now
        else:
            occ_val = float(obs[self.num_occupants_idx])
            if (not comfort_now and occ_val < self._zero_occ_level) or (self._step_idx == 0 and occ_val <= 0.0):
                self._zero_occ_level = min(self._zero_occ_level, occ_val)
            is_occupied = occ_val > self._zero_occ_level + 1e-4

        c_low, c_high = self.comfort_temp_window
        e_low, e_high = self.eco_temp_window
        unocc_high = max(e_high, c_high + self.UNOCCUPIED_COOL_RELAX_K)

        if comfort_now:
            self._soon_steps = 0
            if is_occupied:
                self._comfort_empty_steps = 0
                return c_low, c_high, True, True, comfort_soon
            self._comfort_empty_steps += 1
            if self._comfort_empty_steps <= self.HOLIDAY_EMPTY_STEPS:
                return c_low, c_high, False, True, comfort_soon
            return e_low, unocc_high, False, True, False

        self._comfort_empty_steps = 0
        if is_occupied:
            self._soon_steps = 0
            return e_low, e_high, True, False, comfort_soon
        if comfort_soon:
            self._soon_steps += 1
            alpha = min(1.0, self._soon_steps / float(self.PRECONDITION_RAMP_STEPS))
            return e_low + alpha * (c_low - e_low), e_high + alpha * (c_high - e_high), False, False, True

        self._soon_steps = 0
        return e_low, unocc_high, False, False, False

    def _zone_bounds_arrays(
        self, obs: np.ndarray, ctrl: Mapping[str, Any],
        sched_low: float, sched_high: float, comfort_now: bool, is_occupied: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-zone `(lo, hi)` in K, guarding against the 1-step VAV setpoint sensor lag."""
        n_z = len(ctrl["zone_temp_idxs"])
        lo_arr = np.full(n_z, sched_low, dtype=np.float64)
        hi_arr = np.full(n_z, sched_high, dtype=np.float64)
        if comfort_now and is_occupied and self._step_idx > 0:
            for j, (lo_i, hi_i) in enumerate(zip(ctrl["zone_lo_idxs"], ctrl["zone_hi_idxs"])):
                if lo_i is not None and hi_i is not None:
                    lo_v, hi_v = float(obs[lo_i]), float(obs[hi_i])
                    if np.isfinite(lo_v) and np.isfinite(hi_v) and hi_v > lo_v:
                        if abs(lo_v - sched_low) < 2.0 and abs(hi_v - sched_high) < 2.0:
                            lo_arr[j], hi_arr[j] = lo_v, hi_v
        return lo_arr, hi_arr

    @staticmethod
    def _deadband_error(temp_k: float, low_k: float, high_k: float) -> float:
        return (low_k - temp_k) if temp_k < low_k else ((high_k - temp_k) if temp_k > high_k else 0.0)

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        """Per-AHU zone + plant step. Returns `(any_reheat, max_shortfall_k, heating_effort)`."""
        any_reheat, max_short = False, 0.0
        for j in range(z_temps.size):
            z_err = self._deadband_error(float(z_temps[j]), float(lo_arr[j]), float(hi_arr[j]))
            if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                cont[d_idx] = np.float32(2.0 * min(1.0, abs(z_err) / self.zone_damper_full_k) - 1.0)
            if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                if z_err > 0.0:
                    cont[r_idx] = np.float32(2.0 * min(1.0, z_err / self.reheat_full_k) - 1.0)
                    any_reheat, max_short = True, max(max_short, z_err)
                else:
                    cont[r_idx] = np.float32(-1.0)

        avg_temp, avg_lo, avg_hi = float(np.mean(z_temps)), float(np.mean(lo_arr)), float(np.mean(hi_arr))
        error = self._deadband_error(avg_temp, avg_lo, avg_hi)
        max_exc = float(np.max(np.maximum(0.0, np.maximum(lo_arr - z_temps, z_temps - hi_arr))))

        state = self.ahu_state[i]
        if abs(error) <= (0.0 if state["running"] else wake_db) and max_exc <= wake_db:
            state["integral"] *= 0.5
            state["prev_error"] = 0.0
            state["running"] = False
            return any_reheat, max_short, None

        state["running"] = True
        state["integral"] = float(np.clip(state["integral"] + error, -self.integral_limit, self.integral_limit))
        u = float(np.clip(self.kp * error + self.ki * state["integral"] + self.kd * (error - state["prev_error"]), -1.0, 1.0))
        state["prev_error"] = error

        cont[ctrl["temp_idx"]] = np.float32(u)
        if ctrl["pressure_idx"] is not None:
            cont[ctrl["pressure_idx"]] = np.float32(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))
        disc[ctrl["run_discrete_idx"]] = np.int32(1)

        if u < 0.0 and ctrl["recirc_idx"] is not None and oat_k is not None and oat_k < avg_temp:
            p_pa = max(200.0, (float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0)) + 1.0) * 0.5 * self.static_pa_max)
            if (avg_temp - oat_k) > p_pa * 0.00322:
                target_k = max(avg_lo, self.sa_temp_min_k + (u + 1.0) * 0.5 * (self.sa_temp_max_k - self.sa_temp_min_k))
                if avg_temp > target_k:
                    recirc = float(np.clip(1.0 - (avg_temp - target_k) / (avg_temp - oat_k), 0.0, 1.0))
                    cont[ctrl["recirc_idx"]] = np.float32(2.0 * recirc - 1.0)

        return any_reheat, max_short, max(0.0, u)

    def _water_temp_fraction(
        self, max_shortfall_k: float, heating_efforts: list[float], min_oat_k: float | None,
    ) -> float:
        demand = max_shortfall_k / self.WATER_RESET_FULL_K
        sat = float(np.quantile(heating_efforts, 0.25)) if heating_efforts else 0.0
        return float(np.clip(max(0.25, demand, sat), 0.0, 1.0))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        sched_low, sched_high, is_occupied, comfort_now, comfort_soon = self._active_schedule_state(obs)
        wake_db = self.WAKE_DEADBAND_OCCUPIED_K if (is_occupied or comfort_soon) else self.WAKE_DEADBAND_UNOCCUPIED_K

        # Gotcha: 0.0 in [-1, 1] is 50% open; explicitly initialize to -1.0 (off/closed) and recirc +1.0.
        cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
        disc = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            cont[idx] = 1.0

        any_reheat, max_shortfall_k = False, 0.0
        heating_efforts: list[float] = []
        observed_oats: list[float] = []

        for i, ctrl in enumerate(self.ahu_controllers):
            z_idxs = ctrl["zone_temp_idxs"]
            if z_idxs.size == 0:
                continue
            z_temps = self._denorm_zone_temps(obs, z_idxs)
            lo_arr, hi_arr = self._zone_bounds_arrays(obs, ctrl, sched_low, sched_high, comfort_now, is_occupied)
            oat_k = self._read_oat_kelvin(obs, ctrl)
            if oat_k is not None:
                observed_oats.append(oat_k)

            z_reh, z_short, h_eff = self._step_ahu(
                obs, cont, disc, i, ctrl, z_temps, lo_arr, hi_arr, oat_k, wake_db, is_occupied
            )
            any_reheat = any_reheat or z_reh
            if z_short > max_shortfall_k:
                max_shortfall_k = z_short
            if h_eff is not None:
                heating_efforts.append(h_eff)

        if any_reheat:
            w_frac = self._water_temp_fraction(
                max_shortfall_k, heating_efforts, min(observed_oats) if observed_oats else None
            )
            if self.water_temp_idx is not None:
                cont[self.water_temp_idx] = np.float32(2.0 * w_frac - 1.0)
            # Reheat water flow scales with sqrt(dP); hold full pump head (+1.0) whenever reheating.
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = np.float32(1.0)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = np.int32(1)

        self._step_idx += 1
        return {"continuous_action": cont, "discrete_action": disc}


MIN_RUNNING_STATIC_PA = 200.0
ECON_BREAKEVEN_K_PER_PA = 0.00322  # COP / (eta_fan * rho_air * cp_air) [K/Pa]


class V3AntiOscillationPolicy(V2ScheduleOccupancyPolicy):
    """Implicit-step stable cooling controller with exact free-cooling economizer."""

    name: str = "v3_anti_osc"

    COOL_KP_SA: float = 2.5
    COOL_KI_SA: float = 0.20
    COOL_KD_SA: float = 1.0
    COOL_INTEGRAL_MAX: float = 20.0
    COOL_DAMPER_FULL_K: float = 1.5
    HEAT_DAMPER_FULL_K: float = 2.0
    REHEAT_FULL_K: float = 1.5
    WATER_RESET_FULL_K: float = 3.0

    @staticmethod
    def _to_norm(native_val: float, low_nat: float, high_nat: float) -> float:
        if high_nat <= low_nat:
            return -1.0
        return float(np.clip(2.0 * ((native_val - low_nat) / (high_nat - low_nat)) - 1.0, -1.0, 1.0))

    def _economizer_for_target(
        self, oat_k: float | None, inside_k: float, target_sa_k: float, static_pa: float,
    ) -> float:
        # Mix straight to `target_sa_k` (no `max(target, low)` clamp that wastes free cooling).
        if oat_k is None or oat_k >= inside_k or inside_k <= target_sa_k:
            return 1.0
        if (inside_k - oat_k) <= max(static_pa, MIN_RUNNING_STATIC_PA) * ECON_BREAKEVEN_K_PER_PA:
            return 1.0
        recirc = float(np.clip(1.0 - (inside_k - target_sa_k) / (inside_k - oat_k), 0.0, 1.0))
        return 2.0 * recirc - 1.0

    def _compute_heating_ahu(
        self, ctrl: Mapping[str, Any], state: dict[str, Any], max_heat_err: float, min_temp_k: float,
    ) -> tuple[float, float, float]:
        state["heat_integral"] = float(np.clip(state["heat_integral"] + max_heat_err, 0.0, self.integral_limit))
        d_cold = max(0.0, state["prev_min_temp"] - min_temp_k) if state["prev_min_temp"] is not None else 0.0
        effort = float(np.clip(self.kp * max_heat_err + self.ki * state["heat_integral"] + self.kd * d_cold, 0.0, 1.0))
        return 1.0, float(np.clip(2.0 * effort - 1.0, -1.0, 1.0)), effort

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        cool_excess = np.maximum(0.0, z_temps - hi_arr)
        heat_shortfall = np.maximum(0.0, lo_arr - z_temps)
        max_cool_err, max_heat_err = float(np.max(cool_excess)), float(np.max(heat_shortfall))
        curr_max_t, curr_min_t = float(np.max(z_temps)), float(np.min(z_temps))

        state = self.ahu_state[i]
        thresh = 0.0 if state["running"] else wake_db
        needs_cooling, needs_heating = max_cool_err > thresh, max_heat_err > thresh

        # Suppress small boiler firing when hot ambient air already warms the building passively.
        if not needs_cooling and needs_heating and oat_k is not None and oat_k > float(np.min(hi_arr)):
            if not is_occupied or max_heat_err < 0.5:
                needs_heating = False

        any_reheat, max_short = False, 0.0
        for j in range(z_temps.size):
            c_err, h_err = float(cool_excess[j]), float(heat_shortfall[j])
            if c_err > 0.0:
                damper, reheat = min(1.0, 0.10 + 0.90 * (c_err / self.COOL_DAMPER_FULL_K)), 0.0
            elif h_err > 0.0:
                allow_reh = (
                    oat_k is None or oat_k < float(lo_arr[j]) + 2.0
                    or (needs_cooling and is_occupied and h_err > 0.20)
                )
                reheat = min(1.0, h_err / self.REHEAT_FULL_K) if allow_reh else 0.0
                # Gotcha: keep damper at 10% floor on a cold zone when its AHU supplies 285 K cooling air!
                damper = 0.10 if (needs_cooling or not allow_reh) else min(1.0, 0.10 + 0.90 * (h_err / self.HEAT_DAMPER_FULL_K))
            else:
                damper, reheat = 0.10, 0.0

            if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                cont[d_idx] = np.float32(-1.0 if damper <= 0.1001 else (2.0 * damper - 1.0))
            if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                cont[r_idx] = np.float32(2.0 * reheat - 1.0)
                if reheat > 0.0:
                    any_reheat, max_short = True, max(max_short, h_err)

        if not needs_cooling and not needs_heating:
            state["cool_integral"] *= 0.5
            state["heat_integral"] *= 0.5
            state["prev_max_temp"], state["prev_min_temp"], state["running"] = curr_max_t, curr_min_t, False
            return any_reheat, max_short, None

        state["running"] = True
        disc[ctrl["run_discrete_idx"]] = np.int32(1)
        h_eff_out: float | None = None

        if needs_cooling:
            state["heat_integral"] = 0.0
            state["cool_integral"] = float(np.clip(state["cool_integral"] + max_cool_err, 0.0, self.COOL_INTEGRAL_MAX))
            d_hot = max(0.0, curr_max_t - state["prev_max_temp"]) if state["prev_max_temp"] is not None else 0.0
            anchor_k = float(np.min(hi_arr)) - 0.4
            target_sa_k = float(np.clip(
                anchor_k - (self.COOL_KP_SA * max_cool_err + self.COOL_KI_SA * state["cool_integral"] + self.COOL_KD_SA * d_hot),
                self.sa_temp_min_k, anchor_k,
            ))
            cont[ctrl["temp_idx"]] = np.float32(self._to_norm(target_sa_k, self.sa_temp_min_k, self.sa_temp_max_k))

            sa_used = (anchor_k - target_sa_k) / max(1.0, anchor_k - self.sa_temp_min_k)
            if sa_used < 0.65 and max_cool_err < 1.2:
                static_pa, p_cmd = MIN_RUNNING_STATIC_PA, -1.0
            else:
                fan_frac = float(np.clip((max_cool_err - 1.0) / 3.0 + 0.15 * (state["cool_integral"] / self.COOL_INTEGRAL_MAX), 0.0, 1.0))
                static_pa = MIN_RUNNING_STATIC_PA + fan_frac * (self.static_pa_max - MIN_RUNNING_STATIC_PA)
                p_cmd = self._to_norm(static_pa, self.static_pa_min, self.static_pa_max)

            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl["recirc_idx"] is not None:
                cont[ctrl["recirc_idx"]] = np.float32(
                    self._economizer_for_target(oat_k, float(np.mean(z_temps)), target_sa_k, static_pa)
                )
        else:
            state["cool_integral"] = 0.0
            t_cmd, p_cmd, h_eff_out = self._compute_heating_ahu(ctrl, state, max_heat_err, curr_min_t)
            cont[ctrl["temp_idx"]] = np.float32(t_cmd)
            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl["recirc_idx"] is not None:
                cont[ctrl["recirc_idx"]] = np.float32(1.0)

        state["prev_max_temp"], state["prev_min_temp"] = curr_max_t, curr_min_t
        return any_reheat, max_short, h_eff_out


class V4ArcticHeatingPolicy(V3AntiOscillationPolicy):
    """Complete zero-shot physics policy across all 5 climate regimes."""

    name: str = "v4_arctic_heat"

    # At 550 Pa, VAV airflow = 1.05 m^3/s -> C_air = 1265 W/K, right at the 308.15 K
    # coil saturation knee against C_water = 561 W/K; >550 Pa only injects cold OA.
    MAX_HEATING_STATIC_PA: float = 550.0

    def _compute_heating_ahu(
        self, ctrl: Mapping[str, Any], state: dict[str, Any], max_heat_err: float, min_temp_k: float,
    ) -> tuple[float, float, float]:
        state["heat_integral"] = float(np.clip(state["heat_integral"] + max_heat_err, 0.0, self.integral_limit))
        d_cold = max(0.0, state["prev_min_temp"] - min_temp_k) if state["prev_min_temp"] is not None else 0.0

        if max_heat_err <= 1.5:
            p_cmd = -1.0
        else:
            frac = float(np.clip(
                (max_heat_err - 1.5) / 2.5 + 0.15 * (state["heat_integral"] / self.integral_limit) + 0.2 * d_cold,
                0.0, 1.0,
            ))
            target_pa = MIN_RUNNING_STATIC_PA + frac * (self.MAX_HEATING_STATIC_PA - MIN_RUNNING_STATIC_PA)
            p_cmd = self._to_norm(target_pa, self.static_pa_min, self.static_pa_max)

        return 1.0, p_cmd, float(np.clip(max_heat_err / 2.5, 0.0, 1.0))

    def _water_temp_fraction(
        self, max_shortfall_k: float, heating_efforts: list[float], min_oat_k: float | None,
    ) -> float:
        # Standing tank loss diff (350 K vs 330 K) is <130 W; run hot in sub-zero weather.
        demand = max_shortfall_k / 2.5
        ambient = float(np.clip((283.15 - min_oat_k) / 20.0, 0.0, 1.0)) if min_oat_k is not None else 0.5
        max_eff = max(heating_efforts) if heating_efforts else 0.0
        return float(np.clip(max(0.25, demand, ambient, max_eff), 0.0, 1.0))


class PhysicsExpertPolicy(V4ArcticHeatingPolicy):
    """Alias subclass whose `.name` matches the `physics_expert` registry key."""

    name: str = "physics_expert"


class V5AntiSawtoothPolicy(V4ArcticHeatingPolicy):
    """Zero-shot physics controller stable across both small/large zones and all 5 climates."""

    name: str = "v5_anti_sawtooth"

    # Per-zone reheat & dual-max damper parameters (Kelvin and Kelvin/step)
    REHEAT_FULL_K: float = 2.5
    HEAT_ZONE_KD: float = 0.60
    HEAT_DAMPER_DEADBAND_K: float = 0.80
    HEAT_DAMPER_SPAN_K: float = 2.20
    COLD_COOL_DAMPER_FULL_K: float = 3.50
    COLD_COOL_ZONE_KD: float = 0.60

    def reset(self) -> None:
        super().reset()
        for st in self.ahu_state.values():
            st["prev_zone_temps"] = None
        self._zone_shortfalls: list[float] = []
        self._shortfall_step: int = -1

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        # z_temps, lo_arr, hi_arr: (n_zones,) float64 in Kelvin
        if self._shortfall_step != self._step_idx:
            self._zone_shortfalls = []
            self._shortfall_step = self._step_idx

        cool_excess = np.maximum(0.0, z_temps - hi_arr)
        heat_shortfall = np.maximum(0.0, lo_arr - z_temps)
        self._zone_shortfalls.extend(heat_shortfall.tolist())

        max_cool_err, max_heat_err = float(np.max(cool_excess)), float(np.max(heat_shortfall))
        curr_max_t, curr_min_t = float(np.max(z_temps)), float(np.min(z_temps))
        avg_temp, avg_lo, avg_hi = float(np.mean(z_temps)), float(np.mean(lo_arr)), float(np.mean(hi_arr))

        state = self.ahu_state[i]
        prev_z: np.ndarray | None = state.get("prev_zone_temps")
        dz = (z_temps - prev_z) if (prev_z is not None and prev_z.shape == z_temps.shape) else np.zeros_like(z_temps)

        thresh = 0.0 if state["running"] else wake_db
        needs_cooling, needs_heating = max_cool_err > thresh, max_heat_err > thresh
        is_cold_ambient = oat_k is not None and oat_k < avg_lo

        # Hot-ambient guard: suppress tiny boiler firing when warm outside air heats passively.
        if not needs_cooling and needs_heating and oat_k is not None and oat_k > float(np.min(hi_arr)):
            if not is_occupied or max_heat_err < 0.5:
                needs_heating = False

        # Symmetric cold-ambient guard: avoid starting an idle AHU (30% cold OA) for a minor warm blip;
        # envelope conduction cools a slightly warm room passively without chilling its neighbors.
        if not needs_heating and needs_cooling and is_cold_ambient:
            passive_tol = 1.2 if (oat_k is not None and oat_k < 273.15) else 0.6
            if (not is_occupied and max_cool_err < 2.0) or max_cool_err < passive_tol:
                needs_cooling = False

        # Mixed-load AHU arbitration: in cold weather (oat < lo), even "heating mode" (70% recirc,
        # 30% cold OA) supplies <293 K mixed air that cools any warm zone whose reheat is shut.
        # Flipping the whole AHU to 285 K / 2000 Pa cooling for 1 overshot small room freezes the rest.
        if needs_cooling and needs_heating:
            if is_cold_ambient and float(np.sum(heat_shortfall)) >= 0.5 * float(np.sum(cool_excess)):
                ahu_cooling = False
            else:
                ahu_cooling = True
        else:
            ahu_cooling = needs_cooling

        any_reheat, max_short = False, 0.0
        for j in range(z_temps.size):
            c_err, h_err, dz_j = float(cool_excess[j]), float(heat_shortfall[j]), float(dz[j])
            if c_err > 0.0:
                reheat = 0.0
                if is_cold_ambient:
                    # Dampen damper opening in cold weather so small rooms (~85 kJ/K) do not get
                    # 8+ air changes per 5-min step of cold mixed air and crash below 289 K.
                    c_ctrl = max(0.0, c_err - self.COLD_COOL_ZONE_KD * max(0.0, -dz_j))
                    damper = 0.10 if not ahu_cooling else min(1.0, 0.10 + 0.90 * (c_ctrl / self.COLD_COOL_DAMPER_FULL_K))
                else:
                    damper = min(1.0, 0.10 + 0.90 * (c_err / self.COOL_DAMPER_FULL_K))
            elif h_err > 0.0:
                allow_reh = (
                    oat_k is None or oat_k < float(lo_arr[j]) + 2.0
                    or (ahu_cooling and is_occupied and h_err > 0.20)
                )
                # Derivative brake on zone temp rise stops explicit `input_q` coil heat before overshoot.
                h_ctrl = max(0.0, h_err - self.HEAT_ZONE_KD * max(0.0, dz_j))
                reheat = min(1.0, h_ctrl / self.REHEAT_FULL_K) if allow_reh else 0.0
                # ASHRAE G36 dual-max: hold 10% damper floor (308.15 K discharge cap limits heat <= ~1.1 kW)
                # for small shortfalls; open airflow only when deep heating load exceeds minimum-flow capacity.
                if ahu_cooling or not allow_reh or h_ctrl <= self.HEAT_DAMPER_DEADBAND_K:
                    damper = 0.10
                else:
                    damper = min(1.0, 0.10 + 0.90 * ((h_ctrl - self.HEAT_DAMPER_DEADBAND_K) / self.HEAT_DAMPER_SPAN_K))
            else:
                damper, reheat = 0.10, 0.0

            if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                cont[d_idx] = np.float32(-1.0 if damper <= 0.1001 else (2.0 * damper - 1.0))
            if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                cont[r_idx] = np.float32(2.0 * reheat - 1.0)
                if reheat > 0.0:
                    any_reheat, max_short = True, max(max_short, h_ctrl)

        state["prev_zone_temps"] = z_temps.copy()

        if not needs_cooling and not needs_heating:
            state["cool_integral"] *= 0.5
            state["heat_integral"] *= 0.5
            state["prev_max_temp"], state["prev_min_temp"], state["running"] = curr_max_t, curr_min_t, False
            return any_reheat, max_short, None

        state["running"] = True
        disc[ctrl["run_discrete_idx"]] = np.int32(1)
        h_eff_out: float | None = None

        if ahu_cooling:
            state["heat_integral"] = 0.0
            if is_cold_ambient and avg_temp <= avg_hi:
                # Local warm-zone trim in cold weather: keep fan at 200 Pa floor and temper SA >= lo - 1.5 K.
                state["cool_integral"] *= 0.5
                sa_floor_k = max(self.sa_temp_min_k, avg_lo - 1.5)
                anchor_k = float(np.min(hi_arr)) - 0.4
                target_sa_k = float(np.clip(anchor_k - 1.5 * max_cool_err, sa_floor_k, anchor_k))
                static_pa, p_cmd = MIN_RUNNING_STATIC_PA, -1.0
            else:
                state["cool_integral"] = float(np.clip(state["cool_integral"] + max_cool_err, 0.0, self.COOL_INTEGRAL_MAX))
                d_hot = max(0.0, curr_max_t - state["prev_max_temp"]) if state["prev_max_temp"] is not None else 0.0
                anchor_k = float(np.min(hi_arr)) - 0.4
                target_sa_k = float(np.clip(
                    anchor_k - (self.COOL_KP_SA * max_cool_err + self.COOL_KI_SA * state["cool_integral"] + self.COOL_KD_SA * d_hot),
                    self.sa_temp_min_k, anchor_k,
                ))
                sa_used = (anchor_k - target_sa_k) / max(1.0, anchor_k - self.sa_temp_min_k)
                if sa_used < 0.65 and max_cool_err < 1.2:
                    static_pa, p_cmd = MIN_RUNNING_STATIC_PA, -1.0
                else:
                    fan_frac = float(np.clip((max_cool_err - 1.0) / 3.0 + 0.15 * (state["cool_integral"] / self.COOL_INTEGRAL_MAX), 0.0, 1.0))
                    static_pa = MIN_RUNNING_STATIC_PA + fan_frac * (self.static_pa_max - MIN_RUNNING_STATIC_PA)
                    p_cmd = self._to_norm(static_pa, self.static_pa_min, self.static_pa_max)

            cont[ctrl["temp_idx"]] = np.float32(self._to_norm(target_sa_k, self.sa_temp_min_k, self.sa_temp_max_k))
            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl["recirc_idx"] is not None:
                cont[ctrl["recirc_idx"]] = np.float32(
                    self._economizer_for_target(oat_k, avg_temp, target_sa_k, static_pa)
                )
        else:
            state["cool_integral"] = 0.0
            t_cmd, p_cmd, h_eff_out = self._compute_heating_ahu(ctrl, state, max_heat_err, curr_min_t)
            cont[ctrl["temp_idx"]] = np.float32(t_cmd)
            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl["recirc_idx"] is not None:
                cont[ctrl["recirc_idx"]] = np.float32(1.0)

        state["prev_max_temp"], state["prev_min_temp"] = curr_max_t, curr_min_t
        return any_reheat, max_short, h_eff_out

    def _water_temp_fraction(
        self, max_shortfall_k: float, heating_efforts: list[float], min_oat_k: float | None,
    ) -> float:
        # Outlier-resistant reset: a single 23 m^2 room must not drive the building boiler to 350 K
        # in mild weather, while sub-zero weather (`oat < 275.15 K`) still gets full hot water.
        if self._zone_shortfalls:
            arr = np.asarray(self._zone_shortfalls, dtype=np.float64)
            demand = max(float(np.mean(arr)) / 2.5, float(np.quantile(arr, 0.90)) / 3.5)
        else:
            demand = max_shortfall_k / 4.0
        ambient = float(np.clip((275.15 - min_oat_k) / 22.0, 0.0, 1.0)) if min_oat_k is not None else 0.4
        med_eff = float(np.median(heating_efforts)) if heating_efforts else 0.0
        return float(np.clip(max(0.20, demand, ambient, med_eff), 0.0, 1.0))


class V6PulseAndCoastPolicy(V5AntiSawtoothPolicy):
    """Final zero-shot physics expert policy before Online SysID / ML / RL stages."""

    name: str = "v6_pulse_and_coast"

    # Asymmetric occupied inner-band margins [K] strictly inside [c_low, c_high]
    OCC_HEAT_MARGIN_K: float = 0.22       # 294.22 K: hugs lower edge to minimize gas & carbon
    OCC_COOL_PEAK_MARGIN_K: float = 0.45  # 296.55 K during 12:00-19:00 peak 20c/kWh
    OCC_COOL_OFFPEAK_MARGIN_K: float = 0.55
    OCC_COOL_ECON_MARGIN_K: float = 0.60  # 296.40 K in mild 5..21 C free-cooling weather

    # Pulse-and-Coast AHU hysteresis margins [K] inside [lo_arr, hi_arr]
    OCC_WAKE_HEAT_K: float = 0.12         # Wake heating at 294.12 K
    OCC_COAST_HEAT_K: float = 0.42        # Coast (shut AHU off) once all zones >= 294.42 K
    OCC_WAKE_COOL_K: float = 0.20         # Wake cooling at 296.80 K
    OCC_COAST_COOL_K: float = 0.50        # Coast (shut AHU off) once all zones <= 296.50 K
    UNOCC_ARCTIC_SETBACK_K: float = 0.50  # 288.5 K floor + wide night coast hysteresis
    PRECONDITION_RAMP_STEPS: int = 3      # Reach pre-conditioning target by 05:15 (off-peak 16c/kWh)

    # Per-zone PI-D trim (stagnation-gated on heating so small rooms never wind up)
    ZONE_COOL_KI: float = 0.08
    ZONE_HEAT_KI: float = 0.06
    ZONE_INT_MAX: float = 3.5
    WARM_COOL_ZONE_KD: float = 0.35

    def reset(self) -> None:
        super().reset()
        for st in self.ahu_state.values():
            st["z_cool_int"] = None
            st["z_heat_int"] = None

    def _current_hour(self, obs: np.ndarray) -> int:
        if self.hod_sin_idx is None or self.hod_cos_idx is None:
            return 12
        ang = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx])) % (2.0 * np.pi)
        return int(24.0 * ang / (2.0 * np.pi))

    def _active_schedule_state(self, obs: np.ndarray) -> tuple[float, float, bool, bool, bool]:
        """Fast 15-min off-peak pre-conditioning ramp + night pulse-and-coast setback."""
        low_k, high_k, is_occupied, comfort_now, comfort_soon = super()._active_schedule_state(obs)
        c_low, c_high = self.comfort_temp_window
        e_low, e_high = self.eco_temp_window

        if comfort_soon and not comfort_now and not is_occupied:
            alpha = min(1.0, self._soon_steps / float(self.PRECONDITION_RAMP_STEPS))
            target_lo = c_low + 0.25
            target_hi = c_high - 0.65
            return (
                e_low + alpha * (target_lo - e_low),
                e_high + alpha * (target_hi - e_high),
                False,
                False,
                True,
            )

        if not comfort_now and not comfort_soon and not is_occupied:
            return e_low - self.UNOCC_ARCTIC_SETBACK_K, high_k, False, False, False

        return low_k, high_k, is_occupied, comfort_now, comfort_soon

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        # z_temps, lo_arr, hi_arr: (n_zones,) float64 in Kelvin (legal comfort/eco bounds)
        if self._shortfall_step != self._step_idx:
            self._zone_shortfalls = []
            self._shortfall_step = self._step_idx

        avg_temp, avg_lo, avg_hi = float(np.mean(z_temps)), float(np.mean(lo_arr)), float(np.mean(hi_arr))
        is_cold_ambient = oat_k is not None and oat_k < avg_lo
        is_winter_cold = oat_k is not None and oat_k < 278.15  # < 5 C: true winter, protect against OA blast
        hour = self._current_hour(obs)
        is_peak_tou = 12 <= hour < 19
        comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else False

        # Compute asymmetric inner control targets [lo_tgt, hi_tgt]
        band_width = np.maximum(0.0, hi_arr - lo_arr)
        if is_occupied and float(np.min(band_width)) >= 2.0:
            lo_tgt = lo_arr + self.OCC_HEAT_MARGIN_K
            if is_winter_cold:
                # Below 5 C outside, do not pull cooling target down toward heating band
                hi_tgt = hi_arr
                wake_hi, coast_hi = hi_arr + 0.10, hi_arr - 0.15
            else:
                if is_cold_ambient:
                    cool_margin = self.OCC_COOL_ECON_MARGIN_K
                elif is_peak_tou:
                    cool_margin = self.OCC_COOL_PEAK_MARGIN_K
                else:
                    cool_margin = self.OCC_COOL_OFFPEAK_MARGIN_K
                hi_tgt = hi_arr - cool_margin
                wake_hi = hi_arr - self.OCC_WAKE_COOL_K
                coast_hi = hi_arr - self.OCC_COAST_COOL_K
            wake_lo = lo_arr + self.OCC_WAKE_HEAT_K
            coast_lo = lo_arr + self.OCC_COAST_HEAT_K
        elif comfort_soon:
            extra_precool = 0.35 if (oat_k is not None and oat_k > avg_hi - 2.0) else 0.0
            lo_tgt = lo_arr
            hi_tgt = hi_arr - extra_precool
            wake_lo, wake_hi = lo_tgt - 0.10, hi_tgt + 0.10
            coast_lo, coast_hi = lo_tgt + 0.20, hi_tgt - 0.20
        else:
            # Unoccupied night: wide 0.9 K pulse-and-coast window so AHUs shut completely off
            lo_tgt, hi_tgt = lo_arr + 0.40, hi_arr
            wake_lo, wake_hi = lo_arr - wake_db, hi_arr + wake_db
            coast_lo, coast_hi = lo_arr + 0.60, hi_arr - 0.40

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

        # Pulse-and-Coast AHU hysteresis
        if state["running"]:
            needs_cooling = bool(np.any(z_temps > coast_hi))
            needs_heating = bool(np.any(z_temps < coast_lo))
        else:
            needs_cooling = bool(np.any(z_temps > wake_hi))
            needs_heating = bool(np.any(z_temps < wake_lo))

        # Hot-ambient passive warming guard
        if not needs_cooling and needs_heating and oat_k is not None and oat_k > float(np.min(hi_arr)):
            if not is_occupied or float(np.max(lo_arr - z_temps)) < 0.25:
                needs_heating = False

        # Winter (<5 C) passive cooling guard: never pull freezing OA into 10 zones for a small warm blip
        if not needs_heating and needs_cooling and is_winter_cold:
            raw_over_hi = float(np.max(z_temps - hi_arr))
            passive_tol = 1.2 if (oat_k is not None and oat_k < 273.15) else 0.7
            if (not is_occupied and raw_over_hi < 2.0) or raw_over_hi < passive_tol:
                needs_cooling = False

        # Mixed-load AHU arbitration
        if needs_cooling and needs_heating:
            if is_cold_ambient and float(np.sum(heat_shortfall)) >= 0.45 * float(np.sum(cool_excess)):
                ahu_cooling = False
            else:
                ahu_cooling = True
        else:
            ahu_cooling = needs_cooling

        any_reheat, max_short = False, 0.0
        active_int = is_occupied or comfort_soon

        for j in range(z_temps.size):
            c_err, h_err, dz_j = float(cool_excess[j]), float(heat_shortfall[j]), float(dz[j])
            if c_err > 0.0:
                z_h_int[j] = 0.0
                if active_int and not is_winter_cold:
                    z_c_int[j] = min(self.ZONE_INT_MAX, z_c_int[j] + c_err)
                reheat = 0.0
                if is_cold_ambient:
                    c_ctrl = max(0.0, c_err + self.ZONE_COOL_KI * z_c_int[j] - self.COLD_COOL_ZONE_KD * max(0.0, -dz_j))
                    if ahu_cooling:
                        damper = min(1.0, 0.10 + 0.90 * (c_ctrl / self.COLD_COOL_DAMPER_FULL_K))
                    else:
                        # Free core-heat recycling: gently vent warm core room (<0.30 damper) into return air
                        damper = min(0.30, 0.10 + 0.20 * (c_ctrl / 2.5)) if state["running"] else 0.10
                else:
                    c_ctrl = max(0.0, c_err + self.ZONE_COOL_KI * z_c_int[j] - self.WARM_COOL_ZONE_KD * max(0.0, -dz_j))
                    damper = min(1.0, 0.10 + 0.90 * (c_ctrl / self.COOL_DAMPER_FULL_K))
            elif h_err > 0.0:
                z_c_int[j] = 0.0
                # Stagnation-gated heating integral: boosts stubborn cold perimeter rooms (`dz_j <= 0.15`),
                # immediately clears (`0.0`) on fast-warming small rooms (`dz_j > 0.30`) so they never overshoot!
                if dz_j > 0.30:
                    z_h_int[j] = 0.0
                elif active_int and float(lo_arr[j] - z_temps[j]) > 0.0 and dz_j <= 0.15:
                    z_h_int[j] = min(self.ZONE_INT_MAX, z_h_int[j] + float(lo_arr[j] - z_temps[j]))
                allow_reh = (
                    oat_k is None or oat_k < float(lo_arr[j]) + 2.0
                    or (ahu_cooling and is_occupied and float(lo_arr[j] - z_temps[j]) > 0.05)
                )
                h_ctrl = max(0.0, h_err + self.ZONE_HEAT_KI * z_h_int[j] - self.HEAT_ZONE_KD * max(0.0, dz_j))
                reheat = min(1.0, h_ctrl / self.REHEAT_FULL_K) if allow_reh else 0.0
                if ahu_cooling or not allow_reh or h_ctrl <= self.HEAT_DAMPER_DEADBAND_K:
                    damper = 0.10
                else:
                    damper = min(1.0, 0.10 + 0.90 * ((h_ctrl - self.HEAT_DAMPER_DEADBAND_K) / self.HEAT_DAMPER_SPAN_K))
            else:
                z_c_int[j] *= 0.85
                z_h_int[j] *= 0.80
                damper, reheat = 0.10, 0.0

            if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                cont[d_idx] = np.float32(-1.0 if damper <= 0.1001 else (2.0 * damper - 1.0))
            if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                eff_reheat = reheat if (needs_cooling or needs_heating) else 0.0
                cont[r_idx] = np.float32(2.0 * eff_reheat - 1.0)
                if eff_reheat > 0.0:
                    any_reheat, max_short = True, max(max_short, h_err)

        state["prev_zone_temps"] = z_temps.copy()
        state["z_cool_int"] = z_c_int
        state["z_heat_int"] = z_h_int

        if not needs_cooling and not needs_heating:
            state["cool_integral"] *= 0.85
            state["heat_integral"] *= 0.85
            state["prev_max_temp"], state["prev_min_temp"], state["running"] = curr_max_t, curr_min_t, False
            return False, 0.0, None

        state["running"] = True
        disc[ctrl["run_discrete_idx"]] = np.int32(1)
        h_eff_out: float | None = None

        if ahu_cooling:
            state["heat_integral"] = 0.0
            # Gotcha: in cold ambient (`oat < 12 C`), outside air already has huge cooling dT;
            # NEVER jump to the 2000 Pa desert fan curve even if avg_temp > avg_hi!
            if (oat_k is not None and oat_k < 285.15) or (is_cold_ambient and avg_temp <= avg_hi):
                state["cool_integral"] *= 0.7
                sa_floor_k = max(self.sa_temp_min_k, avg_lo - 1.5)
                anchor_k = float(np.min(hi_tgt)) - 0.3
                target_sa_k = float(np.clip(anchor_k - 1.5 * max_cool_err, sa_floor_k, anchor_k))
                static_pa, p_cmd = MIN_RUNNING_STATIC_PA, -1.0
            else:
                state["cool_integral"] = float(np.clip(state["cool_integral"] + max_cool_err, 0.0, self.COOL_INTEGRAL_MAX))
                d_hot = max(0.0, curr_max_t - state["prev_max_temp"]) if state["prev_max_temp"] is not None else 0.0
                anchor_k = float(np.min(hi_tgt)) - 0.3
                target_sa_k = float(np.clip(
                    anchor_k - (self.COOL_KP_SA * max_cool_err + self.COOL_KI_SA * state["cool_integral"] + self.COOL_KD_SA * d_hot),
                    self.sa_temp_min_k, anchor_k,
                ))
                if max_cool_err < 0.85 and state["cool_integral"] < 8.0:
                    static_pa, p_cmd = MIN_RUNNING_STATIC_PA, -1.0
                else:
                    fan_frac = float(np.clip((max_cool_err - 0.75) / 3.5 + 0.12 * (state["cool_integral"] / self.COOL_INTEGRAL_MAX), 0.0, 0.85))
                    static_pa = MIN_RUNNING_STATIC_PA + fan_frac * (self.static_pa_max - MIN_RUNNING_STATIC_PA)
                    p_cmd = self._to_norm(static_pa, self.static_pa_min, self.static_pa_max)

            cont[ctrl["temp_idx"]] = np.float32(self._to_norm(target_sa_k, self.sa_temp_min_k, self.sa_temp_max_k))
            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl["recirc_idx"] is not None:
                cont[ctrl["recirc_idx"]] = np.float32(
                    self._economizer_for_target(oat_k, avg_temp, target_sa_k, static_pa)
                )
        else:
            state["cool_integral"] = 0.0
            t_cmd, p_cmd, h_eff_out = self._compute_heating_ahu(ctrl, state, max_heat_err, curr_min_t)
            cont[ctrl["temp_idx"]] = np.float32(t_cmd)
            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl["recirc_idx"] is not None:
                cont[ctrl["recirc_idx"]] = np.float32(1.0)

        state["prev_max_temp"], state["prev_min_temp"] = curr_max_t, curr_min_t
        return any_reheat, max_short, h_eff_out



MyMethodV6Policy = V6PulseAndCoastPolicy

"""v2 Policy: V2ScheduleOccupancyPolicy.

v2 change vs `v1_smart_pid`: replaces weekday/hour schedule reconstruction with
live `comfort_mode_now`, `comfort_mode_soon` (off-peak 16c/kWh pre-conditioning
ramp), and `num_occupants` (US holiday & unoccupied night setback), plus wake hysteresis.
"""

from __future__ import annotations

import re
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

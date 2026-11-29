"""v3 Policy: V3AntiOscillationPolicy.

v3 change vs `v2_schedule_occ`: eliminates 2-hour cooling/heating limit-cycle
oscillations in warm climates (`singapore`, `phoenix`, `atlanta`) via in-band
supply-air anchoring (`high - 0.4 K`), derivative-on-temperature, 200 Pa fan floor
priority, exact `target_sa_k` economizer mixing, and mixed-load min-damper protection.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.policies.v2_schedule_occ import V2ScheduleOccupancyPolicy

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

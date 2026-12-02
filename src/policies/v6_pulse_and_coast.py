"""v6 Policy: V6PulseAndCoastPolicy.

v6 change vs `v5_anti_sawtooth` (Stage 2 of `.agent/plan.md`, final rule-based layer):
1. Asymmetric inner-band comfort-edge targeting (`lo + 0.22 K` in heating to save gas/carbon;
   `hi - 0.45..0.60 K` in cooling by TOU/economizer regime) with anti-windup per-zone integral
   trim + cooling derivative damping to eliminate steady-state droop outside `[294, 297] K`.
2. Pulse-and-Coast AHU hysteresis strictly inside `[294, 297] K` (wake before crossing edge,
   shut AHU off once all zones reach safe inner band -> 0 W fan/chiller & 0% toxic OA).
3. Fast off-peak pre-conditioning (`05:00-06:00`, 16c/kWh) + wider night pulse-coast band
   + strict cold-weather (`oat < 285 K`) 200 Pa cooling fan cap.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA
from src.policies.v5_anti_sawtooth import V5AntiSawtoothPolicy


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

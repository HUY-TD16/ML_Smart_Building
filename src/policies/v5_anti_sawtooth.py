"""v5 Policy: V5AntiSawtoothPolicy.

v5 change vs `v4_arctic_heat`: eliminates the 20-minute (284 K <-> 302 K) small-zone
reheat-to-economizer sawtooth oscillation in winter/shoulder climates (`fairbanks_8`,
`denver_3`, `atlanta_1`, `phoenix_1`) via ASHRAE-G36 dual-max heating damper staging,
per-zone temperature-derivative braking, cold-ambient AHU mode arbitration, and
outlier-resistant hot-water temperature reset, while keeping hot-climate (`oat >= lo`)
cooling identical to `v4_arctic_heat`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA
from src.policies.v4_arctic_heat import V4ArcticHeatingPolicy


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

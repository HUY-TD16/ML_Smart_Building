"""Plan V1 — Stage 1.3: Fine 0.5 K AHU Solver, Continuous P_exact & OAT/F32 Boiler.

Upgrades ``V1_2OnlineARXPolicy`` with the exact V2/V8b solver and plant control:
- ``_solve_ahu_once``: fine 0.5 K SAT grid (``FINE_SETPOINTS``), ``EXTRA_RECIRCS``,
  continuous exact fan pressure ``P_exact``, and quadratic comfort penalty
  (``COMFORT_QUAD_COEFF = 2.0``).
- Climate/demand-adaptive hot water loop (``_water_observation``, ``WATER_*``).
- Upward float32 pump/valve encoding (``_norm_limits``, ``_encode_upward_f32``,
  ``PUMP_PRESSURE_MULT = 1.001``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v1_2_online_arx import V1_2OnlineARXPolicy, _compute_elec_weight


class V1_3FineSolverBoilerPolicy(V1_2OnlineARXPolicy):
    """Stage 1.3 (V8b Foundation): Fine 0.5 K AHU Solver + OAT Boiler + Upward F32 Pump."""

    name: str = "v1_3_fine_solver_boiler"

    COMFORT_QUAD_COEFF: float = 2.0
    FINE_SETPOINTS = np.arange(285.0, 305.01, 0.5)
    EXTRA_RECIRCS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    WATER_FLOOR_K: float = 315.0
    WATER_OAT_BASE_K: float = 336.0
    WATER_OAT_SLOPE: float = 0.8
    WATER_DEMAND_P_BAR: float = 16.0
    WATER_DEMAND_MARGIN_K: float = 2.0
    WATER_BOOST_STEPS: int = 12
    PUMP_PRESSURE_MULT: float = 1.001

    def reset(self) -> None:
        super().reset()
        self.last_valid_water: float | None = None

    def _water_observation(self, obs: np.ndarray) -> float:
        fallback = self.last_valid_water if self.last_valid_water is not None else 335.0
        if self.water_col is None or self.water_col >= obs.size:
            return fallback
        val = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", -1.0)
        if 150.0 < val < 450.0:
            self.last_valid_water = val
            return val
        return fallback

    def _norm_limits(self, key: str, low: float, high: float) -> tuple[float, float, float, float]:
        info = self.act_norm.get(key)
        if info is None:
            info = next((v for k, v in self.act_norm.items() if str(k).endswith(key)), {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        return lo, hi, nlo, nhi

    def _encode(self, key: str, value: Any, low: float, high: float) -> Any:
        lo, hi, nlo, nhi = self._norm_limits(key, low, high)
        val = np.clip(value, lo, hi)
        return nlo + (val - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    def _encode_upward_f32(self, key: str, value: Any, low: float, high: float) -> tuple[Any, Any]:
        lo, hi, nlo, nhi = self._norm_limits(key, low, high)
        desired = np.clip(np.asarray(value, dtype=float), lo, hi)
        enc = np.float32(np.clip(nlo + (desired - lo) * (nhi - nlo) / max(hi - lo, 1e-9), nlo, nhi))
        dec = lo + (enc.astype(float) - nlo) * (hi - lo) / max(nhi - nlo, 1e-9)
        under = dec < desired - 1e-12
        if np.any(under):
            enc_up = np.nextafter(enc, np.float32(nhi))
            enc = np.where(under, enc_up, enc).astype(np.float32)
            dec = lo + (enc.astype(float) - nlo) * (hi - lo) / max(nhi - nlo, 1e-9)
        return enc, np.clip(dec, lo, hi)

    def _solve_ahu_once(
        self,
        group: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        load: np.ndarray,
        mass: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        elec_w: float,
    ) -> dict[str, Any]:
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(np.sum(miss_off + self.COMFORT_QUAD_COEFF * miss_off * miss_off))

        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
        }
        if cost_off <= 0.0:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        dyn_sat = float(np.clip(np.min(high) - 1.5, 285.0, 305.0))
        targets = np.append(self.FINE_SETPOINTS, dyn_sat)
        if outside < back - 0.2:
            s_arr = np.repeat(targets, 2)
            r_arr = np.full_like(s_arr, self.RECIRCULATION_CAP)
            r_arr[1::2] = np.clip((targets - outside) / max(back - outside, 1e-6), 0.0, self.RECIRCULATION_CAP)
            s_arr = np.concatenate((s_arr, np.full(self.EXTRA_RECIRCS.size, 305.0)))
            r_arr = np.concatenate((r_arr, self.EXTRA_RECIRCS))
        else:
            s_arr = targets
            r_arr = np.full_like(s_arr, self.RECIRCULATION_CAP)

        mixed = r_arr * back + (1.0 - r_arr) * outside
        supply = np.minimum(s_arr, mixed)[:, None]
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        span_h = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful_max = water_cap / np.maximum(hot - supply, 0.5)
        g_heat_req = np.where(
            supply > lo + 0.5,
            np.maximum(0.0, nl) / np.maximum(supply - lo, 0.5),
            np.minimum(np.maximum(0.0, nl) / span_h, useful_max),
        )
        g_cool_req = np.where(
            supply < hi - 0.3,
            np.maximum(0.0, -nh) / np.maximum(hi - supply, 0.3),
            np.where((nh < 0.0) & (supply < temp[None, :]), self.AIR_WK * max_flow[None, :], 0.0),
        )
        g_req = np.maximum(g_heat_req, g_cool_req)
        frac = np.max(g_req / np.maximum(self.AIR_WK * max_flow[None, :], 1e-6), axis=1)
        p_arr = np.clip(self.DESIGN_PRESSURE * (frac * frac) * 1.002, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)

        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p_arr / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        useful = np.maximum(least, useful_max)

        heat = least * (supply - lo) < nl
        g_heat = np.clip(np.maximum(least, nl / span_h), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply), 0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )

        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)

        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        pen = np.sum(miss + self.COMFORT_QUAD_COEFF * miss * miss, axis=1)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * p_arr / self.FAN_EFFICIENCY * (2.0 - r_arr)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = elec_w * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * pen
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1,
            "pressure": float(p_arr[best]),
            "setpoint": float(s_arr[best]),
            "recirc": float(r_arr[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
        }

    def _decide(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)

        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag) + self._nbr_heat(estimate)

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        outside_z = outside[self.zone_ahu] if outside.size else np.full(self.nz, 290.0)
        mean_oat = float(np.mean(outside)) if outside.size else 290.0
        self.oat_ema = mean_oat if self.oat_ema is None else (0.97 * self.oat_ema + 0.03 * mean_oat)

        water = self._water_observation(obs)
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        elec_w = _compute_elec_weight(hour, day)
        hours_left = max(0.0, self.day_end - hour) if now else 0.0

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(
                group, estimate[group], low[group], high[group], load[group], mass_now[group],
                float(outside[a]), water, max_flow[group], engaged, elec_w, now, hour,
            )
            discrete[a] = plan["run"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        if np.any(coil > 1.0):
            p_raw = float(np.clip(np.max(want) ** 2 * self.PUMP_PRESSURE_MULT, 0.0, 20.0))
            p_enc, p_dec = self._encode_upward_f32("differential_pressure_setpoint", p_raw, 0.0, 20.0)
            p_dec = float(p_dec)
            v_raw = np.clip(want / max(math.sqrt(p_dec), 1e-6), 0.0, 1.0)
            v_enc, v_dec = self._encode_upward_f32("reheat_valve_percentage_command", v_raw, 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            p_enc, p_dec = np.float32(-1.0), 0.0
            v_enc = np.full(self.nz, -1.0, dtype=np.float32)
            v_dec = np.zeros(self.nz)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(p_dec) * v_dec * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = v_enc
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = p_enc

        if self.water_slot:
            if p_dec > 9.0:
                self.boost_until = self.k + self.WATER_BOOST_STEPS
            if not engaged or (now and hours_left <= self.WATER_EOD_DROP_H):
                target = self.HOT_WATER_IDLE
            elif self.heat_clock < self.WATER_IDLE_STEPS:
                active_c = coil > 1.0
                if np.any(active_c):
                    demand_k = float(np.max(
                        supply[active_c] + coil[active_c] / (self.COIL_WK * math.sqrt(self.WATER_DEMAND_P_BAR))
                    )) + self.WATER_DEMAND_MARGIN_K
                else:
                    demand_k = self.WATER_FLOOR_K
                oat_c = self.oat_ema - 273.15
                oat_curve = float(np.clip(
                    self.WATER_OAT_BASE_K - self.WATER_OAT_SLOPE * max(oat_c + 10.0, 0.0),
                    self.WATER_FLOOR_K, 346.0,
                ))
                base_t = max(oat_curve, demand_k)
                target = float(np.clip(self.HOT_WATER_BOOST if self.k < self.boost_until else base_t, 310.0, 350.0))
            else:
                target = self.HOT_WATER_IDLE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now, outside_z))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }


__all__ = ["V1_3FineSolverBoilerPolicy"]

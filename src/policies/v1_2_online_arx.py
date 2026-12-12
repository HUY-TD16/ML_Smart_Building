"""Plan V1 — Stage 1.2: Gated 2nd-Order Online RLS Storage ARX + Margin Tightening.

Upgrades ``V1_1GeometryNbrPolicy`` with:
- Online 2nd-order RLS Storage ARX observer (``_arx_predict_step`` + ARX update
  in ``_observe``) with strict error-ratio gate (``ARX_ERROR_RATIO = 0.90``).
- Tightened safety margins enabled by dual-observer accuracy:
  ``BASE_MARGIN = 0.042``, ``MARGIN_SIGMA = 2.0``, ``MAX_MARGIN = 0.40``,
  ``MASS_W_PER_M2K = 7.5``, using ``eff_noise = min(noise, arx_err)``.
- Gated ARX morning heating guard loop in ``_dispatch`` (still using V1's
  coarse AHU grid solver via ``_solve_ahu_once``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v1_1_geometry_nbr import V1_1GeometryNbrPolicy, _compute_elec_weight


class V1_2OnlineARXPolicy(V1_1GeometryNbrPolicy):
    """Stage 1.2: Stage 1.1 + Gated Online RLS ARX Guard & Tightened Margins."""

    name: str = "v1_2_online_arx"

    MASS_W_PER_M2K: float = 7.5
    BASE_MARGIN: float = 0.042
    MARGIN_SIGMA: float = 2.0
    MAX_MARGIN: float = 0.40

    # Gated 2nd-Order Online RLS Storage ARX Heating Guard
    ARX_MIN_STEPS: int = 24
    ARX_ERROR_RATIO: float = 0.90
    ARX_MAX_PRIOR_ERR_K: float = 0.055
    ARX_MIN_SHORTFALL_K: float = 0.025
    ARX_GUARD_LIMIT_K: float = 0.25
    ARX_GUARD_HOURS: float = 2.0
    ARX_REFINEMENT_PASSES: int = 2

    def reset(self) -> None:
        super().reset()
        if not hasattr(self, "ext_ua"):
            return
        n = self.nz
        # Online 2nd-Order RLS ARX observer (exact match to V2)
        eff_cap = 3800.0 * self.area + 21000.0 * np.sqrt(self.area)
        g_arx = np.clip(300000.0 / eff_cap, 0.08, 2.5) * 0.825
        self.arx_prior = g_arx.copy()
        self.arx_theta = np.zeros((n, 6), dtype=float)
        self.arx_theta[:, 0] = g_arx * self.area * 2.0 / 1000.0
        self.arx_theta[:, 1] = g_arx * self.ext_ua * 20.0 / 1000.0
        self.arx_theta[:, 2] = 0.70
        self.arx_theta[:, 3] = -0.70 * g_arx
        self.arx_theta[:, 4] = g_arx * self.area * 8.0 / 1000.0
        self.arx_theta[:, 5] = g_arx
        diag = np.array([0.12, 0.20, 0.15, 0.30, 0.16, 0.80])
        self.arx_cov = np.broadcast_to(np.diag(diag), (n, 6, 6)).copy()
        self.arx_res = np.zeros(n)
        self.arx_err = np.full(n, 0.08)
        self.arx_prev_delta = np.zeros(n)
        self.arx_curr_delta = np.zeros(n)
        self.arx_gate = np.zeros(n, dtype=bool)

    def _arx_predict_step(
        self,
        group: np.ndarray,
        temp_g: np.ndarray,
        delta_g: np.ndarray,
        prev_rec: tuple[Any, ...],
        cond_g: np.ndarray,
        sup_g: np.ndarray,
        coil_g: np.ndarray,
        outside: float,
        mode: bool,
    ) -> np.ndarray:
        prev_p = prev_rec[0][group] * (prev_rec[1][group] - temp_g) + prev_rec[2][group]
        feat = np.column_stack((
            np.ones(group.size),
            np.clip((outside - temp_g) / 20.0, -5.0, 5.0),
            np.clip(delta_g, -8.0, 8.0),
            np.clip(prev_p / 1000.0, -100.0, 100.0),
            np.full(group.size, float(mode)),
        ))
        th = self.arx_theta[group]
        mult = 1.0 + th[:, 1] / 20.0
        drift = np.clip((np.sum(th[:, :5] * feat, axis=1) + self.arx_res[group]) / mult, -5.0, 5.0)
        gain = th[:, 5] / (1000.0 * mult)
        return (temp_g + drift + gain * (cond_g * sup_g + coil_g)) / (1.0 + gain * cond_g)

    def _observe(self, reading: np.ndarray) -> None:
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)

        old_seen = self.seen
        curr_delta = np.zeros(self.nz) if old_seen is None else (reading - old_seen)

        if old_seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(old_seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            nbr_q = self._nbr_heat(old_seen)
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total + nbr_q
            self.gain = np.clip(
                self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )

            # Online 2nd-Order RLS ARX update
            prev_rec = self.applied[-3] if len(self.applied) >= 3 else None
            prev_p = (
                prev_rec[0] * (prev_rec[1] - old_seen) + prev_rec[2]
                if prev_rec is not None else np.zeros(self.nz)
            )
            out_z = record[5]
            before = np.column_stack((
                np.ones(self.nz),
                np.clip((out_z - old_seen) / 20.0, -5.0, 5.0),
                np.clip(self.arx_prev_delta, -8.0, 8.0),
                np.clip(prev_p / 1000.0, -100.0, 100.0),
                np.full(self.nz, float(record[3])),
            ))
            th = self.arx_theta
            mult = 1.0 + th[:, 1] / 20.0
            g_a = th[:, 5] / 1000.0
            drift_a = np.einsum("ij,ij->i", th[:, :5], before) + self.arx_res
            pred_a = (mult * old_seen + drift_a + g_a * (record[0] * record[1] + record[2])) / (mult + g_a * record[0])
            err_a = np.where(np.isfinite(reading - pred_a), np.minimum(np.abs(reading - pred_a), 2.0), 2.0)
            self.arx_err = 0.94 * self.arx_err + 0.06 * err_a

            end_feat = np.column_stack((
                np.ones(self.nz),
                np.clip((out_z - reading) / 20.0, -5.0, 5.0),
                np.clip(self.arx_prev_delta, -8.0, 8.0),
                np.clip(prev_p / 1000.0, -100.0, 100.0),
                np.full(self.nz, float(record[3])),
                (record[0] * (record[1] - reading) + record[2]) / 1000.0,
            ))
            valid = np.isfinite(end_feat).all(axis=1) & np.isfinite(curr_delta) & (np.abs(curr_delta) <= 8.0)
            if np.any(valid):
                cov = self.arx_cov[valid]
                mag = np.max(np.sum(np.abs(cov), axis=2), axis=1)
                cov *= np.minimum(1.0, 10.0 / np.maximum(mag, 1e-12))[:, None, None]
                px = np.einsum("nij,nj->ni", cov, end_feat[valid])
                den = 0.997 + np.einsum("ni,ni->n", end_feat[valid], px)
                kg = px / np.maximum(den[:, None], 1e-9)
                inn = np.clip(curr_delta[valid] - self.arx_res[valid] - np.einsum("ij,ij->i", th[valid], end_feat[valid]), -2.0, 2.0)
                prop = th[valid] + kg * inn[:, None]
                lo_b = np.zeros_like(prop)
                hi_b = np.ones_like(prop) * np.array([2.0, 10.0, 0.99, 0.0, 2.0, 1.0])
                lo_b[:, 0] = -2.0
                lo_b[:, 3] = -4.0
                lo_b[:, 5] = 0.25 * self.arx_prior[valid]
                hi_b[:, 5] = 4.0 * self.arx_prior[valid]
                prop = np.clip(prop, lo_b, hi_b)
                prop[:, 3] = np.maximum(prop[:, 3], -0.99 * prop[:, 5])
                self.arx_theta[valid] = prop
                upd = (cov - np.einsum("ni,nj->nij", kg, px)) / 0.997
                self.arx_cov[valid] = 0.5 * (upd + upd.transpose(0, 2, 1))
            rem = np.clip(curr_delta - np.einsum("ij,ij->i", self.arx_theta, end_feat), -5.0, 5.0)
            rem = np.where(np.isfinite(rem), rem, self.arx_res)
            self.arx_res = np.clip(0.65 * self.arx_res + 0.35 * rem, -5.0, 5.0)

            raw_resp = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
            self.arx_gate = (
                (self.k >= self.ARX_MIN_STEPS)
                & np.isfinite(raw_resp) & (raw_resp > 0.01)
                & np.isfinite(self.arx_err)
                & (self.arx_err < self.ARX_ERROR_RATIO * np.maximum(self.noise, 0.005))
                & (self.arx_err < self.ARX_MAX_PRIOR_ERR_K)
            )

        self.arx_prev_delta = curr_delta.copy()
        self.arx_curr_delta = curr_delta.copy()
        self.seen = reading.copy()

    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        eff_noise = np.minimum(self.noise, self.arx_err)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * eff_noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            n_est = max(float(self.nz), float(self.peak))
            k_req = math.ceil(math.log(self.BAYESIAN_EMPTY_P) / (n_est * math.log(35.0 / 36.0)))
            confirm_h = float(np.clip(k_req / 12.0, 0.25, self.EMPTY_CONFIRM_MAX_H))
            if np.isfinite(count) and count == 0.0 and elapsed >= confirm_h:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
            return low, high, now, True

        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(0.0, np.maximum(comfort_low - estimate, estimate - comfort_high))))
        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap) * self.lead_scale, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.LEAD_EARLY_BUFFER_STEPS)
            frac = min(1.0, 1.0 / steps_left)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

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
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, True, elec_w)

    def _dispatch(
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
        engaged: bool,
        elec_w: float,
        now: bool,
        hour: float,
    ) -> dict[str, Any]:
        if not engaged:
            return {
                "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
            }

        plan = self._solve_ahu_once(group, temp, low, high, load, mass, outside, water, max_flow, elec_w)

        if (
            plan["run"] == 1
            and now
            and self.applied
            and ((hour - self.day_start) % 24.0) < self.ARX_GUARD_HOURS
            and np.any(self.applied[-1][2][group] > 50.0)
        ):
            qual = self.arx_gate[group] & (self.applied[-1][2][group] > 50.0)
            if np.any(qual):
                prev_rec = self.applied[-1]
                delta_g = temp - self.seen[group] if self.seen is not None else self.arx_curr_delta[group]
                pred = self._arx_predict_step(
                    group, temp, delta_g, prev_rec, plan["conductance"], plan["supply"], plan["coil"], outside, now
                )
                shortfall = np.maximum(low - pred, 0.0)
                elig = qual & np.isfinite(pred) & (shortfall > self.ARX_MIN_SHORTFALL_K)
                if np.any(elig):
                    best_plan = plan
                    best_loss = float(np.sum(shortfall[elig]))
                    cum_lift = np.zeros(group.size)
                    for _ in range(self.ARX_REFINEMENT_PASSES):
                        p_cur = self._arx_predict_step(
                            group, temp, delta_g, prev_rec,
                            best_plan["conductance"], best_plan["supply"], best_plan["coil"], outside, now,
                        )
                        gap = np.maximum(low - p_cur, 0.0)
                        cum_lift = np.where(elig, np.minimum(cum_lift + np.clip(0.6 * gap, 0.0, self.ARX_GUARD_LIMIT_K), self.ARX_GUARD_LIMIT_K), 0.0)
                        req_low = np.minimum(high - 0.05, low + cum_lift)
                        cand = self._solve_ahu_once(group, temp, req_low, high, load, mass, outside, water, max_flow, elec_w)
                        if cand["run"] == 0:
                            break
                        p_new = self._arx_predict_step(
                            group, temp, delta_g, prev_rec, cand["conductance"], cand["supply"], cand["coil"], outside, now
                        )
                        loss = float(np.sum(np.maximum(low[elig] - p_new[elig], 0.0)))
                        if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                            break
                        best_plan, best_loss = cand, loss
                    plan = best_plan
        return plan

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
        self.oat_ema = mean_oat if self.oat_ema is None else (0.98 * self.oat_ema + 0.02 * mean_oat)

        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 335.0) if self.water_col is not None else 335.0
        max_flow = np.where(self.flow_col >= 0, np.maximum(obs[np.maximum(self.flow_col, 0)], 0.05), 0.5)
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
            pump = float(np.clip(np.max(want) ** 2 * self.PUMP_PRESSURE_MULT, 0.0, 20.0))
            valves = np.clip(want / max(math.sqrt(pump), 1e-6), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            pump = 0.0
            valves = np.zeros(self.nz)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pump) * valves * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valves, 0.0, 1.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pump, 0.0, 20.0)

        if self.water_slot:
            if pump > 9.0:
                self.boost_until = self.k + 12
            if not engaged or (now and hours_left <= self.WATER_EOD_DROP_H):
                target = self.HOT_WATER_IDLE
            elif self.heat_clock < self.WATER_IDLE_STEPS:
                oat_c = self.oat_ema - 273.15
                base_t = float(np.clip(336.0 - 0.8 * max(oat_c + 10.0, 0.0), 315.0, 346.0))
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else base_t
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


__all__ = ["V1_2OnlineARXPolicy"]

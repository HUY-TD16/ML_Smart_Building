"""Plan V2 — Stage 2.2: 06:00 Finish Lock + EOD AHU Shutoff + V10 Foundation.

Upgrades ``V2_1MarginScalingPolicy`` to the ``V10`` physics foundation before adding
Nightly Batch ML:
- Explicit ``EOD_SHUTOFF_STEPS = 1`` (turns off AHU at final 5-min step absorbed by
  1-step observation delay).
- Explicit ``PREHEAT_FINISH_LOCK_H = 0.42``, ``PREHEAT_MIN_IDLE_WAKE_H = 0.35``,
  and ``LEAD_EARLY_BUFFER_STEPS = 3.0``.
- Return-air weighting via ``ahu_was_on`` + ``area`` initialization, 3 dynamic SAT
  candidates, and ``valve_cap``/``pump_cap`` normalization in ``_solve_ahu_once``
  and ``_decide``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v2_1_margin_scaling import V2_1MarginScalingPolicy
from .v2_adaptive_physics_online_arx import _compute_elec_weight


class V2_2FinishLockEODShutoffPolicy(V2_1MarginScalingPolicy):
    """Stage 2.2 (V10 Foundation): Stage 2.1 + EOD Shutoff + 06:00 Finish Lock + V10 Solver."""

    name: str = "v2_2_finish_lock_eod_shutoff"

    EOD_SHUTOFF_STEPS: int = 1
    LEAD_EARLY_BUFFER_STEPS: float = 3.0
    PREHEAT_FINISH_LOCK_H: float = 0.42
    PREHEAT_MIN_IDLE_WAKE_H: float = 0.35

    def reset(self) -> None:
        super().reset()
        self.last_flow = self.area.copy()
        self.ahu_was_on = np.zeros(self.na, dtype=bool)

    def _sense(self, obs: np.ndarray) -> None:
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.arrivals[:] = 0
            self.arrivals_credited = 0
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
        if self.innovation is None or self.sensitivity is None:
            return

        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])

        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low_s, high_s = self.OCC_SIGNATURE_RANGE
            if low_s < best < high_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if self.day_off:
            return
        if len(self.samples) < 3:
            sig = float(np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT))
        else:
            sig = float(np.median(self.samples))

        people = surprise / max(sig, 0.25)
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return

        capacity = self._capacity()
        if change > 0.0:
            room_left = np.maximum(0, capacity - self.arrivals)
            credit = np.zeros(self.nz, dtype=int)
            rem_scores = people.copy()
            for _ in range(moved):
                elig = room_left - credit > 0
                if not np.any(elig):
                    return
                masked = np.where(elig, rem_scores, -1e9)
                z = int(np.argmax(masked))
                if float(masked[z]) < self.OCC_V2_MIN_SCORE:
                    return
                credit[z] += 1
                rem_scores[z] -= 1.0
            next_best = float(np.max(rem_scores))
            min_credited = min(float(people[z] - (credit[z] - 1)) for z in np.flatnonzero(credit > 0))
            if min_credited < self.OCC_V2_SEP_RATIO * max(next_best, 0.15):
                return
            self.arrivals += credit
            self.arrivals_credited += moved
            return

        room_cap = np.full(self.nz, capacity, dtype=int)
        if self.peak > 0.0 and (self.arrivals_credited / max(self.peak, 1.0)) >= self.OCC_V2_ARRIVAL_COV_MIN:
            if self.arrivals_credited >= int(round(self.peak)):
                room_cap = self.arrivals.copy()
            else:
                room_cap = np.minimum(capacity, np.maximum(self.arrivals, 1))

        exact_ok = True
        credit_exact = np.zeros(self.nz, dtype=int)
        occ_lo, occ_hi = self.OCC_ONE
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= occ_lo:
                if value <= occ_hi:
                    credit_exact[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit_exact[zone] = int(round(value))
                else:
                    exact_ok = False
                    break
            elif value > self.OCC_GRAY:
                exact_ok = False
                break
        if exact_ok and int(credit_exact.sum()) == moved and not np.any(self.departures + credit_exact > room_cap):
            self.departures += credit_exact
            self.released |= self.departures >= room_cap
            return

        credit = np.zeros(self.nz, dtype=int)
        rem_scores = people.copy()
        for _ in range(moved):
            elig = (room_cap - self.departures - credit) > 0
            if not np.any(elig):
                return
            masked = np.where(elig, rem_scores, -1e9)
            z = int(np.argmax(masked))
            if float(masked[z]) < self.OCC_V2_MIN_SCORE:
                return
            credit[z] += 1
            rem_scores[z] -= 1.0
        next_best = float(np.max(rem_scores))
        min_credited = min(float(people[z] - (credit[z] - 1)) for z in np.flatnonzero(credit > 0))
        if min_credited < self.OCC_V2_SEP_RATIO * max(next_best, 0.15):
            return
        self.departures += credit
        self.released |= self.departures >= room_cap

    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        eff_noise = np.minimum(self.noise, self.arx_err)

        quiet_factor = np.clip((self.LOW_NOISE_THR - eff_noise) / max(self.LOW_NOISE_THR, 1e-6), 0.0, 1.0)
        adj_base = self.BASE_MARGIN * (1.0 - self.LOW_NOISE_DISCOUNT * quiet_factor) * self.size_scale_m
        v10_margin = np.clip(
            adj_base + self.MARGIN_SIGMA * eff_noise * np.sqrt(self.size_scale_m),
            self.MIN_MARGIN_FLOOR,
            self.MAX_MARGIN,
        )

        margin_lo = v10_margin
        margin_hi = v10_margin
        comfort_low = self.comfort[0] + margin_lo
        comfort_high = self.comfort[1] - margin_hi
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True

            hours_left = max(0.0, self.day_end - hour)
            if self.EOD_SHUTOFF_STEPS > 0 and hours_left <= (self.EOD_SHUTOFF_STEPS / 12.0 + 0.005):
                return idle_low, idle_high, now, False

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
        gap_z = np.maximum(0.0, np.maximum(comfort_low - estimate, estimate - comfort_high))
        lead_z = np.clip(
            (self.PREHEAT_ZONE_BASE_H + self.PREHEAT_ZONE_H_PER_K * gap_z) * self.lead_scale,
            self.PREHEAT_MIN_IDLE_WAKE_H,
            self.LEAD_MAX_HOURS,
        )
        active_z = (wait <= lead_z) | (wait <= self.PREHEAT_MIN_IDLE_WAKE_H)
        if np.any(active_z):
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.LEAD_EARLY_BUFFER_STEPS)
            if wait <= self.PREHEAT_FINISH_LOCK_H or self.PREHEAT_POWER_EXP == 1.0:
                frac = min(1.0, 1.0 / steps_left)
            else:
                frac = min(1.0, (1.0 / steps_left) ** self.PREHEAT_POWER_EXP)
            lo_ramp = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low)
            hi_ramp = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high)
            low = np.where(active_z, np.minimum(lo_ramp, comfort_low), idle_low)
            high = np.where(active_z, np.maximum(hi_ramp, comfort_high), idle_high)
            return low, high, now, True
        return idle_low, idle_high, now, False

    def _solve_ahu_once(
        self, a_idx: int, group: np.ndarray, temp: np.ndarray, low: np.ndarray, high: np.ndarray,
        load: np.ndarray, mass: np.ndarray, outside: float, water: float,
        max_flow: np.ndarray, elec_w: float,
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

        weights = self.area[group] if not self.ahu_was_on[a_idx] else self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        min_hi = float(np.min(high))
        dyn_sats = np.clip([min_hi - 0.8, min_hi - 1.5, min_hi - 2.5], 285.0, 305.0)
        targets = np.concatenate((self.FINE_SETPOINTS, dyn_sats))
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
        water_cap = self.COIL_WK * math.sqrt(self.pump_cap) * self.valve_cap * np.maximum(water - supply, 0.0)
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

    def _dispatch(
        self, a_idx: int, group: np.ndarray, temp: np.ndarray, low: np.ndarray, high: np.ndarray,
        load: np.ndarray, mass: np.ndarray, outside: float, water: float,
        max_flow: np.ndarray, engaged: bool, elec_w: float, now: bool, hour: float,
    ) -> dict[str, Any]:
        if not engaged:
            return {
                "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
            }

        plan = self._solve_ahu_once(a_idx, group, temp, low, high, load, mass, outside, water, max_flow, elec_w)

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
                        cand = self._solve_ahu_once(a_idx, group, temp, req_low, high, load, mass, outside, water, max_flow, elec_w)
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
        hour, day = self._clock(obs)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        outside_z = outside[self.zone_ahu] if outside.size else np.full(self.nz, 290.0)
        mean_oat = float(np.mean(outside)) if outside.size else 290.0
        self.oat_ema = mean_oat if self.oat_ema is None else (0.97 * self.oat_ema + 0.03 * mean_oat)

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)

        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag) + self._nbr_heat(estimate)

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
                a, group, estimate[group], low[group], high[group], load[group], mass_now[group],
                float(outside[a]), water, max_flow[group], engaged, elec_w, now, hour,
            )
            discrete[a] = plan["run"]
            self.ahu_was_on[a] = bool(plan["run"])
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
            p_raw = float(np.clip(
                (np.max(want) / max(self.valve_cap, 1e-6)) ** 2 * self.PUMP_PRESSURE_MULT,
                0.0, self.pump_cap,
            ))
            p_enc, p_dec = self._encode_upward_f32("differential_pressure_setpoint", p_raw, 0.0, self.pump_cap)
            p_dec = float(p_dec)
            v_raw = np.clip(want / max(math.sqrt(p_dec), 1e-6), 0.0, self.valve_cap)
            v_enc, v_dec = self._encode_upward_f32("reheat_valve_percentage_command", v_raw, 0.0, self.valve_cap)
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

            eod_drop = now and hours_left <= self.WATER_EOD_DROP_H
            if not engaged or eod_drop:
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


__all__ = ["V2_2FinishLockEODShutoffPolicy"]

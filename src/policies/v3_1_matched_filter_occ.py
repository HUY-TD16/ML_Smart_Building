"""Plan V3 — Stage 3.1 (V12 Milestone): OccupancySense V4 (Matched-Filter & Active-Zone Veto).

Upgrades ``V3NightlyBatchMLConformalPolicy`` with:
- 2-step matched-filter occupancy sensing, heteroscedastic LLR credit assignment
  (``_v3s_surprise``, ``_v3s_partial_credit``), and Pigeonhole Principle room caps
  (``_v3s_room_cap``, ``OCC_V2_ARRIVAL_COV_MIN = 0.84``).
- Active-zone only HVAC spike veto (``last_active_mask``, ``applied_active``) and
  building-scale move limits (``OCC_V3_*``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v2_adaptive_physics_online_arx import _compute_elec_weight
from .v3_nightly_batch_ml_conformal import V3NightlyBatchMLConformalPolicy


class V3_1MatchedFilterOccPolicy(V3NightlyBatchMLConformalPolicy):
    """Stage 3.1 (V12 Milestone): V3 + OccupancySense V4."""

    name: str = "v3_1_matched_filter_occ"

    OCC_V2_ARRIVAL_COV_MIN: float = 0.84
    OCC_V3_MIN_SCORE: float = 0.60
    OCC_V3_MF_MIN_SCORE: float = 0.58
    OCC_V3_MIN_Z: float = 3.10
    OCC_V3_SEP_RATIO: float = 1.85
    OCC_V3_MAX_MAD_Z: float = 2.3
    OCC_V3_MAX_MOVED: int = 6

    def reset(self) -> None:
        super().reset()
        self.occ_sigma_p: np.ndarray | None = None
        self.occ_pending: tuple[float, int, np.ndarray, float] | None = None
        self.last_active_mask = np.ones(self.nz, dtype=bool)
        self.applied_active: list[np.ndarray] = []

    def _v3s_surprise(self, sign: float, sig: float) -> np.ndarray:
        """Normalize per-zone thermal residuals across all zones for OccupancySense V3S."""
        sens = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
        raw = sign * self.innovation / sens
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        return surprise / max(sig, 0.25)

    def _v3s_partial_credit(
        self,
        people: np.ndarray,
        sigma_p: np.ndarray,
        slots_left: np.ndarray,
        max_credits: int,
        min_score: float,
        min_z: float,
        sep_ratio: float,
    ) -> np.ndarray:
        """Assign verified credits via heteroscedastic LLR, physical cap, and eligible background separation."""
        credit = np.zeros(self.nz, dtype=int)
        for step_m in range(max_credits):
            elig = (slots_left - credit) > 0
            if not np.any(elig):
                break
            rem = np.where(elig, people - credit, -1e9)
            elig_vals = np.sort(rem[elig])[::-1]
            rem_movers = max_credits - step_m
            bg_best = float(elig_vals[rem_movers]) if elig_vals.size > rem_movers else 0.0
            sig_eff = np.maximum(sigma_p, 0.08)
            z_scores = rem / sig_eff
            max_plausible = np.minimum(slots_left - credit, rem_movers).astype(float) + 0.65
            cand_mask = (
                elig
                & (rem >= min_score)
                & (rem <= max_plausible)
                & (z_scores >= min_z)
                & (rem >= sep_ratio * max(bg_best, 0.15))
            )
            if not np.any(cand_mask):
                break
            llr = np.where(cand_mask, (2.0 * rem - 1.0) / (2.0 * sig_eff * sig_eff), -1e9)
            z_best = int(np.argmax(llr))
            credit[z_best] += 1
        return credit

    def _v3s_room_cap(self, capacity: int) -> np.ndarray:
        """Exact Pigeonhole Principle upper bound on per-room occupants from credited arrivals."""
        if self.peak <= 0.0:
            return np.full(self.nz, capacity, dtype=int)
        missed = max(0, int(round(self.peak)) - self.arrivals_credited)
        if missed < capacity:
            return np.minimum(capacity, self.arrivals + missed)
        return np.full(self.nz, capacity, dtype=int)

    def _sense(self, obs: np.ndarray) -> None:
        """OccupancySense V4: Bayesian LLR + Pigeonhole cap + active-zone veto + scaled moved + true MF background."""
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            self.occ_pending = None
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
            self.occ_pending = None
            return
        self.peak = max(self.peak, count)
        if older is None:
            return

        if self.innovation is not None and self.sensitivity is not None:
            sens = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
            if self.occ_sigma_p is None:
                self.occ_sigma_p = np.clip(np.maximum(0.12, self.noise / sens), 0.08, 1.20)
            sig = float(np.median(self.samples)) if len(self.samples) >= 3 else float(
                np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
            )
            now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

            if previous == older and now_flag and count > 0.0:
                ppl_q = np.abs(self._v3s_surprise(1.0, sig))
                self.occ_sigma_p = np.clip(0.96 * self.occ_sigma_p + 0.04 * np.minimum(ppl_q, 1.5), 0.08, 1.20)

            if previous != older:
                self.occ_pending = None
            elif self.occ_pending is not None and not self.day_off and count > 0.0:
                p_sign, p_uncred, p_ppl, p_sig = self.occ_pending
                self.occ_pending = None
                ppl_next = self._v3s_surprise(p_sign, p_sig)
                mad_next = 1.4826 * float(np.median(np.abs(ppl_next)))
                if p_sign < 0.0 and np.any(~self.released):
                    check_next = ppl_next[~self.released]
                else:
                    check_next = ppl_next
                if mad_next <= self.OCC_MAX_SPREAD and float(np.max(check_next)) <= float(p_uncred) + 1.5:
                    aligned = (p_ppl >= 0.40) & (ppl_next >= 0.18)
                    mf_bg = np.minimum(0.55, np.maximum(0.0, (p_ppl + 0.50 * ppl_next) / 1.25))
                    ppl_mf = np.where(
                        aligned,
                        (p_ppl + 0.50 * np.minimum(ppl_next, 0.75 * p_ppl)) / 1.25,
                        mf_bg,
                    )
                    sigma_mf = np.maximum(self.occ_sigma_p, 0.08) / math.sqrt(1.25)
                    capacity = self._capacity()
                    if p_sign > 0.0 and not self.leaving:
                        slots = np.maximum(0, capacity - self.arrivals)
                        cr2 = self._v3s_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V3_MF_MIN_SCORE, max(self.OCC_V3_MIN_Z, 3.1), self.OCC_V3_SEP_RATIO,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.arrivals += cr2
                            self.arrivals_credited += m2
                    elif p_sign < 0.0:
                        room_cap = self._v3s_room_cap(capacity)
                        slots = np.maximum(0, room_cap - self.departures)
                        cr2 = self._v3s_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V3_MF_MIN_SCORE, max(self.OCC_V3_MIN_Z, 3.1), self.OCC_V3_SEP_RATIO,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.departures += cr2
                            self.released |= self.departures >= room_cap

        if previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
            self.occ_pending = None
        if change < 0.0:
            self.leaving = True
        if self.innovation is None or self.sensitivity is None:
            return

        moved = int(round(abs(change)))
        sign = math.copysign(1.0, change)
        sens = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
        raw = sign * self.innovation / sens
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])

        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low_s, high_s = self.OCC_SIGNATURE_RANGE
            if low_s < best < high_s and best > 8.0 * max(spread, 1e-4) and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        max_moved = max(self.OCC_V3_MAX_MOVED, self.nz // 4)
        if self.day_off or moved > max_moved:
            return
        if len(self.samples) < 3:
            sig = float(np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT))
        else:
            sig = float(np.median(self.samples))

        people = surprise / max(sig, 0.25)
        sigma_p = self.occ_sigma_p if self.occ_sigma_p is not None else np.full(self.nz, 0.30)
        if change < 0.0 and np.any(~self.released):
            check_ppl = people[~self.released]
        else:
            check_ppl = people
        if float(np.max(check_ppl)) > float(moved) + 1.5:
            return
        mad_z = 1.4826 * float(np.median(np.abs(people / np.maximum(sigma_p, 0.08))))
        if mad_z > self.OCC_V3_MAX_MAD_Z and float(np.max(people / np.maximum(sigma_p, 0.08))) < 4.5:
            return

        capacity = self._capacity()
        if change > 0.0:
            slots = np.maximum(0, capacity - self.arrivals)
            credit = self._v3s_partial_credit(
                people, sigma_p, slots, moved,
                self.OCC_V3_MIN_SCORE, self.OCC_V3_MIN_Z, self.OCC_V3_SEP_RATIO,
            )
            cred_n = int(credit.sum())
            if cred_n > 0:
                self.arrivals += credit
                self.arrivals_credited += cred_n
            if cred_n < moved:
                rem_ppl = np.where(credit > 0, 0.0, people)
                self.occ_pending = (1.0, moved - cred_n, rem_ppl, sig)
            return

        room_cap = self._v3s_room_cap(capacity)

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

        slots = np.maximum(0, room_cap - self.departures)
        credit = self._v3s_partial_credit(
            people, sigma_p, slots, moved,
            self.OCC_V3_MIN_SCORE, self.OCC_V3_MIN_Z, self.OCC_V3_SEP_RATIO,
        )
        cred_n = int(credit.sum())
        if cred_n > 0:
            self.departures += credit
            self.released |= self.departures >= room_cap
        if cred_n < moved:
            rem_ppl = np.where(credit > 0, 0.0, people)
            self.occ_pending = (-1.0, moved - cred_n, rem_ppl, sig)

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

        # V11 Asymmetric Split-Conformal Margin Blend
        if self.conf_lo_margin is not None and self.conf_hi_margin is not None:
            cb = self.CONFORMAL_BLEND
            clo = np.where(np.isfinite(self.conf_lo_margin), self.conf_lo_margin, v10_margin)
            chi = np.where(np.isfinite(self.conf_hi_margin), self.conf_hi_margin, v10_margin)
            margin_lo = (1.0 - cb) * v10_margin + cb * clo
            margin_hi = (1.0 - cb) * v10_margin + cb * chi
        else:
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
                self.last_active_mask = np.zeros(self.nz, dtype=bool)
                return idle_low, idle_high, now, False

            n_est = max(float(self.nz), float(self.peak))
            k_req = math.ceil(math.log(self.BAYESIAN_EMPTY_P) / (n_est * math.log(35.0 / 36.0)))
            confirm_h = float(np.clip(k_req / 12.0, 0.25, self.EMPTY_CONFIRM_MAX_H))
            if np.isfinite(count) and count == 0.0 and elapsed >= confirm_h:
                self.last_active_mask = np.zeros(self.nz, dtype=bool)
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            gone = np.zeros(self.nz, dtype=bool)
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
            self.last_active_mask = (~gone) & (elapsed >= 0.25) & (not np.isfinite(count) or count > 0.0)
            return low, high, now, True

        self.last_active_mask = np.zeros(self.nz, dtype=bool)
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

        if now and hour >= 12.0 and engaged:
            h_rel = (hour - 12.0) / 7.0
            cold_dt = max(293.0 - mean_oat, 0.0) / 20.0
            self.buf_coil_X.append(np.array([1.0, h_rel, h_rel * h_rel, cold_dt, cold_dt * h_rel], dtype=float))
            self.buf_coil_y.append(float(np.sum(delivered)))
            if len(self.buf_coil_y) > 600:
                del self.buf_coil_X[0]
                del self.buf_coil_y[0]

        if self.water_slot:
            if p_dec > 9.0:
                self.boost_until = self.k + self.WATER_BOOST_STEPS

            eod_drop = now and hours_left <= self.WATER_EOD_DROP_H
            if now and self.coil_ml_ready:
                if hours_left <= self.EOD_ML_MIN_H:
                    eod_drop = True
                elif hours_left <= self.EOD_ML_MAX_H:
                    rem_j = self._predict_remaining_coil_joules(hour, mean_oat)
                    avail_j = self.TANK_J_PER_K * max(0.0, water - self.EOD_ML_SAFETY_K)
                    eod_drop = (rem_j is not None) and (avail_j >= rem_j)
                else:
                    eod_drop = False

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
        self.applied_active.append(self.last_active_mask.copy())
        if len(self.applied) > 4:
            del self.applied[0]
            del self.applied_active[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }


__all__ = ["V3_1MatchedFilterOccPolicy"]

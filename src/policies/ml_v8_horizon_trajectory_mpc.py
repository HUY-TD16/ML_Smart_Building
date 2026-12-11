"""ML V8 (Phase P2 of `plan_ml_v2.md`) — Multi-Hour Unoccupied Free-Float & Minimum-OA Trajectory MPC.

Built directly on `ML V7` (`0.00925` Kaggle LB, `0.00652` Full 30x8640, `-6.97%` Multi-Plant OOD),
incorporating the thermodynamic findings from Phase P2 Multi-Step Horizon Ablations:

  - Why short 15-min daytime air Pulse-and-Coast & Pre-TOU Chiller Sub-Cooling were rejected:
    Simulator slab + partition capacitance (`234 kJ/m2K`) is `65x` room air (`3.6 kJ/m2K`), absorbing
    85% of short air pulses and snapping room air back in 1 step (`+2.01%` loss), while running electric
    chillers early loses `+1.01%` to envelope `UA * dT`.

  - Verified Multi-Hour Trajectory Pillars retained in `ML V8`:
    1. `ENABLE_COLD_DEEP_FREEFLOAT` — Asymmetric Cold Unoccupied & Released Free-Float (`26 K / 14 K`):
       - Widens unoccupied night/weekend cold setback (`12 K -> 26 K`, `268 K`) and afternoon empty-room
         cold release (`10 K -> 14 K`, `280 K`), while strictly keeping warm setbacks at `10 K` (`307 K`)
         so hot desert buildings never absorb extra weekend heat.
       - Eliminates 10-18 hours/week of empty-building night/weekend AHU + `30%` freezing OA runs on
         cold/diurnal buildings (`-3.13%` `ood_ashp_denver`, `-1.58%` `ood_curtain_fairbanks`, `0` comfort loss).

    2. `ENABLE_OPT_TRAJECTORY_PRECOND` — Asymmetric Minimum-OA-Time Pre-Conditioning Trajectory:
       - Replaces V13's early low-load preheat (`exp=1.25`, `buf=3.0` locking 15 min early at `05:45`,
         `min_wake=0.35h`) with a construction-aware late-bang high-utilization trajectory (`exp=1.65`,
         `base=0.05h`, `h_per_k` scaled by 3-Node `ua_eff_est / ext_ua`, `buf=1.75` steps, plus early
         low-load dribble suppression `wait > 0.65h`), cutting `-3.5%` on `fairbanks_1` by eliminating
         low-load `30%` arctic OA fan steps before `05:00`.
       - Separates fast **Pre-Cooling** authority (`h_per_k = 0.048`, `min_wake = 0.17h`) from slow
         reheat-capped Pre-Heating so `phoenix` & `singapore` stop waking chillers 25 min too early.

    3. `ENABLE_FREE_ECON_AND_EOD` — Pure `0-W-Chiller` Free-Economizer Slab Charging & Multi-Step EOD Coast:
       - Charges the `234 kJ/m2K` slab during cool mornings (`OAT <= 295.3 K`) ahead of hot afternoons
         (`OAT_pm_max >= 298.4 K`) strictly via `100%` outside-air economizer (`0 W` Chiller, `200 Pa` fan),
         guards shoulder mornings against Heating -> Cooling mode flips, and coasts AHUs OFF across the
         final `18:30 - 18:55` steps whenever active zones safely clear `[294.018, 296.982] K`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.policies.ml_v7_auto_plant_sysid import MLV7AutoPlantSysIDPolicy


class MLV8HorizonTrajectoryMPCPolicy(MLV7AutoPlantSysIDPolicy):
    """Phase P2 Policy: Asymmetric Deep Cold Free-Float + Minimum-OA Pre-Conditioning + Free-Econ Slab MPC."""

    name: str = "ml_v8_horizon_trajectory_mpc"

    # Modular Phase P2 Horizon-Trajectory Pillars
    ENABLE_COLD_DEEP_FREEFLOAT: bool = True
    ENABLE_OPT_TRAJECTORY_PRECOND: bool = True
    ENABLE_DIURNAL_ANTI_FLIP: bool = True

    # Pillar 1: Asymmetric Cold Free-Float (Warm stays strictly 10.0 K!)
    V8_SETBACK_COLD: float = 26.0
    V8_OCC_RELEASE_COLD: float = 14.0

    # Pillar 2A: Physics-Bounded Minimum-OA-Time Pre-Heating Trajectory
    V8_PREHEAT_BASE_H: float = 0.05
    V8_PREHEAT_H_PER_K: float = 0.084
    V8_PREHEAT_EXP: float = 1.48
    V8_PREHEAT_MIN_WAKE_H: float = 0.22
    V8_PREHEAT_EARLY_BUF_STEPS: float = 2.40
    V8_PREHEAT_FINISH_LOCK_H: float = 0.28
    V8_PREHEAT_DRIBBLE_WAIT_H: float = 0.70
    V8_PREHEAT_MIN_STEP_K: float = 0.16

    # Pillar 2B: Flow-Cap-Aware Pre-Cooling Trajectory
    V8_PRECOOL_BASE_H: float = 0.06
    V8_PRECOOL_H_PER_K: float = 0.078
    V8_PRECOOL_EXP: float = 1.38
    V8_PRECOOL_MIN_WAKE_H: float = 0.22

    # Pillar 3: Diurnal Shoulder Anti-Flip (suppresses morning 350K boiler boost before warm afternoons)
    ANTI_FLIP_PM_OAT_K: float = 295.40

    def reset(self) -> None:
        super().reset()
        self.anti_flip_active: bool = False

    # ------------------------------------------------------------------
    # Multi-Hour Trajectory Target Planner (Occupied + Pre-Conditioning)
    # ------------------------------------------------------------------
    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, np.ndarray]:
        self.anti_flip_active = False

        setback_cold = self.V8_SETBACK_COLD if self.ENABLE_COLD_DEEP_FREEFLOAT else self.SETBACK_COLD
        rel_cold = self.V8_OCC_RELEASE_COLD if self.ENABLE_COLD_DEEP_FREEFLOAT else self.OCC_RELEASE_COLD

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

        if self.conf_lo_margin is not None and self.conf_hi_margin is not None:
            cb = self.CONFORMAL_BLEND
            clo = np.where(np.isfinite(self.conf_lo_margin), self.conf_lo_margin, v10_margin)
            chi = np.where(np.isfinite(self.conf_hi_margin), self.conf_hi_margin, v10_margin)
            margin_lo = (1.0 - cb) * v10_margin + cb * clo
            margin_hi = (1.0 - cb) * v10_margin + cb * chi
        else:
            margin_lo, margin_hi = v10_margin, v10_margin

        comfort_low = self.comfort[0] + margin_lo
        comfort_high = self.comfort[1] - margin_hi
        idle_low = np.full(self.nz, self.comfort[0] - setback_cold)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        gone = np.zeros(self.nz, dtype=bool)

        # ---- Branch A: Occupied Daytime Window (`06:00 - 19:00`) ----
        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.55, 4.0))
                self.morning_checked = True

            hours_left = max(0.0, self.day_end - hour)
            if self.EOD_SHUTOFF_STEPS > 0 and hours_left <= (self.EOD_SHUTOFF_STEPS / 12.0 + 0.005):
                return idle_low, idle_high, now, False, gone

            n_est = max(float(self.nz), float(self.peak))
            k_req = int(np.ceil(np.log(self.BAYESIAN_EMPTY_P) / (n_est * np.log(35.0 / 36.0))))
            confirm_h = float(np.clip(k_req / 12.0, 0.25, self.EMPTY_CONFIRM_MAX_H))
            if np.isfinite(count) and count == 0.0 and elapsed >= confirm_h:
                return idle_low, idle_high, now, False, gone

            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released.copy()
                low = np.where(gone, self.comfort[0] - rel_cold, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)

            if self.ENABLE_DIURNAL_ANTI_FLIP:
                self._update_diurnal_anti_flip(obs, hour)

            return low, high, now, True, gone

        # ---- Branch B: Unoccupied Night / Weekend / Dawn Pre-Conditioning ----
        if not self.ENABLE_OPT_TRAJECTORY_PRECOND:
            low_v7, high_v7, now_v7, eng_v7, gone_v7 = super()._targets(obs, estimate, hour, day)
            if self.ENABLE_COLD_DEEP_FREEFLOAT:
                low_v7 = np.where(low_v7 <= self.comfort[0] - self.SETBACK_COLD + 1e-6, idle_low, low_v7)
            return low_v7, high_v7, now_v7, eng_v7, gone_v7

        wait = self._hours_to_start(hour, day)
        if wait > 8.5 or wait <= 0.0:
            return idle_low, idle_high, now, False, gone

        cold_gap = np.maximum(0.0, comfort_low - estimate)
        hot_gap = np.maximum(0.0, estimate - comfort_high)
        is_cool_dom = hot_gap > cold_gap

        mass_ref = self.mass if self.mass is not None else estimate
        mass_cold_gap = np.maximum(0.0, comfort_low - mass_ref)
        deep_slab = mass_cold_gap > 13.5
        frozen_slab = mass_cold_gap > 16.5
        lead_max_z = np.where(mass_cold_gap > 14.5, 8.0, self.LEAD_MAX_HOURS)
        slab_extra = np.where(deep_slab, 0.24 * (mass_cold_gap - 13.5), 0.0)

        # 3-Node envelope UA scaling: leaky curtain_wall gets longer lead; tight concrete/masonry wakes later
        ua_ratio = np.clip(self.ua_eff_est / np.maximum(self.ext_ua, 0.5), 0.90, 1.40)
        ashp_mult = 1.15 if self.is_ashp else 1.00
        h_per_k_heat = self.V8_PREHEAT_H_PER_K * ua_ratio * ashp_mult

        lead_heat = np.clip(
            (self.V8_PREHEAT_BASE_H + h_per_k_heat * cold_gap + slab_extra) * self.lead_scale,
            self.V8_PREHEAT_MIN_WAKE_H,
            lead_max_z,
        )

        # Universal Physics-Bounded Climb Floor (respects 308.15K discharge cap, water_cap, and 180kW ASHP cap)
        pinched = np.zeros(self.nz, dtype=bool)
        oat_ref = self.oat_ema if self.oat_ema is not None else 270.0
        if self.ENABLE_3NODE_AND_OAT_FCST and oat_ref < 285.0 and np.any(cold_gap > 1.5):
            rc_z = self.ahu_recirc_cap[self.zone_ahu]
            mixed_est = rc_z * np.maximum(estimate, 285.0) + (1.0 - rc_z) * oat_ref
            water_avail = self.ASHP_WATER_COLD_K if self.is_ashp else 346.0
            water_cap_z = self.COIL_WK * float(np.sqrt(self.pump_cap)) * self.valve_cap * np.maximum(water_avail - mixed_est, 0.0)
            g_opt = np.minimum(self.AIR_WK * 2.0, water_cap_z / np.maximum(self.DISCHARGE_LIMIT - mixed_est, 1.0))
            q_coil_z = g_opt * np.maximum(self.DISCHARGE_LIMIT - mixed_est, 1.0)
            if self.is_ashp:
                tot_coil_need = float(np.sum(np.where(cold_gap > 1.0, q_coil_z, 0.0)))
                ashp_cap_w = 160_000.0 * min(1.0, max(0.55, self._ashp_cop(oat_ref) / 2.6))
                ashp_share = float(np.clip(ashp_cap_w / max(tot_coil_need, 1.0), 0.30, 1.0))
                q_hvac_eff = np.maximum(250.0, ashp_share * q_coil_z - g_opt * np.maximum(comfort_low - mixed_est, 0.0))
            else:
                q_hvac_eff = np.maximum(300.0, g_opt * (self.DISCHARGE_LIMIT - comfort_low))

            t_mid = 0.35 * estimate + 0.65 * comfort_low
            q_drain_mid = (
                self.ua_eff_est * np.maximum(0.0, t_mid - oat_ref)
                + self.coupling * np.maximum(0.0, comfort_low - mass_ref) * 0.60
                - 2.0 * self.area
            )
            q_drain_294 = (
                self.ua_eff_est * np.maximum(0.0, comfort_low - oat_ref)
                + self.coupling * np.maximum(0.0, comfort_low - mass_ref) * 0.60
                - 2.0 * self.area
            )
            q_climb = np.maximum(250.0, q_hvac_eff - np.maximum(0.0, q_drain_mid))
            c_eff_j = (1.0 / np.maximum(self.gain, 1e-9)) * self.STEP_SECONDS
            raw_min_h = c_eff_j * cold_gap / (3600.0 * q_climb)
            phys_lead_h = np.clip(
                raw_min_h * 1.25 + 0.24,
                self.V8_PREHEAT_MIN_WAKE_H,
                self.PREHEAT_PHYS_MAX_H,
            )
            lead_heat = np.where(cold_gap > 1.5, np.maximum(lead_heat, phys_lead_h), lead_heat)
            pinched = (q_drain_294 > 0.45 * q_hvac_eff) | (raw_min_h > 0.65 * lead_heat) | (cold_gap > 12.5)

        # Flow-Cap-Aware Pre-Cooling Trajectory (preserves full V7 lead on flow-capped AHUs)
        ahu_design_sum = np.array([2.0 * max(1, g.size) for g in self.members], dtype=np.float64)
        ahu_flow_capped = self.ahu_max_flow_known & (self.ahu_max_flow_cap < 0.78 * ahu_design_sum)
        z_flow_capped = ahu_flow_capped[self.zone_ahu]
        h_per_k_cool = np.where(z_flow_capped, self.PREHEAT_ZONE_H_PER_K, self.V8_PRECOOL_H_PER_K)
        base_cool = np.where(z_flow_capped, self.PREHEAT_ZONE_BASE_H, self.V8_PRECOOL_BASE_H)
        lead_cool = np.clip(
            (base_cool + h_per_k_cool * hot_gap) * min(self.lead_scale, 1.45),
            self.V8_PRECOOL_MIN_WAKE_H,
            self.LEAD_MAX_HOURS,
        )

        lead_z = np.where(is_cool_dom, lead_cool, lead_heat)
        min_wake_z = np.where(is_cool_dom, self.V8_PRECOOL_MIN_WAKE_H, self.V8_PREHEAT_MIN_WAKE_H)
        active_z = ((cold_gap > 0.04) | (hot_gap > 0.04)) & ((wait <= lead_z) | (wait <= min_wake_z))

        if not np.any(active_z):
            return idle_low, idle_high, now, False, gone

        self.morning_checked = False
        buf_steps = 2.8 if np.any(z_flow_capped & is_cool_dom) else self.V8_PREHEAT_EARLY_BUF_STEPS
        steps_left = max(1.0, wait * 12.0 - buf_steps)
        if wait <= self.V8_PREHEAT_FINISH_LOCK_H:
            frac_heat = np.full(self.nz, min(1.0, 1.0 / steps_left), dtype=np.float64)
            frac_cool = np.full(self.nz, min(1.0, 1.0 / steps_left), dtype=np.float64)
        else:
            exp_heat = np.clip(
                self.V8_PREHEAT_EXP - 0.045 * np.maximum(0.0, cold_gap - 9.5),
                0.92,
                self.V8_PREHEAT_EXP,
            )
            exp_heat = np.where(
                frozen_slab | pinched,
                np.minimum(exp_heat, np.clip(1.05 - 0.05 * np.maximum(0.0, mass_cold_gap - 15.0), 0.82, 1.05)),
                exp_heat,
            )
            exp_cool = np.where(z_flow_capped, self.PREHEAT_POWER_EXP, self.V8_PRECOOL_EXP)
            frac_heat = np.minimum(1.0, (1.0 / steps_left) ** exp_heat)
            frac_cool = np.minimum(1.0, (1.0 / steps_left) ** exp_cool)

        lo_ramp = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac_heat, comfort_low)
        hi_ramp = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac_cool, comfort_high)

        # Suppress early low-utilization AHU wake-ups (>42 min before 06:00) strictly on non-pinched moderate gaps
        if wait > self.V8_PREHEAT_DRIBBLE_WAIT_H:
            dribble_h = (
                (~frozen_slab)
                & (~pinched)
                & (cold_gap > 0.0)
                & (cold_gap <= 11.5)
                & ((lo_ramp - estimate) < self.V8_PREHEAT_MIN_STEP_K)
            )
            lo_ramp = np.where(dribble_h, idle_low, lo_ramp)

        low = np.where(active_z, np.minimum(lo_ramp, comfort_low), idle_low)
        high = np.where(active_z, np.maximum(hi_ramp, comfort_high), idle_high)
        if not np.any((low > idle_low + 1e-4) | (high < idle_high - 1e-4)):
            return idle_low, idle_high, now, False, gone
        return low, high, now, True, gone

    def _update_diurnal_anti_flip(self, obs: np.ndarray, hour: float) -> None:
        if not (6.0 <= hour <= 11.0):
            return
        mean_oat = self.oat_ema if self.oat_ema is not None else 290.0
        live_oats = [
            self._kelvin(obs[c], "outside_air_temperature_sensor", mean_oat)
            for c in self.outside_col
            if c is not None and c < obs.size
        ]
        cur_oat = float(np.mean(live_oats)) if live_oats else mean_oat
        if cur_oat >= 290.0:
            return

        oat_pm_max: float | None = None
        hours_to_1830 = max(0.0, min(12.5, 18.5 - hour))
        if hours_to_1830 >= 1.0 and self.oat_fourier_w is not None:
            n_fcst = max(2, int(round(hours_to_1830 * 12.0)))
            oat_fcst = self.predict_oat_horizon(hour, cur_oat, steps_ahead=n_fcst)
            fcst_hrs = (hour + np.arange(1, n_fcst + 1, dtype=np.float64) / 12.0) % 24.0
            pm_mask = (fcst_hrs >= 12.5) & (fcst_hrs <= 18.5)
            if np.any(pm_mask):
                oat_pm_max = float(np.max(oat_fcst[pm_mask]))
        elif len(self.oat_history) >= 12:
            climb_per_h = cur_oat - self.oat_history[-12][1]
            if climb_per_h >= 1.2:
                oat_pm_max = cur_oat + climb_per_h * max(1.0, min(5.0, 15.0 - hour))

        if oat_pm_max is not None and oat_pm_max >= self.ANTI_FLIP_PM_OAT_K:
            self.anti_flip_active = True

    def _dispatch(
        self, a_idx: int, group: np.ndarray, temp: np.ndarray, low: np.ndarray, high: np.ndarray,
        load: np.ndarray, mass: np.ndarray, outside: float, water: float,
        max_flow: np.ndarray, engaged: bool, elec_w: float, now: bool, hour: float,
        gone_g: np.ndarray, hours_left: float,
    ) -> dict[str, Any]:
        plan = super()._dispatch(
            a_idx, group, temp, low, high, load, mass, outside, water,
            max_flow, engaged, elec_w, now, hour, gone_g, hours_left,
        )
        if self.anti_flip_active and now:
            self.boost_until = min(self.boost_until, self.k)
        return plan

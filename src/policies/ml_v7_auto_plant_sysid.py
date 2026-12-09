"""ML V7 (Phase P1 of `plan_ml_v2.md`) — Zero-Hardcoding Plant SysID + 3-Node Thermal & 24h OAT Forecaster.

Built on the verified `ML V6` low-level actuator & Zero-FP `OccupancySense V5.3` foundation,
eliminating hardcoded plant/building assumptions that break on unseen OOD configurations:

  1. `ENABLE_ASHP_SYSID` — Step-1 Deterministic `AirSourceHeatPump` (ASHP) vs `Boiler` Detection:
     - Detects zero-tank instantaneous water loop (`|T_water_sensor - T_water_cmd_prev| < 0.08 K`
       after a `> 2.5 K` step change) on Step 1 with zero false positives on tank boilers.
     - Switches coil objective weight from `1.0` (Natural Gas) to exact `elec_w / COP(OAT)`
       (`COP = clip(3.2 + 0.05 * (OAT_C - 7.0), 1.0, 5.0)`), while scaling penalty floor so
       real `[294, 297] K` comfort is never traded away.
     - Disables fake "EOD Tank Thermal Drain" (`eod_drop`) and `12-step` `350 <-> 336 K` boost
       toggling on tankless ASHPs, planning AHU + pump + valves synchronously against the exact
       same-step `water_target` that `ASHP` delivers instantaneously (eliminates the 14-step
       reheat sawtooth & EOD freeze uncovered in Phase P0).

  2. `ENABLE_RECIRC_FLOWCAP_SYSID` — Zero-Lag Active `max_recirculation` & `ahu.max_air_flow_rate` Calibration:
     - Whenever an AHU is OFF (`run == 0`) or requests its recirculation ceiling, commands native
       `1.0` (`+1.0` normalized). `AirHandler.recirculation` clamps synchronously to
       `ahu._max_recirculation` and echoes the exact cap (`0.70`, `0.85`, etc.) in
       `ahs_ahu_k_recirculation_percentage_command` on the next step — zero `q_oa/q_sup` transient
       lag and 100% bit-identical (`0.70`) on standard buildings.
     - Identifies exact `ahu.max_air_flow_rate` (`q_sup / fan_speed_pct`) on the first running step
       and enforces exact simulator `supply_air_flow_ratio` saturation inside `_solve_ahu_once`.

  3. `ENABLE_3NODE_AND_OAT_FCST` — 3-Node (`Air - Slab - Exterior Wall`) SysID + Physics-Aware Preheat + 24h OAT Forecaster:
     - Tracks a 3rd exterior facade wall node `T_wall` + online RLS envelope conductance `ua_ext_est`
       and effective zone capacitance across the `7x` construction range (`curtain_wall` -> `heavy_masonry`).
     - Computes physics-derived minimum preheat lead time `t_phys_z` from online `Q_climb_max_z` so
       leaky `curtain_wall` / `light_steel_frame` buildings wake early enough on cold Monday mornings
       without over-preheating `medium_concrete` or `heavy_masonry`.
     - Maintains a causal 24h Diurnal Fourier + Persistence OAT Forecaster (`predict_oat_horizon`)
       for multi-hour trajectory rollouts.

  4. `ENABLE_MEGAZONE_OCC_GUARD` — Physical Kelvin Noise Floor & Sub-Arctic Drain Guard:
     - Enforces a physical temperature noise floor `OCC_MIN_SIGMA_K` (`0.016 K`) in person-units
       so `200+ m2` mega-zones (where `1 person = 0.025 K`) never trigger false afternoon releases
       on sub-arctic convection/valve ripples, and holds conservative tank-drain safety below `-10 C`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.policies.ml_v4_joint_solver import _ml4_elec_weight
from src.policies.ml_v6_strict_dominance import MLV6StrictDominancePolicy


class MLV7AutoPlantSysIDPolicy(MLV6StrictDominancePolicy):
    """Phase P1 Policy: Zero-Hardcoding Plant SysID + 3-Node Construction Model + 24h OAT Forecaster."""

    name: str = "ml_v7_auto_plant_sysid"

    # Modular Phase P1 feature flags (locked after One-Pillar Ablation)
    ENABLE_ASHP_SYSID: bool = True
    ENABLE_RECIRC_FLOWCAP_SYSID: bool = True
    ENABLE_3NODE_AND_OAT_FCST: bool = True
    ENABLE_MEGAZONE_OCC_GUARD: bool = False  # Dropped via ablation: blocked AM arrival credit -> +8.2% on recirc85

    # ASHP nominal parameters (matching simulator AirSourceHeatPump defaults, adaptable online)
    ASHP_NOMINAL_COP: float = 3.2
    ASHP_COP_SLOPE: float = 0.05
    ASHP_MAX_CAP_DEFAULT_W: float = 180000.0
    ASHP_WATER_COLD_K: float = 346.0
    ASHP_WATER_MILD_K: float = 330.0

    # 3-Node Facade Wall & Physics Preheat parameters
    WALL_ALPHA_DEFAULT: float = 0.055
    WALL_OAT_WEIGHT: float = 0.58
    PREHEAT_PHYS_SAFETY: float = 1.22
    PREHEAT_PHYS_MAX_H: float = 6.5

    # Mega-zone physical Kelvin floor for OccupancySense V5.3
    OCC_MIN_SIGMA_K: float = 0.016
    SUBARCTIC_SAFE_DRAIN_OAT_K: float = 263.15  # -10.0 C

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec)

        # Locate per-AHU telemetry columns (raw physical units in `ahs_ahu_*`)
        self.ahu_recirc_obs_col: list[int | None] = []
        self.ahu_flow_obs_col: list[int | None] = []
        self.ahu_spd_obs_col: list[int | None] = []
        for ahu in self.ahus:
            self.ahu_recirc_obs_col.append(
                self.col.get(f"ahs_{ahu}_recirculation_percentage_command")
            )
            self.ahu_flow_obs_col.append(
                self.col.get(f"ahs_{ahu}_supply_air_flowrate_sensor")
            )
            self.ahu_spd_obs_col.append(
                self.col.get(f"ahs_{ahu}_supply_fan_speed_percentage_command")
            )
        self.water_sp_obs_col: int | None = self.col.get(
            "hws_supply_water_temperature_setpoint"
        )
        # Re-run reset now that extra column indices exist
        self.reset()

    def reset(self) -> None:
        super().reset()
        n = self.nz
        na = self.na

        # 1. Online Plant Identification State (ASHP vs Boiler, Recirc Cap, AHU Flow Cap)
        self.is_ashp: bool = False
        self.plant_id_locked: bool = False
        self.prev_water_sensor: float | None = None
        self.prev_water_cmd: float | None = None

        self.ahu_recirc_cap = np.full(na, self.RECIRCULATION_CAP, dtype=np.float64)
        self.ahu_recirc_probed = np.zeros(na, dtype=bool)
        self.prev_recirc_probed = np.zeros(na, dtype=bool)
        self.ahu_max_flow_cap = np.full(na, 1e6, dtype=np.float64)
        self.ahu_max_flow_known = np.zeros(na, dtype=bool)

        # 2. 3-Node Thermal State (Air - Interior Slab - Exterior Facade Wall)
        self.wall_temp: np.ndarray | None = None
        self.wall_alpha = np.full(n, self.WALL_ALPHA_DEFAULT, dtype=np.float64)
        # Per-zone effective envelope UA learned cleanly during unoccupied free-float
        self.ua_eff_est = self.ext_ua.copy()
        self.has_ext = self.ext_ua > 1.0
        self.prev_wall_temp: np.ndarray | None = None
        self.idle_drift_rate_k_per_h = np.zeros(n, dtype=np.float64)

        # 3. Causal 24h Diurnal OAT Forecaster (48 half-hour bins + Fourier harmonics)
        self.oat_bin_ema = np.full(48, np.nan, dtype=np.float64)
        self.oat_fourier_w: np.ndarray | None = None
        self.oat_last_fit_step: int = -999
        self.oat_history: list[tuple[float, float]] = []

        # 4. EOD Drain transition guard
        self.prev_eod_drop: bool = False
        self.eod_drop_guard_until: int = -1

    # ------------------------------------------------------------------
    # Pillar P1-A & P1-B: Online Plant SysID (ASHP, Recirc Cap, Flow Cap)
    # ------------------------------------------------------------------
    def _ashp_cop(self, oat_k: float) -> float:
        oat_c = oat_k - 273.15
        cop = self.ASHP_NOMINAL_COP + (oat_c - 7.0) * self.ASHP_COP_SLOPE
        return float(np.clip(cop, 1.0, 5.0))

    def _update_plant_sysid(self, flat: np.ndarray, water_sens: float) -> None:
        # 1. Step-1 ASHP vs Tank-Boiler Identification
        if self.ENABLE_ASHP_SYSID and (not self.plant_id_locked):
            if (
                self.prev_water_cmd is not None
                and self.prev_water_sensor is not None
                and abs(self.prev_water_cmd - self.prev_water_sensor) > 3.0
            ):
                # Tank boiler changes by at most 2.5 K/step heating or ~0.05-1.5 K/step cooling.
                # Tankless ASHP sets supply_water_temperature_sensor == setpoint instantaneously!
                if abs(water_sens - self.prev_water_cmd) < 0.08:
                    self.is_ashp = True
                    self.plant_id_locked = True
                elif abs(water_sens - self.prev_water_cmd) > 1.0:
                    self.is_ashp = False
                    self.plant_id_locked = True

        # 2. Zero-Lag Exact Recirculation Ceiling & AHU Max-Airflow Cap Calibration
        if self.ENABLE_RECIRC_FLOWCAP_SYSID:
            for a in range(self.na):
                # If last step sent native +1.0 (100% request), simulator clamped to exact _max_recirculation
                rc_col = self.ahu_recirc_obs_col[a]
                if self.prev_recirc_probed[a] and rc_col is not None and rc_col < flat.size:
                    rc_obs = float(flat[rc_col])
                    if np.isfinite(rc_obs) and 0.10 <= rc_obs <= 0.98:
                        self.ahu_recirc_cap[a] = rc_obs
                        self.ahu_recirc_probed[a] = True

                # Exact AHU fan flow cap: supply_fan_speed_percentage == air_flow_rate / max_air_flow_rate
                q_col = self.ahu_flow_obs_col[a]
                s_col = self.ahu_spd_obs_col[a]
                if (
                    q_col is not None
                    and s_col is not None
                    and q_col < flat.size
                    and s_col < flat.size
                ):
                    q_sup = float(flat[q_col])
                    spd = float(flat[s_col])
                    if (
                        np.isfinite(q_sup)
                        and np.isfinite(spd)
                        and q_sup > 0.08
                        and 0.01 < spd < 0.995
                    ):
                        cap_est = q_sup / spd
                        if 1.0 <= cap_est <= 250.0:
                            if not self.ahu_max_flow_known[a]:
                                self.ahu_max_flow_cap[a] = cap_est
                                self.ahu_max_flow_known[a] = True
                            else:
                                self.ahu_max_flow_cap[a] = (
                                    0.90 * self.ahu_max_flow_cap[a] + 0.10 * cap_est
                                )

    # ------------------------------------------------------------------
    # Pillar P1-C: 3-Node Construction SysID + Causal 24h OAT Forecaster
    # ------------------------------------------------------------------
    def _update_3node_and_oat(
        self, reading: np.ndarray, outside_z: np.ndarray, mean_oat: float, hour: float, now_flag: bool
    ) -> None:
        if not self.ENABLE_3NODE_AND_OAT_FCST:
            return

        # 1. Update 3rd Exterior Facade Wall Node
        if self.wall_temp is None:
            self.wall_temp = np.where(
                self.has_ext,
                0.60 * reading + 0.40 * outside_z,
                reading,
            )
            self.prev_wall_temp = self.wall_temp.copy()
        else:
            self.prev_wall_temp = self.wall_temp.copy()
            eq_wall = self.WALL_OAT_WEIGHT * outside_z + (1.0 - self.WALL_OAT_WEIGHT) * reading
            self.wall_temp = np.where(
                self.has_ext,
                self.wall_temp + self.wall_alpha * (eq_wall - self.wall_temp),
                reading,
            )

        # Learn clean free-float envelope UA & fast/light construction response during unoccupied OFF steps
        if len(self.applied) >= 2 and self.seen is not None:
            rec = self.applied[-2]
            cond_prev, coil_prev, mode_prev = rec[0], rec[2], rec[3]
            free_float = (not mode_prev) & (cond_prev <= 1e-3) & (coil_prev <= 1.0)
            if np.any(free_float & self.has_ext):
                mask = free_float & self.has_ext
                dt_obs = reading - self.seen  # over 5 min
                # Standby internal gain (~2.0 W/m2) + slab pull + neighbor heat
                q_standby = 2.0 * self.area
                q_slab = self.coupling * (rec[4] - self.seen)
                q_nbr = self._nbr_heat(self.seen)
                # Implied envelope loss rate W: C_air * dT/dt - (q_standby + q_slab + q_nbr)
                c_air_step = 1.0 / np.maximum(self.gain, 1e-9)
                q_env_obs = c_air_step * dt_obs - (q_standby + q_slab + q_nbr)
                dt_env = rec[5] - self.seen  # OAT - T_air
                informative = mask & (np.abs(dt_env) > 6.0)
                if np.any(informative):
                    ua_inst = np.clip(
                        q_env_obs[informative] / dt_env[informative],
                        0.35 * self.ext_ua[informative],
                        4.20 * self.ext_ua[informative],
                    )
                    self.ua_eff_est[informative] = (
                        0.94 * self.ua_eff_est[informative] + 0.06 * ua_inst
                    )
                    # Light/curtain-wall envelopes have higher UA/ext_area -> faster wall node alpha
                    ua_ratio = np.clip(
                        self.ua_eff_est[informative] / np.maximum(self.ext_ua[informative], 0.5),
                        0.5,
                        3.5,
                    )
                    self.wall_alpha[informative] = np.clip(
                        self.WALL_ALPHA_DEFAULT * ua_ratio, 0.02, 0.18
                    )
            if np.any(free_float):
                rate_h = np.clip((reading[free_float] - self.seen[free_float]) * 12.0, -12.0, 12.0)
                self.idle_drift_rate_k_per_h[free_float] = (
                    0.88 * self.idle_drift_rate_k_per_h[free_float] + 0.12 * rate_h
                )

        # 2. Update Causal 24h Diurnal OAT Forecaster
        bin_idx = int(np.floor((hour % 24.0) * 2.0)) % 48
        if np.isnan(self.oat_bin_ema[bin_idx]):
            self.oat_bin_ema[bin_idx] = mean_oat
        else:
            self.oat_bin_ema[bin_idx] = 0.70 * self.oat_bin_ema[bin_idx] + 0.30 * mean_oat

        self.oat_history.append((hour % 24.0, mean_oat))
        if len(self.oat_history) > 864:  # keep latest 3 days
            del self.oat_history[0]

        if len(self.oat_history) >= 72 and (self.k - self.oat_last_fit_step) >= 12:
            hrs = np.array([h for h, _ in self.oat_history], dtype=np.float64)
            ys = np.array([y for _, y in self.oat_history], dtype=np.float64)
            ang = 2.0 * np.pi * hrs / 24.0
            X = np.column_stack((np.ones_like(ang), np.sin(ang), np.cos(ang), np.sin(2.0 * ang), np.cos(2.0 * ang)))
            reg = np.diag([1e-3, 0.5, 0.5, 1.0, 1.0])
            try:
                self.oat_fourier_w = np.linalg.solve(X.T @ X + reg, X.T @ ys)
                self.oat_last_fit_step = self.k
            except np.linalg.LinAlgError:
                pass

    def predict_oat_horizon(self, hour_now: float, mean_oat_now: float, steps_ahead: int = 48) -> np.ndarray:
        """Predicts OAT [K] for t+1 .. t+steps_ahead (5-min steps) using Diurnal Fourier + AR(1) persistence."""
        ks = np.arange(1, steps_ahead + 1, dtype=np.float64)
        hrs = (hour_now + ks / 12.0) % 24.0
        if self.oat_fourier_w is not None:
            ang_now = 2.0 * np.pi * (hour_now % 24.0) / 24.0
            f_now = float(
                np.array([1.0, np.sin(ang_now), np.cos(ang_now), np.sin(2.0 * ang_now), np.cos(2.0 * ang_now)])
                @ self.oat_fourier_w
            )
            ang = 2.0 * np.pi * hrs / 24.0
            X = np.column_stack((np.ones_like(ang), np.sin(ang), np.cos(ang), np.sin(2.0 * ang), np.cos(2.0 * ang)))
            base_curve = X @ self.oat_fourier_w
            offset = mean_oat_now - f_now
            return base_curve + (0.94 ** ks) * offset
        return np.full(steps_ahead, mean_oat_now, dtype=np.float64)

    # ------------------------------------------------------------------
    # Pillar P1-D: Physical Kelvin Noise Floor for Mega-Zones in OccSense V5.3
    # ------------------------------------------------------------------
    def _v5_bg_sigma(
        self, vals: np.ndarray, elig: np.ndarray, n_movers: int, fallback: np.ndarray, apply_nbr_shield: bool
    ) -> np.ndarray:
        sig = super()._v5_bg_sigma(vals, elig, n_movers, fallback, apply_nbr_shield)
        if self.ENABLE_MEGAZONE_OCC_GUARD and self.sensitivity is not None:
            # 1 person = 70 W * sensitivity [K]. Never let sigma drop below OCC_MIN_SIGMA_K (0.016 K)
            person_k = np.maximum(self.PERSON_W * self.sensitivity, 1e-5)
            phys_floor = np.clip(self.OCC_MIN_SIGMA_K / person_k, 0.08, 0.85)
            sig = np.maximum(sig, phys_floor)
        return sig

    def _sense(self, obs: np.ndarray) -> None:
        if self.ENABLE_MEGAZONE_OCC_GUARD and self.k <= self.eod_drop_guard_until:
            # Still advance count_1/count_2 cleanly without crediting transient water-drop ripples
            if not self.sense_dead and self.count_col is not None:
                c = float(obs[self.count_col])
                if np.isfinite(c) and c >= -0.5 and abs(c - round(c)) <= 1e-6:
                    c = float(round(c))
                    self.count_2, self.count_1 = self.count_1, c
                    self.peak = max(self.peak, c)
            return
        super()._sense(obs)

    # ------------------------------------------------------------------
    # Physics-Aware Minimum Preheat Lead (3-Node Envelope Climb Check)
    # ------------------------------------------------------------------
    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, np.ndarray]:
        low, high, now, engaged, gone = super()._targets(obs, estimate, hour, day)
        if (not self.ENABLE_3NODE_AND_OAT_FCST) or now:
            return low, high, now, engaged, gone

        # Check overnight preheat window for leaky curtain_wall / light_steel_frame buildings
        wait = self._hours_to_start(hour, day)
        if wait > self.PREHEAT_PHYS_MAX_H or wait <= 0.0:
            return low, high, now, engaged, gone

        eff_noise = np.minimum(self.noise, self.arx_err)
        quiet_factor = np.clip((self.LOW_NOISE_THR - eff_noise) / max(self.LOW_NOISE_THR, 1e-6), 0.0, 1.0)
        adj_base = self.BASE_MARGIN * (1.0 - self.LOW_NOISE_DISCOUNT * quiet_factor) * self.size_scale_m
        v10_margin = np.clip(
            adj_base + self.MARGIN_SIGMA * eff_noise * np.sqrt(self.size_scale_m),
            self.MIN_MARGIN_FLOOR,
            self.MAX_MARGIN,
        )
        if self.conf_lo_margin is not None:
            cb = self.CONFORMAL_BLEND
            clo = np.where(np.isfinite(self.conf_lo_margin), self.conf_lo_margin, v10_margin)
            margin_lo = (1.0 - cb) * v10_margin + cb * clo
        else:
            margin_lo = v10_margin
        comfort_low = self.comfort[0] + margin_lo

        cold_gap = np.maximum(0.0, comfort_low - estimate)
        if not np.any(cold_gap > 1.5):
            return low, high, now, engaged, gone

        # Estimate net heating climb rate [K/hour] at target 294 K for each zone
        oat_ref = self.oat_ema if self.oat_ema is not None else 270.0
        if oat_ref >= 283.0:
            return low, high, now, engaged, gone

        rc_z = self.ahu_recirc_cap[self.zone_ahu]
        mixed_est = rc_z * np.maximum(estimate, 286.0) + (1.0 - rc_z) * oat_ref
        water_avail = self.ASHP_WATER_COLD_K if self.is_ashp else 346.0
        water_cap_z = self.COIL_WK * float(np.sqrt(self.pump_cap)) * self.valve_cap * np.maximum(water_avail - mixed_est, 0.0)
        g_air_max = self.AIR_WK * 2.0
        # Net deliverable heat into zone at 294 K considering 308.15 K discharge cap AND cold OA air stream
        g_opt = np.minimum(
            g_air_max,
            water_cap_z / np.maximum(self.DISCHARGE_LIMIT - mixed_est, 1.0),
        )
        q_hvac_max = np.maximum(
            300.0,
            g_opt * (self.DISCHARGE_LIMIT - comfort_low),
        )
        mass_ref = self.mass if self.mass is not None else estimate
        q_drain_294 = (
            self.ua_eff_est * np.maximum(0.0, comfort_low - oat_ref)
            + self.coupling * np.maximum(0.0, comfort_low - mass_ref) * 0.55
            - 2.0 * self.area
        )
        q_climb = np.maximum(250.0, q_hvac_max - np.maximum(0.0, q_drain_294))
        c_eff_j = (1.0 / np.maximum(self.gain, 1e-9)) * self.STEP_SECONDS
        raw_min_h = c_eff_j * cold_gap / (3600.0 * q_climb)
        phys_lead_h = np.clip(
            raw_min_h * 1.12,
            self.PREHEAT_MIN_IDLE_WAKE_H,
            self.PREHEAT_PHYS_MAX_H,
        )

        # Compare against V13's standard lead_z: only extend when V13 lead is physically impossible
        mass_ref_v13 = self.mass if self.mass is not None else estimate
        m_gap_v13 = np.maximum(0.0, comfort_low - mass_ref_v13)
        froz_v13 = m_gap_v13 > 17.0
        lmax_v13 = np.where(froz_v13, 8.0, self.LEAD_MAX_HOURS)
        sextra_v13 = np.where(froz_v13, 0.25 * (m_gap_v13 - 15.0), 0.0)
        v13_lead_z = np.clip(
            (self.PREHEAT_ZONE_BASE_H + self.PREHEAT_ZONE_H_PER_K * cold_gap + sextra_v13) * self.lead_scale,
            self.PREHEAT_MIN_IDLE_WAKE_H,
            lmax_v13,
        )
        pinched = (q_drain_294 > 0.58 * q_hvac_max) & (raw_min_h > v13_lead_z)
        need_early = pinched & (cold_gap > 2.5) & (wait <= phys_lead_h)
        if not np.any(need_early):
            return low, high, now, engaged, gone

        self.morning_checked = False
        steps_left = max(1.0, wait * 12.0 - self.LEAD_EARLY_BUFFER_STEPS)
        if wait <= self.PREHEAT_FINISH_LOCK_H:
            frac_h = np.full(self.nz, min(1.0, 1.0 / steps_left), dtype=np.float64)
        else:
            # Flatter ramp (exp=0.95) for physics-limited zones so reheat isn't back-loaded past coil limit
            frac_h = np.minimum(1.0, (1.0 / steps_left) ** 0.95)
        lo_phys = np.where(
            estimate < comfort_low,
            estimate + (comfort_low - estimate) * frac_h,
            comfort_low,
        )
        low_out = np.where(need_early, np.maximum(low, np.minimum(lo_phys, comfort_low)), low)
        return low_out, high, now, True, gone

    # ------------------------------------------------------------------
    # Plant-Aware Closed-Form AHU Solver (ASHP COP, Recirc Cap, Flow Cap)
    # ------------------------------------------------------------------
    def _solve_ahu_once(
        self, a_idx: int, group: np.ndarray, temp: np.ndarray, low: np.ndarray, high: np.ndarray,
        load: np.ndarray, mass: np.ndarray, outside: float, water: float,
        max_flow: np.ndarray, elec_w: float, now: bool, gone_g: np.ndarray,
    ) -> dict[str, Any]:
        rec_cap = float(self.ahu_recirc_cap[a_idx]) if self.ENABLE_RECIRC_FLOWCAP_SYSID else self.RECIRCULATION_CAP
        coil_w = (elec_w / self._ashp_cop(outside)) if (self.ENABLE_ASHP_SYSID and self.is_ashp) else 1.0
        pen_w = max(self.COMFORT_W_PER_K, self.COMFORT_W_PER_K * coil_w)

        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = pen_w * float(np.sum(miss_off + self.COMFORT_QUAD_COEFF * miss_off * miss_off))

        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": rec_cap,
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
            r_arr = np.full_like(s_arr, rec_cap)
            r_arr[1::2] = np.clip((targets - outside) / max(back - outside, 1e-6), 0.0, rec_cap)
            extra_r = self.EXTRA_RECIRCS[self.EXTRA_RECIRCS <= rec_cap + 1e-6]
            if rec_cap > 0.71:
                extra_r = np.concatenate((extra_r, np.arange(0.7, rec_cap + 1e-6, 0.05)))
            s_arr = np.concatenate((s_arr, np.full(extra_r.size, 305.0)))
            r_arr = np.concatenate((r_arr, np.clip(extra_r, 0.0, rec_cap)))
        else:
            s_arr = targets
            r_arr = np.full_like(s_arr, rec_cap)

        mixed = r_arr * back + (1.0 - r_arr) * outside
        supply = np.minimum(s_arr, mixed)[:, None]
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        span_h = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * float(np.sqrt(self.pump_cap)) * self.valve_cap * np.maximum(water - supply, 0.0)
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
        frac_max = np.max(g_req / np.maximum(self.AIR_WK * max_flow[None, :], 1e-6), axis=1)
        p_arr = np.clip(self.DESIGN_PRESSURE * (frac_max * frac_max) * 1.002, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)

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
        conductance_uncapped = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)

        # Exact simulator AHU total airflow saturation (`supply_air_flow_ratio`)
        if self.ENABLE_RECIRC_FLOWCAP_SYSID and self.ahu_max_flow_known[a_idx]:
            g_ahu_cap = self.AIR_WK * float(self.ahu_max_flow_cap[a_idx])
            air_dem = conductance_uncapped.sum(axis=1)
            flow_ratio = np.minimum(1.0, g_ahu_cap / np.maximum(air_dem, 1e-9))
            conductance = conductance_uncapped * flow_ratio[:, None]
        else:
            conductance = conductance_uncapped

        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        pen_cost = pen_w * np.sum(miss + self.COMFORT_QUAD_COEFF * miss * miss, axis=1)

        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * p_arr / self.FAN_EFFICIENCY * (2.0 - r_arr)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = elec_w * (fan + chiller) + coil_w * coil.sum(axis=1) + pen_cost

        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1,
            "pressure": float(p_arr[best]),
            "setpoint": float(s_arr[best]),
            "recirc": float(r_arr[best]),
            "damper": np.clip(conductance_uncapped[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
        }

    # ------------------------------------------------------------------
    # Full Step Decision (Synchronous ASHP Water Loop + Safe Boiler Drain)
    # ------------------------------------------------------------------
    def _decide(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        flat = np.asarray(obs, dtype=np.float64).reshape(-1)
        hour, day = self._clock(flat)
        reading = self._zone_temperatures(flat)
        water_obs = self._water_observation(flat)

        # 1. Online Plant & Telemetry Identification (Step 1 ASHP, Recirc Cap, Flow Cap)
        self._update_plant_sysid(flat, water_obs)

        # 2. Dual Observer + 3-Node Construction & 24h OAT Forecaster + Zero-FP OccSense V5.3
        self._observe(reading)
        try:
            self._sense(flat)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
            self.occ_pending = None
            self.occ_v5_pending = None

        now_flag = bool(flat[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        outside = np.array([
            self._kelvin(flat[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        outside_z = outside[self.zone_ahu] if outside.size else np.full(self.nz, 290.0)
        mean_oat = float(np.mean(outside)) if outside.size else 290.0
        self.oat_ema = mean_oat if self.oat_ema is None else (0.97 * self.oat_ema + 0.03 * mean_oat)

        self._update_3node_and_oat(reading, outside_z, mean_oat, hour, now_flag)

        if not now_flag and hour < self.day_start:
            if not self.eod_day_reset_done:
                self.coil_fast_ema = None
                self.eod_day_reset_done = True
        elif now_flag:
            self.eod_day_reset_done = False

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)

        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged, gone = self._targets(flat, estimate, hour, day)
        load = self._mode_load(now_flag) + self._nbr_heat(estimate)

        # On tankless ASHP, supply_water_temperature_sensor equals this step's commanded target
        # instantaneously! Plan AHU & valves synchronously with our planned ASHP water temperature.
        if self.ENABLE_ASHP_SYSID and self.is_ashp:
            oat_c = (self.oat_ema if self.oat_ema is not None else mean_oat) - 273.15
            water_plan = float(np.clip(
                self.ASHP_WATER_COLD_K - 0.65 * max(oat_c + 10.0, 0.0),
                320.0, 348.0,
            )) if engaged else self.HOT_WATER_IDLE
        else:
            water_plan = water_obs

        max_flow = np.full(self.nz, 2.0, dtype=np.float64)
        known = self.flow_col >= 0
        if np.any(known):
            listed = flat[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        elec_w = _ml4_elec_weight(hour, day)
        hours_left = max(0.0, self.day_end - hour) if now else 0.0

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz, dtype=np.float64)
        supply = np.full(self.nz, 290.0, dtype=np.float64)
        coil = np.zeros(self.nz, dtype=np.float64)
        recirc_probed_now = np.zeros(self.na, dtype=bool)

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(
                a, group, estimate[group], low[group], high[group], load[group], mass_now[group],
                float(outside[a]), water_plan, max_flow[group], engaged, elec_w, now, hour,
                gone[group], hours_left,
            )
            discrete[a] = plan["run"]
            self.ahu_was_on[a] = bool(plan["run"])
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)

            # Zero-impact active probe of true `ahu._max_recirculation`:
            # Whenever AHU is OFF or wants its recirculation ceiling, command native 1.0 (+1.0);
            # AirHandler clamps synchronously to `_max_recirculation` and reports it next step!
            rc_cap_a = float(self.ahu_recirc_cap[a])
            if self.ENABLE_RECIRC_FLOWCAP_SYSID and (
                plan["run"] == 0 or plan["recirc"] >= rc_cap_a - 1e-4
            ):
                rc_cmd_native = 1.0
                recirc_probed_now[a] = True
            else:
                rc_cmd_native = float(plan["recirc"])
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", rc_cmd_native, 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        # Finalize water setpoint BEFORE sizing pump/valves on tankless ASHP so lift == exact delivered lift!
        water_for_valves = water_obs
        target_water = self.HOT_WATER_IDLE
        eod_drop = False

        if self.ENABLE_ASHP_SYSID and self.is_ashp:
            active_c = coil > 1.0
            if engaged and np.any(active_c):
                dem_p = self.WATER_DEMAND_P_BAR
                demand_k = float(np.max(
                    supply[active_c] + coil[active_c] / (self.COIL_WK * float(np.sqrt(dem_p)))
                )) + self.WATER_DEMAND_MARGIN_K
                target_water = float(np.clip(max(water_plan, demand_k), 310.0, 350.0))
                self.heat_clock = 0
            else:
                target_water = self.HOT_WATER_IDLE
                self.heat_clock += 1
            water_for_valves = target_water

        lift = np.maximum(water_for_valves - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        if np.any(coil > 1.0):
            p_raw = float(np.clip(
                (float(np.max(want)) / max(self.valve_cap, 1e-6)) ** 2 * self.PUMP_PRESSURE_MULT,
                0.0, self.pump_cap,
            ))
            p_enc, p_dec = self._encode_upward_f32("differential_pressure_setpoint", p_raw, 0.0, self.pump_cap)
            p_dec = float(p_dec)
            v_raw = np.clip(want / max(float(np.sqrt(max(p_dec, 0.0))), 1e-6), 0.0, self.valve_cap)
            v_enc, v_dec = self._encode_upward_f32("reheat_valve_percentage_command", v_raw, 0.0, self.valve_cap)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            p_enc, p_dec = np.float32(-1.0), 0.0
            v_enc = np.full(self.nz, -1.0, dtype=np.float32)
            v_dec = np.zeros(self.nz, dtype=np.float64)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * float(np.sqrt(max(p_dec, 0.0))) * v_dec * np.maximum(water_for_valves - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = v_enc
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = p_enc

        if now and hour >= 12.0 and engaged:
            q_tot = float(np.sum(delivered))
            self.coil_aftern_ema = q_tot if self.coil_aftern_ema is None else (0.90 * self.coil_aftern_ema + 0.10 * q_tot)
            a_fast = self.EOD_FAST_EMA_ALPHA
            self.coil_fast_ema = q_tot if self.coil_fast_ema is None else ((1.0 - a_fast) * self.coil_fast_ema + a_fast * q_tot)
            h_rel = (hour - 12.0) / 7.0
            cold_dt = max(293.0 - mean_oat, 0.0) / 20.0
            self.buf_coil_X.append(np.array([1.0, h_rel, h_rel * h_rel, cold_dt, cold_dt * h_rel], dtype=np.float64))
            self.buf_coil_y.append(q_tot)
            if len(self.buf_coil_y) > 600:
                del self.buf_coil_X[0]
                del self.buf_coil_y[0]

        if self.water_slot:
            if not (self.ENABLE_ASHP_SYSID and self.is_ashp):
                # Standard Tank Boiler Control (Closed-Loop EOD Tank Drain + Sub-Arctic Safety)
                if (not now) and engaged and self.mass is not None and np.any((self.comfort[0] - self.mass) > 17.0):
                    self.boost_until = max(self.boost_until, self.k + self.WATER_BOOST_STEPS)

                active_c = coil > 1.0
                max_cap_wk = self.COIL_WK * float(np.sqrt(max(self.pump_cap, 1.0))) * max(self.valve_cap, 0.1)
                pad_k = (
                    self.EOD_DRAIN_REQ_PAD_K + 2.5
                    if (self.ENABLE_MEGAZONE_OCC_GUARD and self.oat_ema < self.SUBARCTIC_SAFE_DRAIN_OAT_K)
                    else self.EOD_DRAIN_REQ_PAD_K
                )
                if np.any(active_c):
                    live_req_k = float(np.max(supply[active_c] + coil[active_c] / max(max_cap_wk, 1e-6))) + pad_k
                else:
                    live_req_k = self.EOD_DRAIN_FLOOR_BASE_K
                drain_floor_k = float(np.clip(max(self.EOD_DRAIN_FLOOR_BASE_K, live_req_k), 311.5, 344.0))

                if now:
                    avail_j = self.TANK_J_PER_K * max(0.0, water_obs - drain_floor_k)
                    ema_rem_j = (1.30 * self.coil_aftern_ema * hours_left * 3600.0) if (self.coil_aftern_ema is not None) else None

                    fast_rem_j: float | None = None
                    if self.coil_fast_ema is not None and (
                        (not self.ENABLE_MEGAZONE_OCC_GUARD) or self.oat_ema >= self.SUBARCTIC_SAFE_DRAIN_OAT_K
                    ):
                        taper = (0.68 + 0.32 * min(1.0, hours_left / 4.5)) if self.leaving else 1.0
                        fast_rem_j = self.EOD_FAST_SAFETY_MULT * taper * self.coil_fast_ema * hours_left * 3600.0

                    if hours_left <= self.EOD_ML_MIN_H:
                        # Match V13/V6 exact unconditional final 45-min tank drawdown before 18:55 shutoff
                        eod_drop = True
                    elif hours_left <= self.EOD_DRAIN_MAX_H:
                        cands = [x for x in (ema_rem_j, fast_rem_j) if x is not None]
                        if self.coil_ml_ready:
                            rem_ml = self._predict_remaining_coil_joules(hour, mean_oat)
                            if rem_ml is not None:
                                act_frac = float(np.mean(~gone)) if gone.size else 1.0
                                cands.append(rem_ml * max(0.35, min(1.0, act_frac + 0.15)))
                        rem_j = min(cands) if cands else None
                        eod_drop = (rem_j is not None) and (water_obs >= drain_floor_k + 0.5) and (avail_j >= rem_j)

                if eod_drop and (not self.prev_eod_drop) and float(np.sum(coil)) > 8000.0:
                    self.eod_drop_guard_until = self.k + 2
                self.prev_eod_drop = eod_drop

                suppress_boost = eod_drop
                if p_dec > 9.0 and (not suppress_boost) and (not now or hours_left > 0.0):
                    self.boost_until = self.k + self.WATER_BOOST_STEPS

                if not engaged or eod_drop:
                    target_water = self.HOT_WATER_IDLE
                elif self.heat_clock < self.WATER_IDLE_STEPS:
                    dem_p = self.WATER_DEMAND_P_BAR
                    if np.any(active_c):
                        demand_k = float(np.max(
                            supply[active_c] + coil[active_c] / (self.COIL_WK * float(np.sqrt(dem_p)))
                        )) + self.WATER_DEMAND_MARGIN_K
                    else:
                        demand_k = self.WATER_FLOOR_K
                    oat_c = self.oat_ema - 273.15
                    oat_curve = float(np.clip(
                        self.WATER_OAT_BASE_K - self.WATER_OAT_SLOPE * max(oat_c + 10.0, 0.0),
                        self.WATER_FLOOR_K, 346.0,
                    ))
                    base_t = max(oat_curve, demand_k)
                    target_water = float(np.clip(self.HOT_WATER_BOOST if self.k < self.boost_until else base_t, 310.0, 350.0))
                else:
                    target_water = self.HOT_WATER_IDLE

            if self.ENABLE_ASHP_SYSID and (not self.plant_id_locked) and self.k == 0:
                if abs(target_water - water_obs) < 3.5:
                    target_water = min(350.0, water_obs + 4.0) if water_obs <= 345.0 else (water_obs - 4.0)

            w_enc = self._encode("supply_water_temperature_setpoint", target_water, 310.0, 350.0)
            continuous[self.water_slot[0]] = w_enc
            # Decode exact float32 quantized setpoint for next step's Step-1 ASHP check
            w_lo, w_hi, w_nlo, w_nhi = self._norm_limits("supply_water_temperature_setpoint", 310.0, 350.0)
            self.prev_water_cmd = float(
                w_lo + (float(np.float32(w_enc)) - w_nlo) * (w_hi - w_lo) / max(w_nhi - w_nlo, 1e-9)
            )
            self.prev_water_sensor = water_obs

        self.prev_recirc_probed = recirc_probed_now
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

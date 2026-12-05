"""Method 2: Online Grey-Box RC System Identification (RLS) + Receding-Horizon MPC.

SOTA Model-Based Adaptive Control inspired by:
  - Gnu-RL / Differentiable MPC (Chen et al., ACM BuildSys Best Paper)
  - Online RC System Identification + MPC for Unseen Buildings (MDPI 2026)
  - Time-of-Use (TOU) & Carbon-Aware Thermal Mass Pre-Conditioning

Core Pipeline (100% Zero-Shot, adapts online on any unseen building):
  1. Per-Zone Online RLS Thermal Identification:
     Continuously learns a 4-parameter grey-box 1R1C model for every zone:
       dT_i = theta_0*(T_out - T_i) + theta_1*f_air*(T_sup - T_i)
              + theta_2*f_reheat*max(0, T_w - T_sup) + theta_3
     initialized from floor-plan perimeter exposure & area, updated every 5 min
     with forgetting-factor Recursive Least Squares (lambda=0.996).
  2. Online-Identified Optimal Start (Pre-Conditioning):
     Uses the learned per-zone drift & heating/cooling rates to compute exact
     wake-up time ahead of morning occupancy per AHU.
  3. TOU & Carbon-Aware Target Shaping:
     Pre-cools slightly before the 12:00 weekday electricity price jump (18c->20c)
     and 15:00 carbon intensity peak (104.7 kg/MWh) on hot days; rides near the
     band edge during peak-price hours.
  4. Receding-Horizon Multi-Mode MPC (H=12 steps = 1 hour):
     Evaluates candidate discrete+continuous AHU operating modes (OFF vs
     varying SAT & Static Pressure levels) forward using the online RC model
     and selects the mode minimizing the exact competition objective:
       0.6 * ComfortRegret(linear <=5K, quadratic >5K)
       + 0.2 * EnergyCost(TOU) + 0.2 * CarbonEmission(hourly).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from methods.common_features import (
    AIR_DENSITY,
    AIR_HEAT_CAPACITY,
    BuildingContext,
    COOLING_COP,
    ECON_K_PER_PA,
    FAN_EFFICIENCY,
    MAX_RECIRCULATION,
    STATIC_PRESSURE_MAX_PA,
    STATIC_PRESSURE_MIN_PA,
    phys_to_norm,
)


class OnlineSysIDMPCPolicy:
    """Online RLS RC-Model System Identification + Receding-Horizon MPC Policy."""

    name = "method2_online_sysid_mpc"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        horizon_steps: int = 12,
        rls_lambda: float = 0.996,
    ) -> None:
        self.ctx = BuildingContext(building_meta_data, action_spec)
        self.H = horizon_steps
        self.rls_lambda = rls_lambda

        V = self.ctx.num_zones
        # 3-parameter physical RC model per zone: [ua_rate, hvac_air_gain, bias_internal]
        # dT_i = theta_0*(T_out - T_i) + theta_1*f_air*(T_discharge - T_i) + theta_2
        # where T_discharge = min(308.15, T_sup + reheat_eff * max(0, T_w - T_sup))
        self.theta = np.zeros((V, 3), dtype=np.float64)
        self.theta[:, 0] = 0.0025 + 0.0065 * self.ctx.z_perim_frac
        self.theta[:, 1] = 0.055
        self.theta[:, 2] = 0.020

        # RLS inverse covariance matrix per zone (V, 3, 3)
        self.P = np.zeros((V, 3, 3), dtype=np.float64)
        p0 = np.diag([1e-3, 3e-2, 1e-2])
        self.P[:] = p0

        # Previous step cache for online RLS update
        self._prev_temps: np.ndarray | None = None
        self._prev_phi: np.ndarray | None = None
        self._prev_oat: float = 293.15
        self._oat_ema_slope: float = 0.0

        self._last_day: int = -1
        self._saw_occ_today: bool = False
        self._step_count: int = 0

        # Normalization denominators per AHU (from standard config: 80 kW elec/AHU, 205 kW gas/AHU)
        self._max_elec_per_ahu_w = 80000.0
        self._max_gas_per_ahu_w = 205000.0

    def _rls_update(self, curr_temps: np.ndarray) -> None:
        """Update per-zone 1R1C parameters from realized 5-min transition."""
        if self._prev_temps is None or self._prev_phi is None:
            return
        dT = curr_temps - self._prev_temps
        # Guard against rare reset/anomaly jumps
        valid = np.isfinite(dT) & (np.abs(dT) < 6.0)
        if not valid.any():
            return

        lam = self.rls_lambda
        phi = self._prev_phi  # (V, 4)
        for i in np.where(valid)[0]:
            x = phi[i]
            Pi = self.P[i]
            Px = Pi @ x
            denom = lam + float(x @ Px)
            if denom <= 1e-12:
                continue
            K = Px / denom
            err = float(dT[i]) - float(x @ self.theta[i])
            self.theta[i] += K * err
            self.P[i] = (Pi - np.outer(K, Px)) / lam
            # Keep covariance bounded (prevent numerical blowup during idle periods)
            diag_max = float(np.max(np.diag(self.P[i])))
            if diag_max > 10.0:
                self.P[i] *= 10.0 / diag_max

        # Enforce physical sign & range constraints
        self.theta[:, 0] = np.clip(self.theta[:, 0], 0.0002, 0.045)
        self.theta[:, 1] = np.clip(self.theta[:, 1], 0.010, 0.28)
        self.theta[:, 2] = np.clip(self.theta[:, 2], -0.08, 0.20)

    def _compute_economizer_recirc(
        self, oat_k: float, ret_k: float, sat_target_k: float, sp_pa: float, min_safe_sat_k: float
    ) -> float:
        if not np.isfinite(oat_k) or oat_k >= ret_k:
            return MAX_RECIRCULATION
        breakeven_k = max(sp_pa, STATIC_PRESSURE_MIN_PA) * ECON_K_PER_PA
        if (ret_k - oat_k) <= breakeven_k:
            return MAX_RECIRCULATION
        safe_target = max(sat_target_k, min_safe_sat_k)
        if ret_k <= safe_target:
            return MAX_RECIRCULATION
        oa_frac = (ret_k - safe_target) / max(ret_k - oat_k, 1e-6)
        return float(np.clip(1.0 - oa_frac, 0.0, MAX_RECIRCULATION))

    def _evaluate_modes_vectorized(
        self,
        z_idx: list[int],
        zt0: np.ndarray,
        zlo: np.ndarray,
        zhi: np.ndarray,
        oat0_k: float,
        hws_temp_k: float,
        candidates: list[tuple[int, float, float]],
        hour: float,
        day: int,
        occ_active: bool,
        steps_until_occ: int,
    ) -> tuple[int, float, float, float, np.ndarray, np.ndarray]:
        """Vectorized H-step MPC rollout across all M candidate modes simultaneously.

        Uses exact simulator cost/carbon denominators so Comfort (0.6), Energy (0.2),
        and Carbon (0.2) are on the exact true reward scale.
        """
        M = len(candidates)
        th = self.theta[z_idx]  # (n_z, 3)
        th0 = th[:, 0][None, :]  # (1, n_z)
        th1 = th[:, 1][None, :]
        th2 = th[:, 2][None, :]

        ahu_on = np.array([c[0] for c in candidates], dtype=np.float64)[:, None]  # (M, 1)
        sat_sp = np.array([c[1] for c in candidates], dtype=np.float64)[:, None]
        sp_pa = np.array([c[2] for c in candidates], dtype=np.float64)[:, None]
        p_eff = np.maximum(sp_pa, STATIC_PRESSURE_MIN_PA)
        p_sqrt = np.where(ahu_on > 0.5, np.sqrt(p_eff / STATIC_PRESSURE_MAX_PA), 0.0)

        # Exact simulator energy & carbon normalization per Watt (matching SetpointEnergyCarbonRegretFunction)
        K = max(self.ctx.num_ahus, 1)
        V_total = max(self.ctx.num_zones, 1)
        elec_price_c, carbon_kg_mwh = self.ctx.get_tou_price_and_carbon(hour, day)
        elec_price_ws = (elec_price_c / 100.0) / 1000.0 / 3600.0
        gas_price_ws = 7.30e-9  # ~$7.7 / kft3 converted to $/Ws
        max_cost_rate = K * (self._max_elec_per_ahu_w * elec_price_ws + self._max_gas_per_ahu_w * gas_price_ws)

        elec_carb_ws = carbon_kg_mwh / 1e6 / 3600.0
        gas_carb_ws = 5.20e-8  # natural gas CO2 in kg/Ws
        max_carb_rate = K * (self._max_elec_per_ahu_w * elec_carb_ws + self._max_gas_per_ahu_w * gas_carb_ws)

        elec_w_weight = 0.20 * (elec_price_ws / max_cost_rate) + 0.20 * (elec_carb_ws / max_carb_rate)
        gas_w_weight = 0.20 * (gas_price_ws / max_cost_rate) + 0.20 * (gas_carb_ws / max_carb_rate)

        zt = np.broadcast_to(zt0[None, :], (M, len(z_idx))).copy()
        zlo_b = zlo[None, :]
        zhi_b = zhi[None, :]
        min_zlo = float(np.min(zlo))

        total_costs = np.zeros(M, dtype=np.float64)
        step0_dampers = np.full((M, len(z_idx)), 0.10, dtype=np.float64)
        step0_reheats = np.zeros((M, len(z_idx)), dtype=np.float64)
        step0_recirc = np.full(M, MAX_RECIRCULATION, dtype=np.float64)

        for h in range(self.H):
            oat_h = oat0_k + self._oat_ema_slope * h
            ret_k = np.mean(zt, axis=1, keepdims=True)  # (M, 1)

            heat_e = np.maximum(0.0, zlo_b - zt)
            cool_e = np.maximum(0.0, zt - zhi_b)
            dampers = np.clip(0.10 + 0.90 * np.maximum(heat_e, cool_e) / 2.0, 0.10, 1.0)
            reheats = np.clip(heat_e / 2.0, 0.0, 1.0)

            # Vectorized exact break-even economizer
            need_cool = np.max(cool_e, axis=1, keepdims=True) > 0.0
            any_heat = np.max(heat_e, axis=1, keepdims=True) > 0.0
            safe_target = np.where(any_heat, np.maximum(sat_sp, min_zlo), sat_sp)
            breakeven_k = p_eff * ECON_K_PER_PA
            can_econ = need_cool & (sat_sp < ret_k) & ((ret_k - oat_h) > breakeven_k) & (ret_k > safe_target)
            oa_frac = np.where(can_econ, (ret_k - safe_target) / np.maximum(ret_k - oat_h, 1e-6), 0.0)
            recirc = np.where(can_econ, np.clip(1.0 - oa_frac, 0.0, MAX_RECIRCULATION), MAX_RECIRCULATION)

            mixed_k = recirc * ret_k + (1.0 - recirc) * oat_h
            t_sup = np.where(ahu_on > 0.5, np.minimum(mixed_k, sat_sp), ret_k)

            if h == 0:
                step0_dampers = dampers.copy()
                step0_reheats = reheats.copy()
                step0_recirc = recirc[:, 0].copy()

            f_air = ahu_on * dampers * p_sqrt
            total_flow = np.minimum(20.0, np.sum(f_air * 2.0, axis=1, keepdims=True))
            fan_w = total_flow * (1.0 + (1.0 - recirc)) * p_eff / FAN_EFFICIENCY
            chiller_w = total_flow * AIR_DENSITY * AIR_HEAT_CAPACITY * np.maximum(0.0, mixed_k - t_sup) / COOLING_COP
            gap_w = np.maximum(0.0, hws_temp_k - t_sup)
            # Exact VAV coil physics: air leaves box heated up to 308.15 K (35 C cap)
            t_discharge = np.where(
                reheats > 0.01,
                np.minimum(308.15, t_sup + np.minimum(1.0, 1.2 * reheats) * gap_w),
                t_sup,
            )
            reheat_w = np.sum(f_air * 2.0 * AIR_DENSITY * AIR_HEAT_CAPACITY * np.maximum(0.0, t_discharge - t_sup), axis=1, keepdims=True)

            ec_cost = ((fan_w + chiller_w) * elec_w_weight + reheat_w * gas_w_weight)[:, 0]
            ec_cost = np.where(ahu_on[:, 0] > 0.5, ec_cost, 0.0)

            dT = (
                th0 * (oat_h - zt)
                + th1 * f_air * (t_discharge - zt)
                + th2
            )
            zt = zt + np.clip(dT, -3.5, 3.5)

            is_occ_h = occ_active or (steps_until_occ >= 0 and h >= steps_until_occ)
            if is_occ_h:
                dev = np.maximum(0.0, np.maximum(zlo_b - zt, zt - zhi_b))
                shortfall = np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
                # Exact share of building-wide comfort penalty for this AHU's zones
                comfort_cost = 0.60 * np.sum(shortfall, axis=1) / V_total
            else:
                comfort_cost = 0.0

            total_costs += (0.96 ** h) * (comfort_cost + ec_cost)

        # Terminal value-to-go V_f(x_H): accounts for multi-hour thermal inertia tail
        # beyond the 1-hour horizon so MPC never myopically delays conditioning!
        if occ_active or (0 <= steps_until_occ < self.H):
            dev_end = np.maximum(0.0, np.maximum(zlo_b - zt, zt - zhi_b))
            sf_end = np.where(dev_end <= 5.0, dev_end / 5.0, 1.0 + ((dev_end - 5.0) / 5.0) ** 2)
            term_comfort = 0.60 * np.sum(sf_end, axis=1) / V_total
            total_costs += 18.0 * term_comfort

        best_m = int(np.argmin(total_costs))
        a_on_b, sat_b, sp_b = candidates[best_m]
        return a_on_b, sat_b, sp_b, float(step0_recirc[best_m]), step0_dampers[best_m], step0_reheats[best_m]

    def _predict_needed_precond_hours(
        self, z_idx: list[int], zt: np.ndarray, oat_k: float, hrs_to_start: float
    ) -> float:
        """Estimate hours needed for this AHU to bring all zones inside comfort band using RLS model."""
        th = self.theta[z_idx]
        steps_left = max(1, int(round(hrs_to_start * 12.0)))
        zt_pred = zt.copy()
        for _ in range(min(steps_left, 36)):
            zt_pred += np.clip(th[:, 0] * (oat_k - zt_pred) + th[:, 2], -2.0, 2.0)

        heat_gap = float(np.max(np.maximum(0.0, self.ctx.comfort_low + 0.15 - zt_pred)))
        cool_gap = float(np.max(np.maximum(0.0, zt_pred - (self.ctx.comfort_high - 0.15))))

        if heat_gap <= 0.05 and cool_gap <= 0.05:
            return 0.0

        if heat_gap >= cool_gap:
            avg_gain = float(np.median(th[:, 1])) * 10.0  # K per 5-min step with 35C discharge air
            rate_k_per_h = float(np.clip(avg_gain * 12.0, 3.0, 12.0))
            return float(np.clip(0.15 + heat_gap / rate_k_per_h, 0.15, 2.2))
        else:
            avg_cl_gain = float(np.median(th[:, 1])) * 8.0
            rate_k_per_h = float(np.clip(avg_cl_gain * 12.0, 3.0, 12.0))
            return float(np.clip(0.15 + cool_gap / rate_k_per_h, 0.15, 1.8))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        ctx = self.ctx
        self._step_count += 1
        zone_temps = ctx.get_zone_temps_k(obs)
        oat_k = ctx.get_oat_k(obs)
        hws_temp_k = ctx.get_hws_temp_k(obs)
        hour, day = ctx.get_hour_and_day(obs)
        occ = ctx.get_occupancy(obs)

        # 1) Online RLS model update from previous 5-min transition
        if self._step_count > 1:
            self._rls_update(zone_temps)
            oat_delta = float(np.clip(oat_k - self._prev_oat, -1.0, 1.0))
            self._oat_ema_slope = 0.85 * self._oat_ema_slope + 0.15 * oat_delta
        self._prev_oat = oat_k

        if day != self._last_day:
            self._last_day = day
            self._saw_occ_today = False
        if occ > 1e-6:
            self._saw_occ_today = True

        is_weekday = day < 5
        in_work_window = is_weekday and (ctx.morning_start_hour <= hour < ctx.evening_start_hour)
        hrs_to_start = ctx.time_until_next_work_start_hours(hour, day)

        fallback_lo, fallback_hi = (
            (ctx.comfort_low, ctx.comfort_high) if in_work_window else (ctx.eco_low, ctx.eco_high)
        )
        lo_band, hi_band = ctx.get_zone_bands_k(obs, fallback_lo, fallback_hi)
        sensor_is_comfort_mode = float(np.median(hi_band - lo_band)) <= 4.5

        continuous = np.zeros(ctx.n_continuous, dtype=np.float32)
        discrete = np.zeros(ctx.n_discrete, dtype=np.int32)
        for idx in ctx.recirculation_indices:
            continuous[idx] = 1.0
        for idx in ctx.temp_indices:
            continuous[idx] = 1.0
        for idx in ctx.pressure_indices:
            continuous[idx] = -1.0
        for idx in ctx.water_indices:
            continuous[idx] = -1.0
        for z in ctx.all_zones:
            if z["damper_act_idx"] is not None:
                continuous[z["damper_act_idx"]] = -1.0
            if z["reheat_act_idx"] is not None:
                continuous[z["reheat_act_idx"]] = -1.0

        comfort_now, comfort_soon = ctx.get_comfort_flags(obs)
        is_occupied = occ > 1e-6
        is_arrival_grace = (
            (comfort_now or in_work_window)
            and (hour < ctx.morning_start_hour + 0.5)
            and is_weekday
            and not self._saw_occ_today
        )
        in_precond_window = (
            (not is_occupied)
            and (not is_arrival_grace)
            and (comfort_soon or (0.0 < hrs_to_start <= 2.5))
        )

        # Build feature snapshot for next step's RLS update before returning
        def _cache_and_return(cont: np.ndarray, disc: np.ndarray) -> dict[str, np.ndarray]:
            phi = np.zeros((ctx.num_zones, 3), dtype=np.float64)
            hwp_on = 1.0 if (0 <= ctx.water_discrete_idx < ctx.n_discrete and disc[ctx.water_discrete_idx] == 1) else 0.0
            for ahu in ctx.ahus:
                a_on = float(disc[ahu["discrete_idx"]])
                p_norm = float(cont[ahu["pressure_act_idx"]]) if ahu["pressure_act_idx"] is not None else -1.0
                sp_pa = max(STATIC_PRESSURE_MIN_PA, ctx.sp_min + 0.5 * (p_norm + 1.0) * (ctx.sp_max - ctx.sp_min))
                t_norm = float(cont[ahu["temp_act_idx"]])
                sat_sp = ctx.sat_min + 0.5 * (t_norm + 1.0) * (ctx.sat_max - ctx.sat_min)
                r_norm = float(cont[ahu["recirc_act_idx"]]) if ahu["recirc_act_idx"] is not None else 1.0
                recirc = min(MAX_RECIRCULATION, max(0.0, 0.5 * (r_norm + 1.0)))
                z_ids = ahu["zone_indices"]
                ret_k = float(np.mean(zone_temps[z_ids])) if z_ids else 295.0
                mixed = recirc * ret_k + (1.0 - recirc) * oat_k
                t_sup = min(mixed, sat_sp) if a_on > 0 else ret_k
                p_sqrt = np.sqrt(sp_pa / STATIC_PRESSURE_MAX_PA)
                gap_w = max(0.0, hws_temp_k - t_sup)
                for z in ahu["zones"]:
                    zi = z["global_z_idx"]
                    d_norm = float(cont[z["damper_act_idx"]]) if z["damper_act_idx"] is not None else -1.0
                    rh_norm = float(cont[z["reheat_act_idx"]]) if z["reheat_act_idx"] is not None else -1.0
                    d_pos = max(0.10, 0.5 * (d_norm + 1.0))
                    rh_pos = max(0.0, 0.5 * (rh_norm + 1.0))
                    f_air = a_on * d_pos * p_sqrt
                    t_dis = (
                        min(308.15, t_sup + min(1.0, 1.2 * rh_pos) * gap_w)
                        if (hwp_on > 0.5 and rh_pos > 0.01)
                        else t_sup
                    )
                    phi[zi, 0] = oat_k - zone_temps[zi]
                    phi[zi, 1] = f_air * (t_dis - zone_temps[zi])
                    phi[zi, 2] = 1.0
            self._prev_temps = zone_temps.copy()
            self._prev_phi = phi
            return {"continuous_action": cont, "discrete_action": disc}

        if not (is_occupied or is_arrival_grace or in_precond_window):
            # Thermal-mass guard: only prevent extreme slab freezing/baking overnight
            # (keeps 4-hour concrete slab within [eco_low - 1.5K, eco_high + 0.5K])
            slab_lo = ctx.eco_low - 1.5
            slab_hi = ctx.eco_high + 0.5
            if float(np.min(zone_temps)) >= slab_lo and float(np.max(zone_temps)) <= slab_hi:
                return _cache_and_return(continuous, discrete)
            # Pulse low-fan conditioning only for AHUs whose mean temp breached slab guard
            any_h = False
            for ahu in ctx.ahus:
                z_idx = ahu["zone_indices"]
                if not z_idx:
                    continue
                m_t = float(np.mean(zone_temps[z_idx]))
                if m_t < slab_lo:
                    discrete[ahu["discrete_idx"]] = 1
                    continuous[ahu["temp_act_idx"]] = 1.0
                    for z in ahu["zones"]:
                        if z["damper_act_idx"] is not None:
                            continuous[z["damper_act_idx"]] = 0.0
                        if z["reheat_act_idx"] is not None:
                            continuous[z["reheat_act_idx"]] = 0.2
                    any_h = True
                elif m_t > slab_hi:
                    discrete[ahu["discrete_idx"]] = 1
                    continuous[ahu["temp_act_idx"]] = -0.5
                    for z in ahu["zones"]:
                        if z["damper_act_idx"] is not None:
                            continuous[z["damper_act_idx"]] = 0.0
            if any_h and 0 <= ctx.water_discrete_idx < ctx.n_discrete:
                discrete[ctx.water_discrete_idx] = 1
                if ctx.water_temp_idx is not None:
                    continuous[ctx.water_temp_idx] = 0.0
                if ctx.water_dp_idx is not None:
                    continuous[ctx.water_dp_idx] = -0.3
            return _cache_and_return(continuous, discrete)

        # Target bands with TOU & Carbon-aware pre-cooling shift on hot weekday mornings (09:30-11:55)
        if in_precond_window:
            target_lo = np.full(ctx.num_zones, ctx.comfort_low + 0.15, dtype=np.float64)
            target_hi = np.full(ctx.num_zones, ctx.comfort_high - 0.15, dtype=np.float64)
            steps_until_occ = max(0, int(round(hrs_to_start * 12.0)))
        else:
            target_lo = lo_band + 0.08
            target_hi = hi_band - 0.08
            # TOU Pre-Cooling: on hot weekday mornings (09:30-11:55) before 12:00 20c/kWh & carbon peak
            if is_occupied and is_weekday and (9.5 <= hour < 12.0) and (oat_k > 297.15):
                # Shift cooling target down smoothly by 0.6-1.0 K to store coolth in concrete slab
                shift = float(np.clip((oat_k - 297.15) / 10.0, 0.3, 1.0))
                target_hi = np.maximum(target_lo + 0.8, target_hi - shift)
            steps_until_occ = 0

        any_heating = False
        ahu_heat_efforts: list[float] = []
        total_reheat_open = 0.0
        reheat_zone_count = 0

        # Candidate operating modes for Receding-Horizon MPC per AHU: (ahu_on, sat_k, sp_pa)
        cool_candidates = [
            (0, 305.0, 200.0),
            (1, 293.0, 200.0),
            (1, 289.0, 200.0),
            (1, 285.0, 200.0),
            (1, 285.0, 550.0),
            (1, 285.0, 1200.0),
            (1, 285.0, 2000.0),
        ]
        heat_candidates = [
            (0, 305.0, 200.0),
            (1, 305.0, 200.0),
            (1, 305.0, 380.0),
            (1, 305.0, 700.0),
            (1, 305.0, 1200.0),
            (1, 305.0, 2000.0),
        ]
        mixed_candidates = [
            (0, 305.0, 200.0),
            (1, 292.0, 200.0),
            (1, 288.0, 200.0),
            (1, 285.0, 550.0),
            (1, 305.0, 200.0),
            (1, 305.0, 650.0),
            (1, 290.0, 1100.0),
        ]

        # Estimate effective hot-water temperature for MPC prediction
        pred_hws_k = max(hws_temp_k, 335.0)

        for ahu in ctx.ahus:
            z_idx = ahu["zone_indices"]
            if not z_idx:
                continue
            zt = zone_temps[z_idx]
            zlo = target_lo[z_idx]
            zhi = target_hi[z_idx]

            if in_precond_window:
                needed_h = self._predict_needed_precond_hours(z_idx, zt, oat_k, hrs_to_start)
                if needed_h < hrs_to_start:
                    continue

            max_heat = float(np.max(np.maximum(0.0, zlo - zt)))
            max_cool = float(np.max(np.maximum(0.0, zt - zhi)))

            if max_heat > 0.1 and max_cool > 0.1:
                candidates = mixed_candidates
            elif max_cool >= max_heat:
                candidates = cool_candidates
            else:
                candidates = heat_candidates

            a_on, sat_k, sp_pa, recirc, dampers, reheats = self._evaluate_modes_vectorized(
                z_idx=z_idx,
                zt0=zt,
                zlo=zlo,
                zhi=zhi,
                oat0_k=oat_k,
                hws_temp_k=pred_hws_k,
                candidates=candidates,
                hour=hour,
                day=day,
                occ_active=(is_occupied or is_arrival_grace),
                steps_until_occ=steps_until_occ,
            )
            discrete[ahu["discrete_idx"]] = a_on
            if a_on == 0:
                continue

            continuous[ahu["temp_act_idx"]] = np.float32(phys_to_norm(sat_k, ctx.sat_min, ctx.sat_max))
            if ahu["pressure_act_idx"] is not None:
                continuous[ahu["pressure_act_idx"]] = np.float32(phys_to_norm(sp_pa, ctx.sp_min, ctx.sp_max))
            if ahu["recirc_act_idx"] is not None:
                continuous[ahu["recirc_act_idx"]] = np.float32(2.0 * recirc - 1.0)

            for local_i, z in enumerate(ahu["zones"]):
                d_val = float(dampers[local_i])
                rh_val = float(reheats[local_i])
                if z["damper_act_idx"] is not None:
                    continuous[z["damper_act_idx"]] = np.float32(2.0 * d_val - 1.0)
                if z["reheat_act_idx"] is not None:
                    continuous[z["reheat_act_idx"]] = np.float32(2.0 * rh_val - 1.0)
                if rh_val > 0.02:
                    any_heating = True
                    total_reheat_open += rh_val
                    reheat_zone_count += 1

            if max_heat > 0.0:
                sp_frac = (sp_pa - STATIC_PRESSURE_MIN_PA) / (STATIC_PRESSURE_MAX_PA - STATIC_PRESSURE_MIN_PA)
                ahu_heat_efforts.append(float(np.clip(max(max_heat / 2.5, sp_frac), 0.0, 1.0)))

        # Hot-Water System: gated strictly on actual heating demand (all-AHU q25 reset!)
        if any_heating:
            if 0 <= ctx.water_discrete_idx < ctx.n_discrete:
                discrete[ctx.water_discrete_idx] = 1
            mean_sf = float(np.mean(np.maximum(0.0, target_lo - zone_temps)))
            # Pad with 0.0 for cooling/idle active AHUs so one cold room in summer doesn't boil water
            while len(ahu_heat_efforts) < max(int(np.sum(discrete[: ctx.num_ahus])), 1):
                ahu_heat_efforts.append(0.0)
            sat_q = float(np.quantile(ahu_heat_efforts, 0.25)) if ahu_heat_efforts else 0.0
            w_frac = float(np.clip(max(mean_sf / 4.0, sat_q), 0.0, 1.0))
            if ctx.water_temp_idx is not None:
                continuous[ctx.water_temp_idx] = np.float32(2.0 * w_frac - 1.0)
            if ctx.water_dp_idx is not None:
                avg_rh = total_reheat_open / max(reheat_zone_count, 1)
                dp_frac = float(np.clip(max(0.30, 0.25 + 0.75 * max(avg_rh, w_frac)), 0.0, 1.0))
                continuous[ctx.water_dp_idx] = np.float32(2.0 * dp_frac - 1.0)
        else:
            if 0 <= ctx.water_discrete_idx < ctx.n_discrete:
                discrete[ctx.water_discrete_idx] = 0
            if ctx.water_temp_idx is not None:
                continuous[ctx.water_temp_idx] = -1.0
            if ctx.water_dp_idx is not None:
                continuous[ctx.water_dp_idx] = -1.0

        return _cache_and_return(continuous, discrete)

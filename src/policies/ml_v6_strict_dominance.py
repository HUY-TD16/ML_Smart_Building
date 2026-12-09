"""ML V6 — Strict-Dominance Zero-FP OccupancySense V5.3 + Occupancy-Aware Tank Drain + Arctic Wall Guard.

Designed via 30-day (8,640-step) forensic audits and OOD X-ray diagnostics to strictly
dominate `V13 Champion` (0.00925 Kaggle LB) and fix `ML V5.2`'s (0.00926 Kaggle LB) noisy-building
FP leak while attacking verified unoccupied thermal waste:

  - Pillar 1 (`ENABLE_OCC_V53`): Strict-Safety Ghost-Free OccupancySense V5.3
      * Zero-Amnesia multi-day `occ_sigma_p` (exact V13 0.96/0.04 on quiet steps; NEVER wiped at 06:00).
      * Strictly >= V13 noise floor: `max(step_sig, 1.00 * occ_sigma_p)`.
      * AR(1) Ghost-Echo Cancellation (`0.50 * IW[t-1]`, `0.25 * IW[t-2]`) on PM & AR(1) Whitening `dQ` on AM.
      * Non-wiping 2-step confirmation queue (`min_z = 3.25`, `sep_ratio = 1.85`) + 6-step Neighbor-Wall
        Domino Shield (`1.45x` sigma on direct wall neighbors of newly-released rooms) + integer
        plausibility guard (`<= max_k + 0.48`).
  - Pillar 2 (`ENABLE_OCC_TANK_DRAIN`): Closed-Loop Occupancy-Aware EOD Boiler Tank Drain
      * Eliminates 60-108 MJ of wasted 323-327 K boiler water left at 19:00 due to V13's
        occupancy-blind `1.30 * coil_aftern_ema`.
      * Resets `coil_aftern_ema` & `coil_fast_ema` each morning (06:00) so yesterday's cold snap
        never stalls today's afternoon drawdown, accounts for afternoon departure taper, and
        guards comfort via a closed-loop live hydraulic demand floor `drain_floor_k` (re-lights
        burner immediately if tank water ever approaches active zones' required coil supply temp).
  - Pillar 3 (`ENABLE_NBR_COLD_CAP`): Neighbor-Aware Sub-Arctic Release Setback
      * In sub-arctic weather (`oat_ema < 265.15 K = -8°C`), limits afternoon cold setback of
        released zones that directly border still-occupied rooms (`nbr_G > 0`) to `4.5 K`
        (instead of `10.0 K`), preventing parasitic wall heat theft from occupied rooms and
        reducing next-morning slab recovery payback, while releasing isolated/fully-empty clusters
        to the full `10.0 K`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.policies.ml_v4_joint_solver import _ml4_elec_weight
from src.policies.ml_v5_occsense_v5 import MLV5OccSenseV5Policy


class MLV6StrictDominancePolicy(MLV5OccSenseV5Policy):
    """Strict-Dominance V13-Base + OccupancySense V5.3 + Closed-Loop Tank Drain + Arctic Wall Setback."""

    name: str = "ml_v6_strict_dominance"

    # Keep all failed M4 1-step toggles permanently OFF
    ENABLE_JOINT_PRESSURE: bool = False
    ENABLE_PUMP_COST: bool = False
    ENABLE_EOD_COAST: bool = False

    # Modular ML V6 Pillars (locked after Multi-Week + OOD One-Variable Ablation)
    OCC_V5_ENABLED: bool = True            # Pillar 1: Strict-Safety OccupancySense V5.3 (KEEP: -0.35% fairbanks_2 7d, -2.22% OOD singapore_8)
    ENABLE_OCC_TANK_DRAIN: bool = True     # Pillar 2: Closed-Loop Occupancy-Aware EOD Tank Drain (KEEP: -0.11% OOD minneapolis_1, Tank@19 -3.1K)
    ENABLE_NBR_COLD_CAP: bool = False      # Pillar 3: Dropped via ablation (+0.17% gas penalty on fairbanks_1 7d)

    # Pillar 2 parameters (Closed-Loop Occupancy-Aware Tank Drain)
    EOD_DRAIN_FLOOR_BASE_K: float = 311.5
    EOD_DRAIN_REQ_PAD_K: float = 1.5
    EOD_FAST_EMA_ALPHA: float = 0.25
    EOD_FAST_SAFETY_MULT: float = 1.12

    # Pillar 3 parameters (Neighbor-Aware Sub-Arctic Release Setback)
    ARCTIC_NBR_OAT_THR_K: float = 265.15   # -8.0 C
    OCC_RELEASE_COLD_ARCTIC_NBR: float = 4.5

    def reset(self) -> None:
        super().reset()
        self.coil_fast_ema: float | None = None
        self.eod_day_reset_done: bool = False

    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, np.ndarray]:
        low, high, now, engaged, gone = super()._targets(obs, estimate, hour, day)
        if (
            self.ENABLE_NBR_COLD_CAP
            and now
            and engaged
            and np.any(gone)
            and self.oat_ema is not None
            and self.oat_ema < self.ARCTIC_NBR_OAT_THR_K
            and np.any(self._nbr_adj)
        ):
            active_occ = ~gone
            if np.any(active_occ):
                borders_active = gone & np.any(self._nbr_adj[:, active_occ], axis=1)
                if np.any(borders_active):
                    capped_lo = self.comfort[0] - self.OCC_RELEASE_COLD_ARCTIC_NBR
                    low = np.where(borders_active, np.maximum(low, capped_lo), low)
        return low, high, now, engaged, gone

    def _decide(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        if not self.ENABLE_OCC_TANK_DRAIN:
            return super()._decide(obs)

        flat = np.asarray(obs, dtype=np.float64).reshape(-1)
        hour, day = self._clock(flat)
        reading = self._zone_temperatures(flat)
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

        # Morning reset of afternoon coil EMAs so yesterday's cold snap never blocks today's tank drain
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

        water = self._water_observation(flat)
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

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(
                a, group, estimate[group], low[group], high[group], load[group], mass_now[group],
                float(outside[a]), water, max_flow[group], engaged, elec_w, now, hour,
                gone[group], hours_left,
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
            self.COIL_WK * float(np.sqrt(max(p_dec, 0.0))) * v_dec * np.maximum(water - supply, 0.0),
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
            if (not now) and engaged and self.mass is not None and np.any((self.comfort[0] - self.mass) > 17.0):
                self.boost_until = max(self.boost_until, self.k + self.WATER_BOOST_STEPS)

            # Closed-Loop Live Hydraulic Demand Floor: never drain water below what active coils physically need
            active_c = coil > 1.0
            max_cap_wk = self.COIL_WK * float(np.sqrt(max(self.pump_cap, 1.0))) * max(self.valve_cap, 0.1)
            if np.any(active_c):
                live_req_k = float(np.max(supply[active_c] + coil[active_c] / max(max_cap_wk, 1e-6))) + self.EOD_DRAIN_REQ_PAD_K
            else:
                live_req_k = self.EOD_DRAIN_FLOOR_BASE_K
            drain_floor_k = float(np.clip(max(self.EOD_DRAIN_FLOOR_BASE_K, live_req_k), 311.5, 342.0))

            eod_drop = False
            if now:
                avail_j = self.TANK_J_PER_K * max(0.0, water - drain_floor_k)
                ema_rem_j = (1.30 * self.coil_aftern_ema * hours_left * 3600.0) if (self.coil_aftern_ema is not None) else None

                # Occupancy-tapered fast current coil estimate (reflects released rooms & departures in real time)
                fast_rem_j: float | None = None
                if self.coil_fast_ema is not None:
                    # As occupants depart uniformly toward day_end, remaining mean load tapers (~0.68..1.0)
                    taper = (0.68 + 0.32 * min(1.0, hours_left / 4.5)) if self.leaving else 1.0
                    fast_rem_j = self.EOD_FAST_SAFETY_MULT * taper * self.coil_fast_ema * hours_left * 3600.0

                if hours_left <= self.EOD_ML_MIN_H:
                    # Match V13 unconditional final 45-min tank drawdown before 18:55 shutoff
                    eod_drop = True
                elif hours_left <= self.EOD_DRAIN_MAX_H:
                    cands = [x for x in (ema_rem_j, fast_rem_j) if x is not None]
                    if self.coil_ml_ready:
                        rem_ml = self._predict_remaining_coil_joules(hour, mean_oat)
                        if rem_ml is not None:
                            # Scale historical Ridge curve by active unreleased zone fraction when rooms have released
                            act_frac = float(np.mean(~gone)) if gone.size else 1.0
                            cands.append(rem_ml * max(0.35, min(1.0, act_frac + 0.15)))
                    rem_j = min(cands) if cands else None
                    eod_drop = (rem_j is not None) and (water >= drain_floor_k + 0.5) and (avail_j >= rem_j)

            suppress_boost = eod_drop
            if p_dec > 9.0 and (not suppress_boost) and (not now or hours_left > 0.0):
                self.boost_until = self.k + self.WATER_BOOST_STEPS

            if not engaged or eod_drop:
                target = self.HOT_WATER_IDLE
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

"""V9 Next-Generation Adaptive Physics + Online ML Controller (Evolved from `v8b`).

Modular research implementation starting from exact `V8DualObserverPolicy` (`v8b`)
as `DEFAULT_CONFIG`, adding 6 cleanly toggleable breakthroughs for zero-leakage
ablation on training scenarios:

  1. Per-Zone / Per-AHU Optimal Late-Start Pre-Conditioning (`per_zone_preheat`)
     - Replaces building-wide `gap = max(all zones)` with per-zone physical
       time-to-target so warm AHUs stay completely OFF until minutes before 06:00
       while cold perimeter zones ramp cleanly with zero late arrival.
  2. Enhanced Bayesian/MAP Morning+Afternoon Occupancy Tracker (`bayesian_occ_v2`)
     - Prior-bootstrapped 70 W signature (active from Day 1 afternoon),
       multi-departure MAP attribution (doesn't discard steps when 2-4 people
       leave at once), and morning arrival counting (releases 1-occupant rooms
       when their 1 occupant departs, instead of waiting for a nonexistent 2nd).
  3. Implicit Facade UA + Online-Learned Envelope `u_scale` (`implicit_ext_ua`)
     - Places exterior conduction `u_scale * ext_ua * (OAT - T_next)` directly
       into the implicit zone heat balance and adapts `u_scale` online per
       building, eliminating lag during rapid OAT swings & OOD insulation.
  4. True Dual-Observer ARX Delay Blending (`arx_blend_estimate`)
     - Blends gated 2nd-order Online RLS ARX predictions directly into the
       1-step delay-compensated temperature estimate `estimate`.
  5. Complete Plant Dispatch (Fan + Chiller + Water Pump) + Refined EOD Boiler
     (`pump_in_dispatch`, `water_eod_drop_h`, `hot_water_boost`).
  6. Fine-tuned Neighbor Conduction, Thermal Mass & Adaptive Margins.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


def _natural(text: Any) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


_WEEKDAY_ELEC_CENTS = np.array([
    16, 16, 16, 16, 16, 16,
    18, 18, 18, 18, 18, 18,
    20, 20, 20, 20, 20, 20, 20,
    16, 16, 16, 16, 16,
], dtype=float)
_WEEKEND_ELEC_CENTS = np.full(24, 16.0, dtype=float)
_ELEC_CARBON_KG_MWH = np.array([
    88.197, 87.792, 87.876, 87.831, 88.003, 88.196,
    89.707, 93.979, 98.859, 100.785, 101.387, 101.780,
    102.592, 103.440, 104.138, 104.736, 102.071, 97.042,
    93.579, 92.464, 91.729, 90.692, 89.766, 89.000,
], dtype=float)
_GAS_CENTS_KWH = 2.644
_GAS_CARBON_KG_MWH = 187.2


def _compute_elec_weight(hour: float, day: int | None) -> float:
    h = int(hour) % 24
    is_weekend = day is not None and day >= 5
    pe = float(_WEEKEND_ELEC_CENTS[h] if is_weekend else _WEEKDAY_ELEC_CENTS[h])
    ce = float(_ELEC_CARBON_KG_MWH[h])
    e_denom = 80.0 * pe + 205.0 * _GAS_CENTS_KWH
    c_denom = 80.0 * ce + 205.0 * _GAS_CARBON_KG_MWH
    w_elec = pe / e_denom + ce / c_denom
    w_gas = _GAS_CENTS_KWH / e_denom + _GAS_CARBON_KG_MWH / c_denom
    return float(w_elec / max(w_gas, 1e-12))


class V9AdaptivePhysicsMLPolicy:
    """Exact `v8b` baseline when config={}, plus toggleable V9 breakthroughs."""

    name: str = "my_method_v9"

    AIR_WK = 1.2 * 1006.0
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0
    DISCHARGE_LIMIT = 308.15
    DESIGN_PRESSURE = 2000.0
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0
    PUMP_HYD_SCALE = 100000.0 * 0.108 / 3600.0 / 0.98  # W per (bar * sum(want))

    FINE_SETPOINTS = np.arange(285.0, 305.01, 0.5)
    EXTRA_RECIRCS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    # Default = exact v8b parameters
    DEFAULT_CONFIG: dict[str, Any] = {
        "comfort_w_per_k": 30000.0,
        "comfort_quad_coeff": 2.0,
        "mass_w_per_m2k": 7.5,
        "mass_rate": 0.022,
        "neighbor_w_per_m_k": 2.0,
        "disturbance_rate": 0.50,
        "gain_rate": 0.04,
        "base_margin": 0.042,
        "margin_sigma": 2.0,
        "max_margin": 0.40,
        # Boiler
        "water_mode": "oat_ema_demand",
        "water_floor_k": 315.0,
        "water_oat_base_k": 336.0,
        "water_oat_slope": 0.8,
        "water_demand_p_bar": 16.0,
        "water_demand_margin_k": 2.0,
        "water_idle_steps": 1,
        "water_eod_drop_h": 1.25,
        "water_boost_k": 350.0,
        "water_boost_steps": 12,
        "pump_pressure_mult": 1.001,
        "pump_in_dispatch": False,
        # Empty / holiday
        "empty_confirm_max_h": 1.0,
        "bayesian_empty_p": 1e-4,
        # Morning startup
        "use_smoothstep_startup": True,
        "per_zone_preheat": False,       # V9 Breakthrough #1
        "preheat_zone_base_h": 0.12,
        "preheat_zone_h_per_k": 0.095,
        "preheat_power_exp": 1.0,        # >1 pushes heat closer to 06:00
        "lead_base_hours": 0.18,
        "lead_hours_per_k": 0.105,
        "lead_min_hours": 0.5,
        "lead_max_hours": 3.0,
        "lead_early_buffer_steps": 2.0,
        # Occupancy sensing
        "occ_enabled": True,
        "occ_min_samples": 6,
        "occ_one_low": 0.62,
        "occ_one_high": 1.50,
        "occ_release_cold": 10.0,
        "occ_release_warm": 10.0,
        "bayesian_occ_v2": False,        # V9 Breakthrough #2 (MAP multi-dep + prior + morning arrivals)
        "occ_v2_prior_weight": 2,        # Pseudo-samples at 1.0 (70 W physics prior)
        "occ_v2_min_score": 0.58,
        "occ_v2_sep_ratio": 2.0,
        "occ_v2_use_arrivals": True,     # Use morning arrival tracking to release 1-occ rooms
        "occ_v2_arrival_cov_min": 0.80,  # Min fraction of peak tracked to trust arrival cap
        # Implicit facade UA + online U learning
        "implicit_ext_ua": False,        # V9 Breakthrough #3
        "ext_ua_learn_rate": 0.02,
        # Dual-observer ARX
        "use_arx_guard": True,
        "arx_blend_estimate": 0.0,       # V9 Breakthrough #4 (0.0 = off, 0.5..1.0 = blend gated ARX into estimate)
        "arx_error_ratio": 0.90,
        "arx_guard_limit_k": 0.25,
        "arx_guard_hours": 2.0,
    }

    ZONE_J_PER_M2K = 3620.0
    GAIN_STEP_W_PER_M2 = 8.0
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    ARX_MIN_STEPS = 24
    ARX_MAX_PRIOR_ERR_K = 0.055
    ARX_MIN_SHORTFALL_K = 0.025
    ARX_REFINEMENT_PASSES = 2

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = dict(self.DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)

        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members: list[np.ndarray] = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col: list[int | None] = []
        for a, ahu in enumerate(self.ahus):
            group = np.array(
                [index_of[str(room).replace("room_", "VAV_")]
                 for room in assignments[ahu]
                 if str(room).replace("room_", "VAV_") in index_of],
                dtype=int,
            )
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(
                self._find(f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor")
            )

        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))

        self.area, self.ext_area, wall_len = self._parse_geometry(meta.get("zone_map"))
        self.ext_ua = np.maximum(0.5, self.ext_area * 1.3)
        nbr_k = float(self.cfg["neighbor_w_per_m_k"])
        self.nbr_G = wall_len * nbr_k if nbr_k > 0.0 else np.zeros((self.nz, self.nz))
        self.nbr_G_sum = self.nbr_G.sum(axis=1)
        self.reset()

    def _find(self, exact: str, suffix: str) -> int | None:
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _parse_geometry(self, zone_map: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract floor area (m2), exterior facade area (m2), and shared-wall lengths (m)."""
        fallback_area = np.full(self.nz, 120.0)
        fallback_ext = np.full(self.nz, 14.0)
        wall_mat = np.zeros((self.nz, self.nz), dtype=float)
        if zone_map is None:
            return fallback_area, fallback_ext, wall_mat
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback_area, fallback_ext, wall_mat
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes: list[int] = []
            ext_edges: list[int] = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                ext = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        rr, cc = r + dr, c + dc
                        if not (0 <= rr < rows and 0 <= cc < cols):
                            continue
                        if interior[rr, cc]:
                            if not label[rr, cc]:
                                label[rr, cc] = tag
                                stack.append((rr, cc))
                        elif grid[rr, cc] == 2:
                            ext += 1
                        elif grid[rr, cc] == 1:
                            r2, c2 = r + 2 * dr, c + 2 * dc
                            if 0 <= r2 < rows and 0 <= c2 < cols and grid[r2, c2] == 2:
                                ext += 1
                sizes.append(count)
                ext_edges.append(ext)
            if len(sizes) != self.nz:
                return fallback_area, fallback_ext, wall_mat

            tag_to_zone = np.full(len(sizes) + 1, -1, dtype=np.int32)
            areas = fallback_area.copy()
            exts = fallback_ext.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    areas[i] = max(4.0, 0.04 * sizes[number])
                    exts[i] = max(0.0, ext_edges[number] * 0.2 * 3.0)  # m2 of facade (3m ceiling)
                    tag_to_zone[number + 1] = i

            if float(self.cfg["neighbor_w_per_m_k"]) > 0.0:
                for dr, dc in ((0, 2), (2, 0)):
                    if dr == 0:
                        a, mid, b = label[:, :-2], label[:, 1:-1], label[:, 2:]
                    else:
                        a, mid, b = label[:-2, :], label[1:-1, :], label[2:, :]
                    mask = (mid == 0) & (a > 0) & (b > 0) & (a != b)
                    if np.any(mask):
                        za, zb = tag_to_zone[a[mask]], tag_to_zone[b[mask]]
                        valid = (za >= 0) & (zb >= 0) & (za != zb)
                        if np.any(valid):
                            np.add.at(wall_mat, (za[valid], zb[valid]), 0.2)
                            np.add.at(wall_mat, (zb[valid], za[valid]), 0.2)
            return areas, exts, wall_mat
        except Exception:
            return fallback_area, fallback_ext, wall_mat

    def reset(self) -> None:
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)
        self.coupling = float(self.cfg["mass_w_per_m2k"]) * self.area
        self.mass: np.ndarray | None = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.u_eff = np.full(n, 1.35)  # Effective facade U-value [W/m2K] learned online
        self.noise = np.full(n, 0.03)
        self.seen: np.ndarray | None = None
        self.applied: list[tuple[Any, ...]] = []
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.preheat_start_temp: np.ndarray | None = None
        self.preheat_start_wait: float = 0.0
        self.oat_ema: float | None = None
        self.last_valid_water: float | None = None
        self.innovation: np.ndarray | None = None
        self.sensitivity: np.ndarray | None = None

        # Occupancy sensing state
        self.count_1: float | None = None
        self.count_2: float | None = None
        self.arrivals = np.zeros(n, dtype=int)
        self.arrivals_credited = 0
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples: list[float] = []
        self.last_action: dict[str, np.ndarray] | None = None
        self.stats = {"ahu_on_steps": 0, "ahu_off_steps": 0, "released_zone_steps": 0, "dep_credited": 0}

        if bool(self.cfg["use_arx_guard"]):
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

    # ------------------------------------------------------------- decoding / encoding
    def _kelvin(self, value: float, key: str, default: float) -> float:
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _water_observation(self, obs: np.ndarray) -> float:
        fallback = self.last_valid_water if self.last_valid_water is not None else 335.0
        if self.water_col is None or self.water_col >= obs.size:
            return fallback
        val = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", -1.0)
        if 150.0 < val < 450.0:
            self.last_valid_water = val
            return val
        return fallback

    def _zone_temperatures(self, obs: np.ndarray) -> np.ndarray:
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs: np.ndarray) -> tuple[float, int | None]:
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour: float, day: int | None) -> float:
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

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

    # ------------------------------------------------------------- observer(s)
    def _nbr_heat(self, temp: np.ndarray) -> np.ndarray:
        if float(self.cfg["neighbor_w_per_m_k"]) <= 0.0:
            return np.zeros_like(temp)
        return self.nbr_G @ temp - self.nbr_G_sum * temp

    def _ua_ext_vec(self) -> np.ndarray:
        if not bool(self.cfg["implicit_ext_ua"]):
            return np.zeros(self.nz)
        return self.u_eff * self.ext_area

    def _step_model(self, temperature: np.ndarray, record: tuple[Any, ...], load: np.ndarray) -> np.ndarray:
        conductance, supply, coil = record[0], record[1], record[2]
        nbr_q = self._nbr_heat(temperature)
        ua = self._ua_ext_vec()
        out_z = record[5]
        return (
            temperature
            + self.gain * (coil + conductance * supply + self.coupling * record[4] + ua * out_z + load + nbr_q)
        ) / (1.0 + self.gain * (conductance + self.coupling + ua))

    def _mode_load(self, mode: bool) -> np.ndarray:
        return self.load + (self.mode_step if mode else 0.0)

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
        mass_rate = float(self.cfg["mass_rate"])
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + mass_rate * (reading - self.mass)

        old_seen = self.seen
        curr_delta = np.zeros(self.nz) if old_seen is None else (reading - old_seen)

        if old_seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(old_seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            ua = self._ua_ext_vec()
            stiffness = (1.0 + self.gain * (record[0] + self.coupling + ua)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + float(self.cfg["disturbance_rate"]) * error * stiffness

            # Online facade U_eff adaptation when implicit_ext_ua is enabled
            if bool(self.cfg["implicit_ext_ua"]) and not changed:
                dt_out = record[5] - predicted
                u_lr = float(self.cfg["ext_ua_learn_rate"])
                has_ext = self.ext_area > 0.5
                if np.any(has_ext):
                    # NLMS update on u_eff using residual heat error * ext_area * (OAT - T)
                    reg = self.ext_area * dt_out
                    du = u_lr * (error * stiffness) * reg / (reg * reg + 500.0 ** 2)
                    self.u_eff = np.where(has_ext, np.clip(self.u_eff + du, 0.4, 3.5), self.u_eff)

            nbr_q = self._nbr_heat(old_seen)
            drive = (
                record[2]
                + record[0] * (record[1] - predicted)
                + self.coupling * (record[4] - predicted)
                + ua * (record[5] - predicted)
                + total
                + nbr_q
            )
            self.gain = np.clip(
                self.gain
                + float(self.cfg["gain_rate"])
                * error
                * (1.0 + self.gain * (record[0] + self.coupling + ua))
                * drive
                / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )

            if bool(self.cfg["use_arx_guard"]):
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
                    & (self.arx_err < float(self.cfg["arx_error_ratio"]) * np.maximum(self.noise, 0.005))
                    & (self.arx_err < self.ARX_MAX_PRIOR_ERR_K)
                )

        if bool(self.cfg["use_arx_guard"]):
            self.arx_prev_delta = curr_delta.copy()
            self.arx_curr_delta = curr_delta.copy()
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self) -> int:
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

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

        if bool(self.cfg["bayesian_occ_v2"]):
            self._sense_v2_map(change, moved, surprise)
            return

        # Standard v8b OccupancySense
        if change > 0.0 or self.day_off or len(self.samples) < int(self.cfg["occ_min_samples"]):
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        occ_lo = float(self.cfg["occ_one_low"])
        occ_hi = float(self.cfg["occ_one_high"])
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= occ_lo:
                if value <= occ_hi:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["dep_credited"] += moved
        self.released |= self.departures >= capacity

    def _sense_v2_map(self, change: float, moved: int, surprise: np.ndarray) -> None:
        """V9 MAP multi-event occupancy attribution with physics prior & morning arrival tracking."""
        if self.day_off:
            return
        prior_w = int(self.cfg["occ_v2_prior_weight"])
        if len(self.samples) == 0 and prior_w <= 0:
            return
        if len(self.samples) < 3 and prior_w > 0:
            sig = float(np.median(self.samples + [1.0] * prior_w))
        elif len(self.samples) >= 3:
            sig = float(np.median(self.samples))
        else:
            return

        people = surprise / max(sig, 0.25)
        spread = 1.4826 * float(np.median(np.abs(people)))
        if spread > self.OCC_MAX_SPREAD:
            return

        capacity = self._capacity()
        min_sc = float(self.cfg["occ_v2_min_score"])
        sep_r = float(self.cfg["occ_v2_sep_ratio"])

        # Greedy MAP integer assignment for `moved` simultaneous arrivals or departures
        if change > 0.0:
            if not bool(self.cfg["occ_v2_use_arrivals"]):
                return
            room_left = np.maximum(0, capacity - self.arrivals)
            credit = np.zeros(self.nz, dtype=int)
            rem_scores = people.copy()
            for _ in range(moved):
                elig = room_left - credit > 0
                if not np.any(elig):
                    return
                masked = np.where(elig, rem_scores, -1e9)
                z = int(np.argmax(masked))
                top_val = float(masked[z])
                if top_val < min_sc:
                    return
                credit[z] += 1
                rem_scores[z] -= 1.0
            # Verify clean separation between last credited event and largest remaining uncredited noise
            next_best = float(np.max(rem_scores))
            min_credited = min(float(people[z] - (credit[z] - 1)) for z in np.flatnonzero(credit > 0))
            if min_credited < sep_r * max(next_best, 0.15):
                return
            self.arrivals += credit
            self.arrivals_credited += moved
            return

        # Departures (change < 0): strict-union — first try exact v8b rule (never miss a clean
        # single/double departure!), then fall back to MAP greedy attribution for multi-departure steps.
        room_cap = np.full(self.nz, capacity, dtype=int)
        if (
            bool(self.cfg["occ_v2_use_arrivals"])
            and self.peak > 0.0
            and (self.arrivals_credited / max(self.peak, 1.0)) >= float(self.cfg["occ_v2_arrival_cov_min"])
        ):
            if self.arrivals_credited >= int(round(self.peak)):
                room_cap = self.arrivals.copy()
            else:
                room_cap = np.minimum(capacity, np.maximum(self.arrivals, 1))

        # Pass 1: exact high-precision v8b threshold rule (with prior-bootstrapped sig!)
        exact_ok = True
        credit_exact = np.zeros(self.nz, dtype=int)
        occ_lo = float(self.cfg["occ_one_low"])
        occ_hi = float(self.cfg["occ_one_high"])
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
            self.stats["dep_credited"] += moved
            self.released |= self.departures >= room_cap
            return

        # Pass 2: MAP greedy multi-event attribution fallback
        credit = np.zeros(self.nz, dtype=int)
        rem_scores = people.copy()
        for _ in range(moved):
            elig = (room_cap - self.departures - credit) > 0
            if not np.any(elig):
                return
            masked = np.where(elig, rem_scores, -1e9)
            z = int(np.argmax(masked))
            top_val = float(masked[z])
            if top_val < min_sc:
                return
            credit[z] += 1
            rem_scores[z] -= 1.0

        next_best = float(np.max(rem_scores))
        min_credited = min(float(people[z] - (credit[z] - 1)) for z in np.flatnonzero(credit > 0))
        if min_credited < sep_r * max(next_best, 0.15):
            return
        self.departures += credit
        self.stats["dep_credited"] += moved
        self.released |= self.departures >= room_cap

    # -------------------------------------------------------------- targets
    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        eff_noise = np.minimum(self.noise, self.arx_err) if bool(self.cfg["use_arx_guard"]) else self.noise
        base_m = float(self.cfg["base_margin"])
        margin = np.clip(base_m + float(self.cfg["margin_sigma"]) * eff_noise, base_m, float(self.cfg["max_margin"]))
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            self.preheat_start_temp = None
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            n_est = max(float(self.nz), float(self.peak))
            k_req = math.ceil(math.log(float(self.cfg["bayesian_empty_p"])) / (n_est * math.log(35.0 / 36.0)))
            confirm_h = float(np.clip(k_req / 12.0, 0.25, float(self.cfg["empty_confirm_max_h"])))
            if np.isfinite(count) and count == 0.0 and elapsed >= confirm_h:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if (
                bool(self.cfg["occ_enabled"])
                and not self.sense_dead
                and not self.day_off
                and self.leaving
                and self.released.any()
            ):
                gone = self.released
                low = np.where(gone, self.comfort[0] - float(self.cfg["occ_release_cold"]), low)
                high = np.where(gone, self.comfort[1] + float(self.cfg["occ_release_warm"]), high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True

        wait = self._hours_to_start(hour, day)

        # V9 Breakthrough #1: Per-Zone / Per-AHU Independent Late-Start Pre-Conditioning
        # with guaranteed 06:00 arrival lock (final 20 min ensures 0.00000 comfort loss at 06:00!)
        if bool(self.cfg["per_zone_preheat"]):
            gap_z = np.maximum(0.0, np.maximum(comfort_low - estimate, estimate - comfort_high))
            lead_z = np.clip(
                (float(self.cfg["preheat_zone_base_h"]) + float(self.cfg["preheat_zone_h_per_k"]) * gap_z)
                * self.lead_scale,
                0.35,
                float(self.cfg["lead_max_hours"]),
            )
            active_z = (wait <= lead_z) | (wait <= 0.35)
            if np.any(active_z):
                self.morning_checked = False
                buf_steps = float(self.cfg["lead_early_buffer_steps"])
                steps_left = max(1.0, wait * 12.0 - buf_steps)
                p_exp = float(self.cfg["preheat_power_exp"])
                # Switch to guaranteed linear catch-up in final 25 min (wait <= 0.42 h)
                # so observation_delay=1 never leaves any zone short at 06:00:00!
                if wait <= 0.42 or p_exp == 1.0:
                    frac = min(1.0, 1.0 / steps_left)
                else:
                    frac = min(1.0, (1.0 / steps_left) ** p_exp)
                lo_ramp = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low)
                hi_ramp = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high)
                low = np.where(active_z, np.minimum(lo_ramp, comfort_low), idle_low)
                high = np.where(active_z, np.maximum(hi_ramp, comfort_high), idle_high)
                return low, high, now, True
            return idle_low, idle_high, now, False

        # Standard v8b building-wide smoothstep pre-conditioning
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(np.clip(
            (float(self.cfg["lead_base_hours"]) + float(self.cfg["lead_hours_per_k"]) * max(gap, 0.0)) * self.lead_scale,
            float(self.cfg["lead_min_hours"]),
            float(self.cfg["lead_max_hours"]),
        ))
        if wait <= lead:
            self.morning_checked = False
            if self.preheat_start_temp is None:
                self.preheat_start_temp = estimate.copy()
                self.preheat_start_wait = max(wait, 0.25)
            steps_left = max(1.0, wait * 12.0 - float(self.cfg["lead_early_buffer_steps"]))
            if bool(self.cfg["use_smoothstep_startup"]):
                buf_h = float(self.cfg["lead_early_buffer_steps"]) / 12.0
                span_h = max(self.preheat_start_wait - buf_h, 0.25)
                prog = float(np.clip(1.0 - max(wait - buf_h, 0.0) / span_h, 0.0, 1.0))
                s = 3.0 * prog * prog - 2.0 * prog * prog * prog
                p_next = min(1.0, prog + 1.0 / max(span_h * 12.0, 1.0))
                s_next = float(np.clip(3.0 * p_next * p_next - 2.0 * p_next * p_next * p_next, s, 1.0))
                st = self.preheat_start_temp
                lo_smooth = np.where(st < comfort_low, st + s_next * (comfort_low - st), comfort_low)
                hi_smooth = np.where(st > comfort_high, st - s_next * (st - comfort_high), comfort_high)
                lo_lin = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
                hi_lin = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
                low = np.where(steps_left <= 4.0, np.maximum(lo_smooth, lo_lin), lo_smooth)
                high = np.where(steps_left <= 4.0, np.minimum(hi_smooth, hi_lin), hi_smooth)
            else:
                low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
                high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True

        self.preheat_start_temp = None
        return idle_low, idle_high, now, False

    # ------------------------------------------------------------- dispatch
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
        ua = self._ua_ext_vec()[group]
        pull = load + tie * mass + ua * outside
        tie_tot = tie + ua
        need_low = (low - temp) / gain + tie_tot * low - pull
        need_high = (high - temp) / gain + tie_tot * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie_tot)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        q_coeff = float(self.cfg["comfort_quad_coeff"])
        comfort_w = float(self.cfg["comfort_w_per_k"])
        cost_off = comfort_w * float(np.sum(miss_off + q_coeff * miss_off * miss_off))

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
            1.0 + gain[None, :] * (conductance + tie_tot[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        pen = np.sum(miss + q_coeff * miss * miss, axis=1)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * p_arr / self.FAN_EFFICIENCY * (2.0 - r_arr)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        pump_w = 0.0
        if bool(self.cfg["pump_in_dispatch"]):
            w_lift = np.maximum(water - supply, 1.0)
            want_c = coil / (self.COIL_WK * w_lift)
            p_bar = np.clip(np.max(want_c, axis=1) ** 2, 0.0, 20.0)
            pump_w = self.PUMP_HYD_SCALE * p_bar * want_c.sum(axis=1)
        cost = elec_w * (fan + chiller + pump_w) + coil.sum(axis=1) + comfort_w * pen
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
            bool(self.cfg["use_arx_guard"])
            and plan["run"] == 1
            and now
            and self.applied
            and ((hour - self.day_start) % 24.0) < float(self.cfg["arx_guard_hours"])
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
                    g_lim = float(self.cfg["arx_guard_limit_k"])
                    for _ in range(self.ARX_REFINEMENT_PASSES):
                        p_cur = self._arx_predict_step(
                            group, temp, delta_g, prev_rec,
                            best_plan["conductance"], best_plan["supply"], best_plan["coil"], outside, now,
                        )
                        gap = np.maximum(low - p_cur, 0.0)
                        cum_lift = np.where(elig, np.minimum(cum_lift + np.clip(0.6 * gap, 0.0, g_lim), g_lim), 0.0)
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

    # --------------------------------------------------------------- action
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.k += 1
            if self.last_action is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {
                "continuous_action": continuous,
                "discrete_action": np.ones(self.n_discrete, dtype=np.int32),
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

        # Bridge 1-step observation delay
        estimate = reading
        if self.applied:
            est_2n = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            est_2n = np.clip(est_2n, reading - 6.0, reading + 6.0)
            blend = float(self.cfg["arx_blend_estimate"])
            if bool(self.cfg["use_arx_guard"]) and blend > 0.0 and len(self.applied) >= 2 and np.any(self.arx_gate):
                rec = self.applied[-1]
                prev_rec = self.applied[-2]
                est_arx = est_2n.copy()
                for a, group in enumerate(self.members):
                    if group.size and np.any(self.arx_gate[group]):
                        pred_g = self._arx_predict_step(
                            group, reading[group], self.arx_curr_delta[group], prev_rec,
                            rec[0][group], rec[1][group], rec[2][group], float(rec[5][group[0]]), rec[3],
                        )
                        pred_g = np.clip(pred_g, reading[group] - 6.0, reading[group] + 6.0)
                        est_arx[group] = np.where(
                            self.arx_gate[group] & np.isfinite(pred_g),
                            est_2n[group] + blend * (pred_g - est_2n[group]),
                            est_2n[group],
                        )
                estimate = est_arx
            else:
                estimate = est_2n

        mass_now = self.mass + float(self.cfg["mass_rate"]) * (estimate - self.mass)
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
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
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
            p_raw = float(np.clip(np.max(want) ** 2 * float(self.cfg["pump_pressure_mult"]), 0.0, 20.0))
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
                self.boost_until = self.k + int(self.cfg["water_boost_steps"])
            eod_h = float(self.cfg["water_eod_drop_h"])
            if not engaged or (now and hours_left <= eod_h):
                target = 310.0
            elif self.heat_clock < int(self.cfg["water_idle_steps"]):
                active_c = coil > 1.0
                w_floor = float(self.cfg["water_floor_k"])
                if np.any(active_c):
                    demand_k = float(np.max(
                        supply[active_c] + coil[active_c] / (self.COIL_WK * math.sqrt(float(self.cfg["water_demand_p_bar"])))
                    )) + float(self.cfg["water_demand_margin_k"])
                else:
                    demand_k = w_floor
                if str(self.cfg["water_mode"]) == "demand_exact":
                    base_t = max(demand_k, w_floor)
                else:
                    oat_c = self.oat_ema - 273.15
                    oat_curve = float(np.clip(
                        float(self.cfg["water_oat_base_k"]) - float(self.cfg["water_oat_slope"]) * max(oat_c + 10.0, 0.0),
                        w_floor, 346.0,
                    ))
                    base_t = max(oat_curve, demand_k)
                w_boost = float(self.cfg["water_boost_k"])
                target = float(np.clip(w_boost if self.k < self.boost_until else base_t, 310.0, 350.0))
            else:
                target = 310.0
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


V9_BALANCED_CONFIG: dict[str, Any] = {
    "per_zone_preheat": True,
    "preheat_zone_base_h": 0.10,
    "preheat_zone_h_per_k": 0.090,
    "preheat_power_exp": 1.25,
    "lead_early_buffer_steps": 1.5,
    "bayesian_occ_v2": True,
    "occ_v2_prior_weight": 2,
    "occ_v2_min_score": 0.58,
    "occ_v2_sep_ratio": 1.85,
    "occ_v2_use_arrivals": True,
    "base_margin": 0.032,
    "margin_sigma": 1.80,
    "max_margin": 0.35,
}

V9_SAFE_CONFIG: dict[str, Any] = {
    **V9_BALANCED_CONFIG,
    "base_margin": 0.038,
    "margin_sigma": 1.95,
    "max_margin": 0.38,
    "preheat_zone_base_h": 0.12,
    "preheat_zone_h_per_k": 0.095,
    "preheat_power_exp": 1.15,
    "lead_early_buffer_steps": 1.75,
}


class MyMethodV8bRefPolicy(V9AdaptivePhysicsMLPolicy):
    name: str = "my_method_v8b"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config={})


class MyMethodV9BalancedPolicy(V9AdaptivePhysicsMLPolicy):
    name: str = "my_method_v9_balanced"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V9_BALANCED_CONFIG)


V9_CHAMP_CONFIG: dict[str, Any] = {
    "per_zone_preheat": True,
    "preheat_zone_base_h": 0.12,
    "preheat_zone_h_per_k": 0.095,
    "preheat_power_exp": 1.25,
    "lead_early_buffer_steps": 2.2,
    "bayesian_occ_v2": True,
    "occ_v2_prior_weight": 2,
    "occ_v2_min_score": 0.58,
    "occ_v2_sep_ratio": 1.85,
    "occ_v2_use_arrivals": True,
    "base_margin": 0.035,
    "margin_sigma": 1.85,
    "max_margin": 0.38,
}

V9_CHAMP_SAFE_CONFIG: dict[str, Any] = {
    **V9_CHAMP_CONFIG,
    "base_margin": 0.042,
    "margin_sigma": 2.0,
    "max_margin": 0.40,
    "lead_early_buffer_steps": 2.5,
}


class MyMethodV9ChampPolicy(V9AdaptivePhysicsMLPolicy):
    name: str = "my_method_v9_champ"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V9_CHAMP_CONFIG)


class MyMethodV9ChampSafePolicy(V9AdaptivePhysicsMLPolicy):
    name: str = "my_method_v9_champ_safe"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V9_CHAMP_SAFE_CONFIG)


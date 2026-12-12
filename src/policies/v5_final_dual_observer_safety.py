"""Stage 05 (Final) Policy: Dual-Observer ARX OccupancySense V5/V6 + 6-Step Neighbor-Wall Domino Shield."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:
    _ndimage = None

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


class V5FinalDualObserverSafetyPolicy:
    """V15 Champion: V14 Dual-Observer ARX + 6-Step Neighbor-Wall Domino Shield & Integer-Plausibility/Gap-Z OccupancySense V6 Safety."""

    name: str = "v15_champion"

    # --- Plant physical constants ---
    AIR_WK: float = 1.2 * 1006.0
    COIL_WK: float = 4180.0 * 1000.0 * 0.108 / 3600.0
    DISCHARGE_LIMIT: float = 308.15
    DESIGN_PRESSURE: float = 2000.0
    PRESSURE_FLOOR: float = 200.0
    DAMPER_FLOOR: float = 0.10
    RECIRCULATION_CAP: float = 0.70
    FAN_EFFICIENCY: float = 0.90
    COOLING_COP: float = 3.5
    STEP_SECONDS: float = 300.0
    PERSON_W: float = 70.0
    TANK_J_PER_K: float = 4180.0 * 1000.0 * 1.5

    # --- Verified V10/V11 physics hyperparameters ---
    COMFORT_W_PER_K: float = 30000.0
    COMFORT_QUAD_COEFF: float = 2.0
    ZONE_J_PER_M2K: float = 3620.0
    MASS_W_PER_M2K: float = 7.5
    MASS_RATE: float = 0.022
    GAIN_STEP_W_PER_M2: float = 8.0
    DISTURBANCE_RATE: float = 0.50
    GAIN_RATE: float = 0.04
    NEIGHBOR_W_PER_M_K: float = 2.0

    BASE_MARGIN: float = 0.038
    MARGIN_SIGMA: float = 1.90
    MAX_MARGIN: float = 0.40
    SIZE_MARGIN_EXP: float = 0.50
    SIZE_MARGIN_LO: float = 0.65
    SIZE_MARGIN_HI: float = 1.65
    LOW_NOISE_THR: float = 0.015
    LOW_NOISE_DISCOUNT: float = 0.40
    MIN_MARGIN_FLOOR: float = 0.016

    SETBACK_COLD: float = 12.0
    SETBACK_WARM: float = 10.0

    # Clean energy-balanced boiler
    HOT_WATER_IDLE: float = 310.0
    HOT_WATER_BOOST: float = 350.0
    WATER_FLOOR_K: float = 315.0
    WATER_OAT_BASE_K: float = 336.0
    WATER_OAT_SLOPE: float = 0.8
    WATER_DEMAND_P_BAR: float = 16.0
    WATER_DEMAND_MARGIN_K: float = 2.0
    WATER_IDLE_STEPS: int = 1
    WATER_EOD_DROP_H: float = 1.25
    WATER_BOOST_STEPS: int = 12
    PUMP_PRESSURE_MULT: float = 1.001

    # EOD & holiday
    EOD_SHUTOFF_STEPS: int = 1
    EMPTY_CONFIRM_MAX_H: float = 1.0
    BAYESIAN_EMPTY_P: float = 1e-4

    # Per-Zone Late-Start Pre-Conditioning + Calibrated 06:00 Buffer
    PREHEAT_ZONE_BASE_H: float = 0.12
    PREHEAT_ZONE_H_PER_K: float = 0.095
    PREHEAT_POWER_EXP: float = 1.25
    LEAD_MAX_HOURS: float = 3.0
    LEAD_EARLY_BUFFER_STEPS: float = 3.0
    PREHEAT_FINISH_LOCK_H: float = 0.42
    PREHEAT_MIN_IDLE_WAKE_H: float = 0.35

    # OccupancySense V2.1
    OCC_ENABLED: bool = True
    OCC_ONE: tuple[float, float] = (0.62, 1.50)
    OCC_TWO_TOLERANCE: float = 0.42
    OCC_GRAY: float = 0.45
    OCC_MAX_SPREAD: float = 0.30
    OCC_SIGNATURE_RANGE: tuple[float, float] = (0.3, 3.0)
    OCC_RELEASE_COLD: float = 10.0
    OCC_RELEASE_WARM: float = 10.0
    OCC_V2_PRIOR_WEIGHT: int = 2
    OCC_V2_MIN_SCORE: float = 0.58
    OCC_V2_SEP_RATIO: float = 1.85
    OCC_V2_ARRIVAL_COV_MIN: float = 0.84
    OCC_V3_MIN_SCORE: float = 0.60
    OCC_V3_MF_MIN_SCORE: float = 0.58
    OCC_V3_MIN_Z: float = 3.10
    OCC_V3_SEP_RATIO: float = 1.85
    OCC_V3_MAX_MAD_Z: float = 2.3
    OCC_V3_MAX_MOVED: int = 6

    # Gated 2nd-Order Online RLS Storage ARX Heating Guard
    ARX_MIN_STEPS: int = 24
    ARX_ERROR_RATIO: float = 0.90
    ARX_MAX_PRIOR_ERR_K: float = 0.055
    ARX_MIN_SHORTFALL_K: float = 0.025
    ARX_GUARD_LIMIT_K: float = 0.25
    ARX_GUARD_HOURS: float = 2.0
    ARX_REFINEMENT_PASSES: int = 2

    # --- V11 Batch-ML (Train on opening days -> refit nightly -> apply on later days) ---
    ML_WARMUP_STEPS: int = 288
    ML_REFIT_EVERY: int = 288
    ML_BUFFER_MAX: int = 2016
    CONFORMAL_QUANTILE: float = 0.94
    CONFORMAL_BLEND: float = 0.60
    CONFORMAL_MIN_SAMPLES: int = 96
    CONFORMAL_SCALE: float = 1.15
    EOD_ML_MIN_H: float = 0.75
    EOD_ML_MAX_H: float = 2.75
    EOD_ML_SAFETY_K: float = 313.0

    FINE_SETPOINTS = np.arange(285.0, 305.01, 0.5)
    EXTRA_RECIRCS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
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

        self.area, ext_area, wall_len = self._parse_geometry(meta.get("zone_map"))
        self.ext_ua = np.maximum(0.5, ext_area * 1.3)
        self.nbr_G = wall_len * self.NEIGHBOR_W_PER_M_K if self.NEIGHBOR_W_PER_M_K > 0.0 else np.zeros((self.nz, self.nz))
        self.nbr_G_sum = self.nbr_G.sum(axis=1)

        med_area = max(float(np.median(self.area)), 1.0)
        ratio = med_area / np.maximum(self.area, 1.0)
        self.size_scale_m = np.clip(ratio ** self.SIZE_MARGIN_EXP, self.SIZE_MARGIN_LO, self.SIZE_MARGIN_HI)

        _, v_hi, _, _ = self._norm_limits("reheat_valve_percentage_command", 0.0, 1.0)
        _, p_hi, _, _ = self._norm_limits("differential_pressure_setpoint", 0.0, 20.0)
        self.valve_cap = min(1.0, max(v_hi, 0.1))
        self.pump_cap = max(p_hi, 1.0)

        self.reset()

    def _find(self, exact: str, suffix: str) -> int | None:
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _parse_geometry(self, zone_map: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            if _ndimage is not None:
                label, num = _ndimage.label(interior, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
                if num != self.nz:
                    return fallback_area, fallback_ext, wall_mat
                sizes = np.bincount(label.ravel())[1:]
                ext_grid = grid == 2
                wall_grid = grid == 1
                ext_mask = np.zeros(grid.shape, dtype=np.int32)
                rows, cols = grid.shape
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    r1_s, r1_e = max(0, -dr), rows - max(0, dr)
                    c1_s, c1_e = max(0, -dc), cols - max(0, dc)
                    ext_mask[r1_s:r1_e, c1_s:c1_e] += ext_grid[r1_s + dr:r1_e + dr, c1_s + dc:c1_e + dc].astype(np.int32)
                    r2_s, r2_e = max(0, -2 * dr), rows - max(0, 2 * dr)
                    c2_s, c2_e = max(0, -2 * dc), cols - max(0, 2 * dc)
                    nbr1_w = wall_grid[r2_s + dr:r2_e + dr, c2_s + dc:c2_e + dc]
                    nbr2_ext = ext_grid[r2_s + 2 * dr:r2_e + 2 * dr, c2_s + 2 * dc:c2_e + 2 * dc]
                    ext_mask[r2_s:r2_e, c2_s:c2_e] += (nbr1_w & nbr2_ext).astype(np.int32)
                ext_edges = np.bincount(label.ravel(), weights=ext_mask.ravel())[1:]
                n_comp = int(num)
            else:
                label = np.zeros(grid.shape, dtype=np.int32)
                sizes_l: list[int] = []
                ext_l: list[int] = []
                rows, cols = grid.shape
                for start in np.flatnonzero(interior.ravel()):
                    r0, c0 = divmod(int(start), cols)
                    if label[r0, c0]:
                        continue
                    tag = len(sizes_l) + 1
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
                    sizes_l.append(count)
                    ext_l.append(ext)
                if len(sizes_l) != self.nz:
                    return fallback_area, fallback_ext, wall_mat
                sizes = np.asarray(sizes_l, dtype=float)
                ext_edges = np.asarray(ext_l, dtype=float)
                n_comp = len(sizes_l)

            tag_to_zone = np.full(n_comp + 1, -1, dtype=np.int32)
            areas = fallback_area.copy()
            exts = fallback_ext.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < n_comp:
                    areas[i] = max(4.0, 0.04 * float(sizes[number]))
                    exts[i] = max(0.0, float(ext_edges[number]) * 0.2 * 3.0)
                    tag_to_zone[number + 1] = i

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
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.mass: np.ndarray | None = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen: np.ndarray | None = None
        self.applied: list[tuple[Any, ...]] = []
        self.last_flow = self.area.copy()
        self.ahu_was_on = np.zeros(self.na, dtype=bool)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.oat_ema: float | None = None
        self.last_valid_water: float | None = None
        self.innovation: np.ndarray | None = None
        self.sensitivity: np.ndarray | None = None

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

        # V11/V13 Nightly Batch-ML & OccupancySense state
        self.ml_next_fit_step = self.ML_WARMUP_STEPS
        self.buf_occ_err: list[np.ndarray] = []
        self.conf_lo_margin: np.ndarray | None = None
        self.conf_hi_margin: np.ndarray | None = None
        self.buf_coil_X: list[np.ndarray] = []
        self.buf_coil_y: list[float] = []
        self.coil_W: np.ndarray | None = None
        self.coil_ml_ready = False
        self.coil_aftern_ema: float | None = None
        self.occ_sigma_p: np.ndarray | None = None
        self.occ_pending: tuple[float, int, np.ndarray, float] | None = None
        self.last_active_mask = np.ones(self.nz, dtype=bool)
        self.applied_active: list[np.ndarray] = []
        self.arx_innovation: np.ndarray | None = None
        self.arx_sensitivity: np.ndarray | None = None
        self.occ_sigma_1: np.ndarray | None = None
        self.occ_sigma_2: np.ndarray | None = None
        self.samples_arx: list[float] = []
        self.occ_rel_step = np.full(n, -10 ** 6, dtype=np.int64)
        self._nbr_adj = (self.nbr_G > 0.0) if self.nbr_G is not None else np.zeros((n, n), dtype=bool)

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

    def _fit_batch_ml_models(self) -> None:
        """Nightly Batch-ML refit: Asymmetric Split-Conformal Quantiles + Afternoon Coil Forecaster."""
        if len(self.buf_occ_err) >= self.CONFORMAL_MIN_SAMPLES:
            errs = np.asarray(self.buf_occ_err, dtype=float)
            q_cold = np.quantile(np.maximum(-errs, 0.0), self.CONFORMAL_QUANTILE, axis=0) * self.CONFORMAL_SCALE
            q_hot = np.quantile(np.maximum(errs, 0.0), self.CONFORMAL_QUANTILE, axis=0) * self.CONFORMAL_SCALE
            self.conf_lo_margin = np.clip(q_cold, self.MIN_MARGIN_FLOOR, self.MAX_MARGIN)
            self.conf_hi_margin = np.clip(q_hot, self.MIN_MARGIN_FLOOR, self.MAX_MARGIN)

        if len(self.buf_coil_y) >= 48:
            Xc = np.asarray(self.buf_coil_X, dtype=float)
            yc = np.asarray(self.buf_coil_y, dtype=float)
            if float(np.max(yc)) > 500.0:
                reg = np.diag([1.0, 20.0, 20.0, 20.0, 20.0])
                try:
                    self.coil_W = np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ yc)
                    self.coil_ml_ready = True
                except np.linalg.LinAlgError:
                    self.coil_ml_ready = False

    def _predict_remaining_coil_joules(self, hour: float, oat_k: float) -> float | None:
        if not self.coil_ml_ready or self.coil_W is None:
            return None
        end_h = self.day_end - 1.0 / 12.0
        if hour >= end_h:
            return 0.0
        h_grid = np.arange(hour, end_h + 1e-6, 1.0 / 12.0)
        h_rel = (h_grid - 12.0) / 7.0
        cold_dt = max(293.0 - oat_k, 0.0) / 20.0
        feats = np.column_stack((
            np.ones_like(h_rel),
            h_rel,
            h_rel * h_rel,
            np.full_like(h_rel, cold_dt),
            cold_dt * h_rel,
        ))
        q_pred = np.maximum(0.0, feats @ self.coil_W)
        return float(np.sum(q_pred) * self.STEP_SECONDS)

    def _nbr_heat(self, temp: np.ndarray) -> np.ndarray:
        if self.NEIGHBOR_W_PER_M_K <= 0.0:
            return np.zeros_like(temp)
        return self.nbr_G @ temp - self.nbr_G_sum * temp

    def _step_model(self, temperature: np.ndarray, record: tuple[Any, ...], load: np.ndarray) -> np.ndarray:
        conductance, supply, coil = record[0], record[1], record[2]
        nbr_q = self._nbr_heat(temperature)
        return (
            temperature
            + self.gain * (coil + conductance * supply + self.coupling * record[4] + load + nbr_q)
        ) / (1.0 + self.gain * (conductance + self.coupling))

    def _mode_load(self, mode: bool) -> np.ndarray:
        return self.load + (self.mode_step if mode else 0.0)

    def _arx_predict_step(
        self, group: np.ndarray, temp_g: np.ndarray, delta_g: np.ndarray,
        prev_rec: tuple[Any, ...], cond_g: np.ndarray, sup_g: np.ndarray,
        coil_g: np.ndarray, outside: float, mode: bool,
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

    def _compute_arx_occ_residuals(self, reading: np.ndarray) -> None:
        """Compute 1-step ARX residual & person heat sensitivity BEFORE _observe mutates ARX state."""
        self.arx_innovation = None
        self.arx_sensitivity = None
        if self.seen is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            prev_rec = self.applied[-3] if len(self.applied) >= 3 else None
            prev_p = (
                prev_rec[0] * (prev_rec[1] - self.seen) + prev_rec[2]
                if prev_rec is not None else np.zeros(self.nz)
            )
            out_z = rec[5]
            before = np.column_stack((
                np.ones(self.nz),
                np.clip((out_z - self.seen) / 20.0, -5.0, 5.0),
                np.clip(self.arx_prev_delta, -8.0, 8.0),
                np.clip(prev_p / 1000.0, -100.0, 100.0),
                np.full(self.nz, float(rec[3])),
            ))
            th = self.arx_theta
            mult = 1.0 + th[:, 1] / 20.0
            g_a = th[:, 5] / 1000.0
            drift_a = np.einsum("ij,ij->i", th[:, :5], before) + self.arx_res
            pred_a = (mult * self.seen + drift_a + g_a * (rec[0] * rec[1] + rec[2])) / (mult + g_a * rec[0])
            self.arx_innovation = np.clip(reading - pred_a, -3.0, 3.0)
            self.arx_sensitivity = g_a / np.maximum(mult + g_a * rec[0], 1e-9)

    def _observe(self, reading: np.ndarray) -> None:
        self._compute_arx_occ_residuals(reading)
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

            # Collect signed occupied prediction residuals for Split-Conformal ML
            if record[3] and not changed:
                self.buf_occ_err.append(error.copy())
                if len(self.buf_occ_err) > self.ML_BUFFER_MAX:
                    del self.buf_occ_err[0]

            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness

            nbr_q = self._nbr_heat(old_seen)
            drive = (
                record[2]
                + record[0] * (record[1] - predicted)
                + self.coupling * (record[4] - predicted)
                + total
                + nbr_q
            )
            self.gain = np.clip(
                self.gain
                + self.GAIN_RATE
                * error
                * (1.0 + self.gain * (record[0] + self.coupling))
                * drive
                / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )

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

        if self.k >= self.ml_next_fit_step:
            self._fit_batch_ml_models()
            self.ml_next_fit_step = self.k + self.ML_REFIT_EVERY

    def _capacity(self) -> int:
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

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
        min_gap_z: float = 0.0,
        max_overshoot: float = 0.48,
    ) -> np.ndarray:
        """Assign verified credits via integer-plausibility LLR, gap-z, physical cap, and background separation."""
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
            max_k = np.minimum(slots_left - credit, rem_movers).astype(float)
            max_plausible = max_k + max_overshoot
            k_near = np.clip(np.round(np.maximum(rem, 1.0)), 1.0, np.maximum(max_k, 1.0))
            int_dev = np.abs(rem - k_near)
            gap_z = (rem - max(bg_best, 0.0)) / sig_eff
            cand_mask = (
                elig
                & (rem >= min_score)
                & (rem <= max_plausible)
                & (int_dev <= max_overshoot)
                & (z_scores >= min_z)
                & (gap_z >= min_gap_z)
                & (rem >= sep_ratio * max(bg_best, 0.15))
            )
            if not np.any(cand_mask):
                break
            llr = np.where(cand_mask, (rem * rem - 2.0 * int_dev * int_dev) / (2.0 * sig_eff * sig_eff), -1e9)
            z_best = int(np.argmax(llr))
            credit[z_best] += 1
        return credit

    def _v6_mark_released(self, room_cap: np.ndarray) -> None:
        newly = (~self.released) & (self.departures >= room_cap)
        if np.any(newly):
            self.released |= newly
            self.occ_rel_step[newly] = self.k

    def _v6_nbr_shield_mult(self) -> np.ndarray:
        """6-step sigma shield for neighbors of newly-released cooling rooms."""
        mult = np.ones(self.nz, dtype=float)
        if np.any(self._nbr_adj):
            recent = self.released & ((self.k - self.occ_rel_step) <= 6)
            if self.seen is not None:
                recent = recent & ((self.arx_curr_delta < -0.05) | (self.seen < self.comfort[0]))
            if np.any(recent):
                affected = np.any(self._nbr_adj[:, recent], axis=1) & (~self.released)
                mult[affected] = 1.45
        return mult

    def _v3s_room_cap(self, capacity: int) -> np.ndarray:
        """Exact Pigeonhole Principle upper bound on per-room occupants from credited arrivals."""
        if self.peak <= 0.0:
            return np.full(self.nz, capacity, dtype=int)
        missed = max(0, int(round(self.peak)) - self.arrivals_credited)
        if missed < capacity:
            return np.minimum(capacity, self.arrivals + missed)
        return np.full(self.nz, capacity, dtype=int)

    def _v5_center(self, raw: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        """Subtract global and per-AHU medians, ignoring invalid zones if a mask is supplied."""
        if valid is None:
            surprise = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    surprise[group] = raw[group] - np.median(raw[group])
            return surprise
        if not np.any(valid):
            return np.zeros(self.nz, dtype=float)
        surprise = raw - np.median(raw[valid])
        for group in self.members:
            gm = group[valid[group]]
            if gm.size >= 4:
                surprise[group] = raw[group] - np.median(raw[gm])
        return np.where(valid, surprise, 0.0)

    def _v5_fuse(
        self, p1: np.ndarray, p2: np.ndarray, arx_ok: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse-variance fusion of 1-node observer and 2nd-order RLS ARX observer."""
        mad1 = 1.4826 * float(np.median(np.abs(p1)))
        std1 = np.maximum(self.occ_sigma_1, max(mad1, 0.06))
        w1 = 1.0 / (std1 * std1)
        if np.any(arx_ok):
            mad2 = 1.4826 * float(np.median(np.abs(p2[arx_ok])))
            std2 = np.maximum(self.occ_sigma_2, max(mad2, 0.04))
            w2 = np.where(arx_ok, 1.0 / (std2 * std2), 0.0)
        else:
            w2 = np.zeros(self.nz, dtype=float)
        w_sum = np.maximum(w1 + w2, 1e-12)
        people = (w1 * p1 + w2 * p2) / w_sum
        sigma_fused = np.maximum(self.occ_sigma_p, 1.0 / np.sqrt(w_sum))
        return people, np.clip(sigma_fused, 0.08, 1.20)

    def _sense(self, obs: np.ndarray) -> None:
        """OccupancySense V5: Dual-Observer (1-node + 2nd-order RLS ARX) Bayesian LLR + Consistency & Neighbor Guards."""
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
            self.occ_rel_step[:] = -10 ** 6
            self.leaving = False
            self.day_off = False
            self.occ_pending = None
            return
        self.peak = max(self.peak, count)
        if older is None:
            return

        if self.innovation is not None and self.sensitivity is not None:
            sens1 = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
            if (
                self.k >= 36
                and self.arx_innovation is not None
                and self.arx_sensitivity is not None
            ):
                arx_ok = (
                    np.isfinite(self.arx_innovation)
                    & np.isfinite(self.arx_sensitivity)
                    & (self.arx_sensitivity > 1e-7)
                    & (self.arx_err < 0.15)
                )
            else:
                arx_ok = np.zeros(self.nz, dtype=bool)

            if self.occ_sigma_1 is None:
                self.occ_sigma_1 = np.clip(np.maximum(0.12, self.noise / sens1), 0.06, 1.20)
            if self.occ_sigma_2 is None:
                if np.any(arx_ok):
                    sens2_safe = np.maximum(self.PERSON_W * np.where(arx_ok, self.arx_sensitivity, 1e-3), 1e-9)
                    s2_init = np.clip(np.maximum(0.08, self.arx_err / sens2_safe), 0.04, 1.20)
                    self.occ_sigma_2 = np.where(arx_ok, s2_init, 0.15)
                else:
                    self.occ_sigma_2 = np.full(self.nz, 0.15, dtype=float)
            if self.occ_sigma_p is None:
                self.occ_sigma_p = self.occ_sigma_1.copy()

            sig1 = float(np.median(self.samples)) if len(self.samples) >= 3 else float(
                np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
            )
            sig2 = float(np.median(self.samples_arx)) if len(self.samples_arx) >= 3 else float(
                np.median(self.samples_arx + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
            )
            now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

            if previous == older and now_flag and count > 0.0:
                s1_q = self._v5_center(self.innovation / sens1)
                p1_q = s1_q / max(sig1, 0.25)
                self.occ_sigma_1 = np.clip(0.96 * self.occ_sigma_1 + 0.04 * np.minimum(np.abs(p1_q), 1.5), 0.06, 1.20)
                if np.any(arx_ok):
                    sens2 = np.maximum(self.PERSON_W * self.arx_sensitivity, 1e-9)
                    raw2_q = np.where(arx_ok, self.arx_innovation / sens2, 0.0)
                    s2_q = self._v5_center(raw2_q, arx_ok)
                    p2_q = s2_q / max(sig2, 0.25)
                    sig2_upd = np.clip(0.96 * self.occ_sigma_2 + 0.04 * np.minimum(np.abs(p2_q), 1.5), 0.04, 1.20)
                    self.occ_sigma_2 = np.where(arx_ok, sig2_upd, self.occ_sigma_2)
                else:
                    p2_q = np.zeros(self.nz, dtype=float)
                p_q, _ = self._v5_fuse(p1_q, p2_q, arx_ok)
                self.occ_sigma_p = np.clip(0.96 * self.occ_sigma_p + 0.04 * np.minimum(np.abs(p_q), 1.5), 0.06, 1.20)

            if previous != older:
                self.occ_pending = None
            elif self.occ_pending is not None and not self.day_off and count > 0.0 and not (float(np.mean(arx_ok)) > 0.5):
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
                    sigma_mf = np.maximum(self.occ_sigma_1, 0.08) / math.sqrt(1.25)
                    capacity = self._capacity()
                    if p_sign > 0.0 and not self.leaving:
                        slots = np.maximum(0, capacity - self.arrivals)
                        cr2 = self._v3s_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V3_MF_MIN_SCORE, max(self.OCC_V3_MIN_Z, 3.1), self.OCC_V3_SEP_RATIO,
                            min_gap_z=2.50,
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
                            min_gap_z=2.70,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.departures += cr2
                            self._v6_mark_released(room_cap)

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
        sens1 = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
        s1_c = self._v5_center(sign * self.innovation / sens1)
        if (
            self.k >= 36
            and self.arx_innovation is not None
            and self.arx_sensitivity is not None
        ):
            arx_ok = (
                np.isfinite(self.arx_innovation)
                & np.isfinite(self.arx_sensitivity)
                & (self.arx_sensitivity > 1e-7)
                & (self.arx_err < 0.15)
            )
        else:
            arx_ok = np.zeros(self.nz, dtype=bool)
        if np.any(arx_ok):
            sens2 = np.maximum(self.PERSON_W * self.arx_sensitivity, 1e-9)
            raw2 = np.where(arx_ok, sign * self.arx_innovation / sens2, 0.0)
            s2_c = self._v5_center(raw2, arx_ok)
        else:
            s2_c = np.zeros(self.nz, dtype=float)

        if moved == 1 and self.nz >= 3:
            order = np.argsort(s1_c)
            best, second = float(s1_c[order[-1]]), float(s1_c[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(s1_c)))
            low_s, high_s = self.OCC_SIGNATURE_RANGE
            if low_s < best < high_s and best > 8.0 * max(spread, 1e-4) and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
            if float(np.mean(arx_ok)) > 0.8:
                o2 = np.argsort(s2_c)
                b2, sec2 = float(s2_c[o2[-1]]), float(s2_c[o2[-2]])
                sp2 = 1.4826 * float(np.median(np.abs(s2_c[arx_ok])))
                if low_s < b2 < high_s and b2 > 8.0 * max(sp2, 1e-4) and b2 > 3.0 * max(sec2, 0.0):
                    self.samples_arx.append(b2)
                    if len(self.samples_arx) > 400:
                        del self.samples_arx[0]

        max_moved = max(self.OCC_V3_MAX_MOVED, self.nz // 4)
        if self.day_off or moved > max_moved:
            return

        sig1 = float(np.median(self.samples)) if len(self.samples) >= 3 else float(
            np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
        )
        sig2 = float(np.median(self.samples_arx)) if len(self.samples_arx) >= 3 else float(
            np.median(self.samples_arx + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
        )
        p1 = s1_c / max(sig1, 0.25)
        p2 = s2_c / max(sig2, 0.25)
        if self.occ_sigma_1 is None:
            self.occ_sigma_1 = np.clip(np.maximum(0.12, self.noise / sens1), 0.06, 1.20)
        if self.occ_sigma_2 is None:
            self.occ_sigma_2 = np.full(self.nz, 0.15, dtype=float)
        if self.occ_sigma_p is None:
            self.occ_sigma_p = self.occ_sigma_1.copy()

        people, sigma_fused = self._v5_fuse(p1, p2, arx_ok)
        if change < 0.0 and np.any(~self.released):
            check_ppl = people[~self.released]
        else:
            check_ppl = people
        if float(np.max(check_ppl)) > float(moved) + 1.5:
            return
        mad_z = 1.4826 * float(np.median(np.abs(people / np.maximum(sigma_fused, 0.08))))
        if mad_z > self.OCC_V3_MAX_MAD_Z and float(np.max(people / np.maximum(sigma_fused, 0.08))) < 4.5:
            return

        people_cred = np.where(arx_ok & ((p2 < 0.40) | (p1 < 0.0)), np.minimum(people, 0.35), people)
        if self.nbr_G is not None and np.any(self.nbr_G > 0.0):
            nbr_jump = np.maximum(0.0, sign * self.arx_curr_delta) + 0.5 * np.maximum(0.0, sign * self.arx_prev_delta)
            adj_mask = self.nbr_G > 0.0
            max_nbr_jump = np.max(np.where(adj_mask, nbr_jump[None, :], 0.0), axis=1)
            nbr_shock = np.maximum(0.0, max_nbr_jump - 0.30)
            sigma_fused = np.clip(np.sqrt(sigma_fused * sigma_fused + (0.65 * nbr_shock) ** 2), 0.08, 1.50)
            people_cred = np.where(max_nbr_jump > 0.45, np.minimum(people_cred, 0.35), people_cred)

        nbr_mult = self._v6_nbr_shield_mult() if change < 0.0 else None
        if nbr_mult is not None:
            sigma_fused = np.clip(sigma_fused * nbr_mult, 0.08, 1.80)

        capacity = self._capacity()
        if change > 0.0:
            slots = np.maximum(0, capacity - self.arrivals)
            credit = self._v3s_partial_credit(
                people_cred, sigma_fused, slots, moved,
                0.64, 3.40, 1.95,
                min_gap_z=2.50,
            )
            cred_n = int(credit.sum())
            if cred_n > 0:
                self.arrivals += credit
                self.arrivals_credited += cred_n
            if cred_n < moved and not (float(np.mean(arx_ok)) > 0.5):
                rem_ppl1 = np.where(credit > 0, 0.0, p1)
                self.occ_pending = (1.0, moved - cred_n, rem_ppl1, sig1)
            return

        room_cap = self._v3s_room_cap(capacity)
        mad_f = 1.4826 * float(np.median(np.abs(people)))
        if mad_f <= 0.25:
            exact_ok = True
            credit_exact = np.zeros(self.nz, dtype=int)
            occ_lo, occ_hi = self.OCC_ONE
            for zone in range(self.nz):
                if self.released[zone]:
                    continue
                value = float(people_cred[zone])
                if value >= occ_lo:
                    if nbr_mult is not None and nbr_mult[zone] > 1.01 and value < 0.80:
                        exact_ok = False
                        break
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
                self._v6_mark_released(room_cap)
                return

        slots = np.maximum(0, room_cap - self.departures)
        credit = self._v3s_partial_credit(
            people_cred, sigma_fused, slots, moved,
            0.60, 3.20, 1.85,
            min_gap_z=2.70,
        )
        cred_n = int(credit.sum())
        if cred_n > 0:
            self.departures += credit
            self._v6_mark_released(room_cap)
        if cred_n < moved and not (float(np.mean(arx_ok)) > 0.5):
            rem_ppl1 = np.where(credit > 0, 0.0, p1)
            self.occ_pending = (-1.0, moved - cred_n, rem_ppl1, sig1)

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
        cold_gap = np.maximum(0.0, comfort_low - estimate)
        hot_gap = np.maximum(0.0, estimate - comfort_high)
        gap_z = np.maximum(cold_gap, hot_gap)
        mass_ref = self.mass if self.mass is not None else estimate
        mass_cold_gap = np.maximum(0.0, comfort_low - mass_ref)
        frozen_slab = mass_cold_gap > 17.0
        lead_max_z = np.where(frozen_slab, 8.0, self.LEAD_MAX_HOURS)
        slab_extra = np.where(frozen_slab, 0.25 * (mass_cold_gap - 15.0), 0.0)
        lead_z = np.clip(
            (self.PREHEAT_ZONE_BASE_H + self.PREHEAT_ZONE_H_PER_K * gap_z + slab_extra) * self.lead_scale,
            self.PREHEAT_MIN_IDLE_WAKE_H,
            lead_max_z,
        )
        active_z = (wait <= lead_z) | (wait <= self.PREHEAT_MIN_IDLE_WAKE_H)
        if np.any(active_z):
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.LEAD_EARLY_BUFFER_STEPS)
            if wait <= self.PREHEAT_FINISH_LOCK_H:
                frac_heat = np.full(self.nz, min(1.0, 1.0 / steps_left))
                frac_cool = min(1.0, 1.0 / steps_left)
            else:
                exp_z = np.where(
                    frozen_slab,
                    np.clip(self.PREHEAT_POWER_EXP - 0.06 * (mass_cold_gap - 17.0), 0.80, self.PREHEAT_POWER_EXP),
                    self.PREHEAT_POWER_EXP,
                )
                frac_heat = np.minimum(1.0, (1.0 / steps_left) ** exp_z)
                frac_cool = min(1.0, (1.0 / steps_left) ** self.PREHEAT_POWER_EXP)
            lo_ramp = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac_heat, comfort_low)
            hi_ramp = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac_cool, comfort_high)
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
            q_tot = float(np.sum(delivered))
            self.coil_aftern_ema = q_tot if self.coil_aftern_ema is None else (0.90 * self.coil_aftern_ema + 0.10 * q_tot)
            h_rel = (hour - 12.0) / 7.0
            cold_dt = max(293.0 - mean_oat, 0.0) / 20.0
            self.buf_coil_X.append(np.array([1.0, h_rel, h_rel * h_rel, cold_dt, cold_dt * h_rel], dtype=float))
            self.buf_coil_y.append(q_tot)
            if len(self.buf_coil_y) > 600:
                del self.buf_coil_X[0]
                del self.buf_coil_y[0]

        if self.water_slot:
            if (not now) and engaged and self.mass is not None and np.any((self.comfort[0] - self.mass) > 17.0):
                self.boost_until = max(self.boost_until, self.k + self.WATER_BOOST_STEPS)

            eod_drop = now and hours_left <= self.WATER_EOD_DROP_H
            if now:
                avail_j = self.TANK_J_PER_K * max(0.0, water - 312.0)
                ema_rem_j = (1.30 * self.coil_aftern_ema * hours_left * 3600.0) if (self.coil_aftern_ema is not None) else None
                if hours_left <= self.EOD_ML_MIN_H:
                    eod_drop = True
                elif hours_left <= 4.5:
                    if self.coil_ml_ready:
                        rem_ml = self._predict_remaining_coil_joules(hour, mean_oat)
                        rem_j = min(rem_ml, ema_rem_j) if (rem_ml is not None and ema_rem_j is not None) else (
                            rem_ml if rem_ml is not None else ema_rem_j
                        )
                    else:
                        rem_j = ema_rem_j
                    eod_drop = (rem_j is not None) and (avail_j >= rem_j)
                else:
                    eod_drop = False

            suppress_boost = eod_drop
            if p_dec > 9.0 and (not suppress_boost) and (not now or hours_left > 0.0):
                self.boost_until = self.k + self.WATER_BOOST_STEPS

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

# Backwards-compatible alias matching original submission class name
V15ChampionPolicy = V5FinalDualObserverSafetyPolicy

__all__ = ['V5FinalDualObserverSafetyPolicy', 'V15ChampionPolicy']

"""V7 Heat-Balance Synchronized Pulse-and-Coast Policy (Upgraded `my_method`).

Combines:
  - The team's `my_method` (`V6PulseAndCoastPolicy`) Pulse-and-Coast philosophy
    upgraded into exact 2-node multi-step amortized cycle optimization:
        J(candidate, pulse) = EnergyCost_ON / (1 + N_coast_2node) + ComfortPenalty
    which directly attacks the 30% mandatory outside-air ventilation tax and
    200 Pa fan floor by synchronizing all zones on an AHU to pulse-charge
    together and coast together with the AHU completely OFF.
  - Exact 1-step observation delay observer (2-node Air + Slab + optional
    Neighbor Wall Conduction + schedule internal gain step learning).
  - Exact continuous fan pressure (`P_exact`) and exact zero-chiller
    free-cooling economizer (`r_free`) augmenting the operating-point search.
  - Exact competition TOU + carbon dynamic `ELECTRIC_WEIGHT(hour, day)`.
  - Clean energy-balanced hot-water setpoint scheduling (no sawtooth exploit).
  - Per-zone 70 W body-heat occupancy departure sensing (`OccupancySense`).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


def _natural(text: Any) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


# Exact PG&E commercial TOU electricity prices (cents/kWh) & carbon (kg/MWh)
# from smart_buildings/smart_control/reward/electricity_energy_cost.py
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
# Mean gas price ~$7.75 / 293.07 kWh = 2.644 cents/kWh; gas CO2 = 187.2 kg/MWh
_GAS_CENTS_KWH = 2.644
_GAS_CARBON_KG_MWH = 187.2


def _compute_elec_weight(hour: float, day: int | None) -> float:
    h = int(hour) % 24
    is_weekend = day is not None and day >= 5
    pe = float(_WEEKEND_ELEC_CENTS[h] if is_weekend else _WEEKDAY_ELEC_CENTS[h])
    ce = float(_ELEC_CARBON_KG_MWH[h])
    # Normalized weights from SetpointEnergyCarbonRegretFunction:
    # max_elec_rate = 80k/AHU, max_gas_rate = 205k/AHU -> ratio 80:205
    e_denom = 80.0 * pe + 205.0 * _GAS_CENTS_KWH
    c_denom = 80.0 * ce + 205.0 * _GAS_CARBON_KG_MWH
    w_elec = pe / e_denom + ce / c_denom
    w_gas = _GAS_CENTS_KWH / e_denom + _GAS_CARBON_KG_MWH / c_denom
    return float(w_elec / max(w_gas, 1e-12))


class V7HeatBalancePulsePolicy:
    """Parameterized V7 policy supporting exhaustive ablation & grid sweeps."""

    name: str = "my_method_v7"

    # --- Plant constants from public simulator ---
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

    # --- Default baseline (= Method 4 defaults when all new features off) ---
    DEFAULT_CONFIG: dict[str, Any] = {
        # Observer & physics
        "mass_w_per_m2k": 8.0,
        "mass_rate": 0.022,
        "neighbor_w_per_m_k": 0.0,       # Wall coupling per meter of shared wall (0 = off)
        "disturbance_rate": 0.50,
        "gain_rate": 0.04,
        # Comfort margins
        "base_margin": 0.06,
        "margin_sigma": 2.5,
        "max_margin": 0.50,
        # Exact continuous dispatch & dynamic TOU weights
        "dynamic_elec_weight": False,
        "static_elec_weight": 1.9,
        "exact_continuous_p": False,
        "exact_free_recirc": False,
        "comfort_w_per_k": 30000.0,
        # Synchronized Pulse-and-Coast (the key breakthrough!)
        "pulse_enabled": False,
        "pulse_mode": "amortized",        # "amortized" | "hysteresis"
        "pulse_heat_k": 0.60,             # Direct hysteresis heating pulse amplitude [K]
        "pulse_cool_k": 0.60,             # Direct hysteresis cooling pulse amplitude [K]
        "pulse_max_p": 2000.0,            # Max fan pressure allowed during hysteresis pulse [Pa]
        "pulse_heat_levels": (0.0, 0.45, 0.95, 1.50),
        "pulse_cool_levels": (0.0, 0.45, 0.95, 1.50),
        "pulse_max_coast_steps": 10,
        "pulse_sync_all_zones": True,     # Also charge nearby non-breaching zones in sync
        "pulse_eod_taper_h": 0.75,        # Taper pulse to 0 over last N hours before evening
        "pulse_cost_discount": 1.0,       # Discount/penalty on future coast steps (<1 conservative)
        "pulse_allow_heat": True,
        "pulse_allow_cool": True,
        # TOU pre-cooling before 12:00 peak
        "tou_precool_k": 0.0,             # Extra cooling shift before 12:00 peak on weekdays
        "tou_precool_start_h": 10.0,      # Start hour of TOU pre-cooling ramp
        "tou_precool_min_oat_k": 291.0,   # Only TOU pre-cool when OAT EMA exceeds this [K]
        # Morning pre-conditioning & empty day detection
        "empty_confirm_hours": 1.0,
        "bayesian_empty": False,          # Exact Bernoulli arrival empty-day confirmation
        "bayesian_empty_p": 1e-4,         # Max false-positive probability for empty day
        "lead_base_hours": 0.20,
        "lead_hours_per_k": 0.11,
        "lead_min_hours": 0.5,
        "lead_max_hours": 3.0,
        "lead_early_buffer_steps": 3.0,   # Method 4 uses 3.0 (15 min early)
        "late_preheat_power": 1.0,        # >1 pushes heating closer to 06:00 (convex ramp)
        # Clean hot-water management (zero sawtooth!)
        "water_mode": "m4",               # "m4" | "tight" | "oat_ema" | "demand_exact"
        "hot_water_active": 332.0,
        "hot_water_idle": 310.0,
        "hot_water_boost": 350.0,
        "water_idle_steps": 24,
        "water_eod_drop_h": 0.0,          # Drop boiler target to idle N hours before 19:00
        "water_demand_p_bar": 14.0,       # Target pump pressure [bar] for demand_exact water temp
        "water_margin_k": 3.0,            # Safety margin above exact needed water temp [K]
        "water_floor_k": 314.0,           # Minimum active water setpoint [K]
        "pump_pressure_mult": 1.03,
        # Occupancy sensing
        "occ_enabled": True,
        "occ_min_samples": 8,
        "occ_release_cold": 3.0,
        "occ_release_warm": 10.0,
        "occ_one_low": 0.62,
        "occ_one_high": 1.50,
    }

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    ZONE_J_PER_M2K = 3620.0
    GAIN_STEP_W_PER_M2 = 8.0
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_SIGNATURE_RANGE = (0.3, 3.0)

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
        self.n_obs = len(names)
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

        self.area, self.wall_len_mat = self._parse_geometry(meta.get("zone_map"))
        # Neighbor conductance matrix (W/K) between zones across shared 3m-tall interior partitions
        # wall_len_mat[i, j] is shared wall length in meters
        w_per_m_k = float(self.cfg["neighbor_w_per_m_k"])
        self.nbr_G = self.wall_len_mat * w_per_m_k if w_per_m_k > 0.0 else np.zeros((self.nz, self.nz))
        self.nbr_G_sum = self.nbr_G.sum(axis=1)

        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self.reset()

    def _find(self, exact: str, suffix: str) -> int | None:
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _parse_geometry(self, zone_map: Any) -> tuple[np.ndarray, np.ndarray]:
        """Extract floor area (m2) and shared interior wall length (m) per zone pair."""
        fallback_area = np.full(self.nz, 120.0)
        wall_mat = np.zeros((self.nz, self.nz), dtype=float)
        if zone_map is None:
            return fallback_area, wall_mat
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback_area, wall_mat
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes: list[int] = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback_area, wall_mat

            tag_to_zone = np.full(len(sizes) + 1, -1, dtype=np.int32)
            out = fallback_area.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
                    tag_to_zone[number + 1] = i

            if float(self.cfg["neighbor_w_per_m_k"]) > 0.0:
                # Interior walls are 1 cell (0.2m) thick separating two room labels
                # Vertical walls: label[:, :-2] != label[:, 2:] with wall between
                for dr, dc in ((0, 2), (2, 0)):
                    if dr == 0:
                        a = label[:, :-2]
                        mid = label[:, 1:-1]
                        b = label[:, 2:]
                    else:
                        a = label[:-2, :]
                        mid = label[1:-1, :]
                        b = label[2:, :]
                    mask = (mid == 0) & (a > 0) & (b > 0) & (a != b)
                    if np.any(mask):
                        za = tag_to_zone[a[mask]]
                        zb = tag_to_zone[b[mask]]
                        valid = (za >= 0) & (zb >= 0) & (za != zb)
                        if np.any(valid):
                            np.add.at(wall_mat, (za[valid], zb[valid]), 0.2)
                            np.add.at(wall_mat, (zb[valid], za[valid]), 0.2)
            return out, wall_mat
        except Exception:
            return fallback_area, wall_mat

    def reset(self) -> None:
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)
        self.coupling = float(self.cfg["mass_w_per_m2k"]) * self.area
        self.mass: np.ndarray | None = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen: np.ndarray | None = None
        self.applied: list[tuple[Any, ...]] = []
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.oat_ema: float | None = None
        self.innovation: np.ndarray | None = None
        self.sensitivity: np.ndarray | None = None
        # Occupancy sensing
        self.count_1: float | None = None
        self.count_2: float | None = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples: list[float] = []
        self.stats: dict[str, Any] = {
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "ahu_on_steps": 0,
            "ahu_off_steps": 0,
            "pulse_steps": 0,
            "shortfall_k": 0.0,
        }

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value: float, key: str, default: float) -> float:
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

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

    def _encode(self, key: str, value: Any, low: float, high: float) -> Any:
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _nbr_heat(self, temp: np.ndarray) -> np.ndarray:
        if float(self.cfg["neighbor_w_per_m_k"]) <= 0.0:
            return np.zeros_like(temp)
        return self.nbr_G @ temp - self.nbr_G_sum * temp

    def _step_model(self, temperature: np.ndarray, record: tuple[Any, ...], load: np.ndarray) -> np.ndarray:
        conductance, supply, coil = record[0], record[1], record[2]
        nbr_q = self._nbr_heat(temperature)
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load + nbr_q)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode: bool) -> np.ndarray:
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading: np.ndarray) -> None:
        self.innovation = None
        self.sensitivity = None
        mass_rate = float(self.cfg["mass_rate"])
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + mass_rate * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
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
                self.load = self.load + float(self.cfg["disturbance_rate"]) * error * stiffness
            nbr_q = self._nbr_heat(self.seen)
            drive = (
                record[2]
                + record[0] * (record[1] - predicted)
                + self.coupling * (record[4] - predicted)
                + total
                + nbr_q
            )
            self.gain = np.clip(
                self.gain
                + float(self.cfg["gain_rate"])
                * error
                * (1.0 + self.gain * (record[0] + self.coupling))
                * drive
                / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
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
            self.stats["departures_seen"] += int(round(-change))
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
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    # -------------------------------------------------------------- targets
    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, np.ndarray]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        base_m = float(self.cfg["base_margin"])
        sigma_m = float(self.cfg["margin_sigma"])
        max_m = float(self.cfg["max_margin"])
        margin = np.clip(base_m + sigma_m * self.noise, base_m, max_m)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        active_mask = np.zeros(self.nz, dtype=bool)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            if bool(self.cfg["bayesian_empty"]):
                # Exact Bernoulli arrival empty-day confirmation:
                # P(0 arrivals in k steps) = (1 - 1/36)^(N * k) <= p_tol
                n_est = max(float(self.nz), float(self.peak))
                p_tol = float(self.cfg["bayesian_empty_p"])
                k_req = math.ceil(math.log(max(p_tol, 1e-12)) / (n_est * math.log(35.0 / 36.0)))
                confirm_h = float(np.clip(k_req / 12.0, 0.25, float(self.cfg["empty_confirm_hours"])))
            else:
                confirm_h = float(self.cfg["empty_confirm_hours"])
            empty = np.isfinite(count) and count == 0.0 and elapsed >= confirm_h
            if empty:
                return idle_low, idle_high, now, False, active_mask
            low, high = comfort_low.copy(), comfort_high.copy()
            active_mask[:] = True

            # Optional weekday TOU pre-cooling shift right before 12:00 peak (18c -> 20c)
            tou_pc = float(self.cfg["tou_precool_k"])
            tou_start = float(self.cfg["tou_precool_start_h"])
            tou_min_oat = float(self.cfg["tou_precool_min_oat_k"])
            if (
                tou_pc > 0.0
                and (day is None or day <= 4)
                and (tou_start <= hour < 12.0)
                and (self.oat_ema is None or self.oat_ema >= tou_min_oat)
            ):
                ramp = (hour - tou_start) / max(12.0 - tou_start, 0.25)
                high = np.maximum(low + 0.25, high - tou_pc * ramp)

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
                active_mask &= ~gone
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True, active_mask

        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(
            np.clip(
                (float(self.cfg["lead_base_hours"]) + float(self.cfg["lead_hours_per_k"]) * max(gap, 0.0))
                * self.lead_scale,
                float(self.cfg["lead_min_hours"]),
                float(self.cfg["lead_max_hours"]),
            )
        )
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - float(self.cfg["lead_early_buffer_steps"]))
            p_pow = float(self.cfg["late_preheat_power"])
            # Standard linear ramp when p_pow == 1.0; convex late ramp when p_pow > 1.0
            frac = min(1.0, (1.0 / steps_left) ** p_pow) if p_pow != 1.0 else (1.0 / steps_left)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True, active_mask
        return idle_low, idle_high, now, False, active_mask

    # ------------------------------------------------------------- dispatch
    def _eval_candidates(
        self,
        p: np.ndarray,
        s: np.ndarray,
        r: np.ndarray,
        temp: np.ndarray,
        gain: np.ndarray,
        tie: np.ndarray,
        pull: np.ndarray,
        lo_tgt: np.ndarray,
        hi_tgt: np.ndarray,
        lo_legal: np.ndarray,
        hi_legal: np.ndarray,
        back: float,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        elec_w: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized closed-form solve across C operating points for target [lo_tgt, hi_tgt]."""
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]  # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)

        need_low = (lo_tgt - temp) / gain + tie * lo_tgt - pull
        need_high = (hi_tgt - temp) / gain + tie * hi_tgt - pull
        lo = lo_tgt[None, :]
        hi = hi_tgt[None, :]
        nl = need_low[None, :]
        nh = need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply),
            0.0,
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
        # Comfort miss is ALWAYS measured against legal safety band [lo_legal, hi_legal]!
        miss = np.maximum(lo_legal[None, :] - after, 0.0) + np.maximum(after - hi_legal[None, :], 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        energy_cost = elec_w * (fan + chiller) + coil.sum(axis=1)
        return conductance, supply, coil, after, miss, energy_cost

    def _build_candidates(
        self,
        temp: np.ndarray,
        gain: np.ndarray,
        tie: np.ndarray,
        pull: np.ndarray,
        lo_tgt: np.ndarray,
        hi_tgt: np.ndarray,
        back: float,
        outside: float,
        water: float,
        max_flow: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build operating-point grid, optionally augmented with exact continuous P & r_free."""
        p_list = [self.grid_p]
        s_list = [self.grid_s]
        r_list = [self.grid_r]

        extra_sr: list[tuple[float, float]] = []
        if bool(self.cfg["exact_free_recirc"]) and outside < back - 0.2:
            for s_val in self.SETPOINTS:
                if outside < s_val < back:
                    r_free = float(np.clip((s_val - outside) / (back - outside), 0.0, self.RECIRCULATION_CAP))
                    extra_sr.append((float(s_val), r_free))
            if extra_sr:
                s_arr = np.array([x[0] for x in extra_sr])
                r_arr = np.array([x[1] for x in extra_sr])
                pe, se = np.meshgrid(self.PRESSURES, s_arr, indexing="ij")
                _, re_ = np.meshgrid(self.PRESSURES, r_arr, indexing="ij")
                p_list.append(pe.ravel())
                s_list.append(se.ravel())
                r_list.append(re_.ravel())

        if bool(self.cfg["exact_continuous_p"]):
            # For each (s, r) solve exact minimum continuous pressure P_exact
            s_base, r_base = np.meshgrid(self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
            s_flat = s_base.ravel()
            r_flat = r_base.ravel()
            if extra_sr:
                s_flat = np.concatenate([s_flat, np.array([x[0] for x in extra_sr])])
                r_flat = np.concatenate([r_flat, np.array([x[1] for x in extra_sr])])

            mixed = r_flat * back + (1.0 - r_flat) * outside
            supply = np.minimum(s_flat, mixed)[:, None]
            hot = min(self.DISCHARGE_LIMIT, water)
            nl = ((lo_tgt - temp) / gain + tie * lo_tgt - pull)[None, :]
            nh = ((hi_tgt - temp) / gain + tie * hi_tgt - pull)[None, :]
            g_max_2000 = (self.AIR_WK * max_flow)[None, :]

            # Required conductance for heating & cooling at each (s, r)
            span = np.maximum(hot - lo_tgt[None, :], 0.5)
            g_h_req = np.where(
                supply > lo_tgt[None, :] + 0.5,
                np.maximum(0.0, nl) / np.maximum(supply - lo_tgt[None, :], 0.5),
                np.maximum(0.0, nl) / span,
            )
            g_c_req = np.where(
                supply < hi_tgt[None, :] - 0.3,
                np.maximum(0.0, -nh) / np.maximum(hi_tgt[None, :] - supply, 0.3),
                0.0,
            )
            g_req = np.maximum(g_h_req, g_c_req)
            # Exact P so max(g_req / g_max_2000) == sqrt(P / 2000) -> P = 2000 * max_ratio^2
            ratio = np.max(g_req / np.maximum(g_max_2000, 1e-6), axis=1)
            p_exact = np.clip(self.DESIGN_PRESSURE * (ratio ** 2) * 1.005, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)
            p_list.append(p_exact)
            s_list.append(s_flat)
            r_list.append(r_flat)

        return np.concatenate(p_list), np.concatenate(s_list), np.concatenate(r_list)

    def _rollout_coast_steps(
        self,
        after: np.ndarray,
        mass_now: np.ndarray,
        gain: np.ndarray,
        tie: np.ndarray,
        load_eff: np.ndarray,
        lo_legal: np.ndarray,
        hi_legal: np.ndarray,
        max_steps: int,
    ) -> np.ndarray:
        """Exact vectorized 2-node OFF rollout returning fractional coast steps (C,)."""
        c_count = after.shape[0]
        if max_steps <= 0:
            return np.zeros(c_count, dtype=float)
        mass_rate = float(self.cfg["mass_rate"])
        t = after.copy()
        m = mass_now[None, :] + mass_rate * (t - mass_now[None, :])
        alive = np.ones(c_count, dtype=bool)
        coast = np.zeros(c_count, dtype=float)
        denom = 1.0 + gain[None, :] * tie[None, :]
        g = gain[None, :]
        ti = tie[None, :]
        ld = load_eff[None, :]
        lo = lo_legal[None, :]
        hi = hi_legal[None, :]
        discount = float(self.cfg["pulse_cost_discount"])
        w_step = 1.0

        for _ in range(max_steps):
            if not np.any(alive):
                break
            t_next = (t + g * (ld + ti * m)) / denom
            m_next = m + mass_rate * (t_next - m)
            breach_lo = np.maximum(lo - t_next, 0.0)
            breach_hi = np.maximum(t_next - hi, 0.0)
            breached = np.any((breach_lo > 0.0) | (breach_hi > 0.0), axis=1)

            # Fractional interpolation for candidates breaching on this step
            newly_dead = alive & breached
            if np.any(newly_dead):
                # Compute min fraction across zones that crossed a bound
                dt = t_next[newly_dead] - t[newly_dead]
                frac_lo = np.where(
                    (t_next[newly_dead] < lo) & (dt < -1e-9),
                    np.clip((t[newly_dead] - lo) / np.maximum(-dt, 1e-9), 0.0, 1.0),
                    1.0,
                )
                frac_hi = np.where(
                    (t_next[newly_dead] > hi) & (dt > 1e-9),
                    np.clip((hi - t[newly_dead]) / np.maximum(dt, 1e-9), 0.0, 1.0),
                    1.0,
                )
                frac = np.min(np.minimum(frac_lo, frac_hi), axis=1)
                coast[newly_dead] += w_step * frac
                alive[newly_dead] = False

            coast[alive] += w_step
            t = t_next
            m = m_next
            w_step *= discount

        return coast

    def _dispatch(
        self,
        group: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        load_eff: np.ndarray,
        mass: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        engaged: bool,
        elec_w: float,
        pulse_scale: float,
        max_coast_cap: int,
        active_group: np.ndarray,
    ) -> dict[str, Any]:
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load_eff + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        comfort_w = float(self.cfg["comfort_w_per_k"])
        cost_off = comfort_w * float(miss_off.sum())

        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": 305.0,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
            "pulsed": False,
        }
        if cost_off <= 0.0 or not engaged:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        # --- Determine pulse target levels to evaluate ---
        do_pulse = bool(self.cfg["pulse_enabled"]) and pulse_scale > 0.05 and max_coast_cap >= 1
        pulse_mode = str(self.cfg["pulse_mode"])
        heat_breach = float(np.sum(np.maximum(low - floating, 0.0)))
        cool_breach = float(np.sum(np.maximum(floating - high, 0.0)))

        # Build list of (lo_tgt, hi_tgt, is_pulse)
        target_specs: list[tuple[np.ndarray, np.ndarray, bool]] = []
        if do_pulse and pulse_mode == "hysteresis":
            # Direct Synchronized Pulse-and-Coast: when AHU must turn ON, charge all active
            # drifting zones inside [low, high] by pulse_k so ALL zones coast OFF together!
            sync_all = bool(self.cfg["pulse_sync_all_zones"])
            drift = floating - temp
            lo_p = low.copy()
            hi_p = high.copy()
            pulsed_flag = False
            if heat_breach > 0.0 and heat_breach >= cool_breach and bool(self.cfg["pulse_allow_heat"]):
                a = float(self.cfg["pulse_heat_k"]) * pulse_scale
                if a > 0.02:
                    mask = active_group & (drift < 0.05 if sync_all else (floating < low + a))
                    lo_p = np.where(mask, np.minimum(low + a, high - 0.15), low)
                    pulsed_flag = True
            elif cool_breach > 0.0 and cool_breach >= heat_breach and bool(self.cfg["pulse_allow_cool"]):
                a = float(self.cfg["pulse_cool_k"]) * pulse_scale
                if a > 0.02:
                    mask = active_group & (drift > -0.05 if sync_all else (floating > high - a))
                    hi_p = np.where(mask, np.maximum(high - a, low + 0.15), high)
                    pulsed_flag = True
            target_specs.append((lo_p, hi_p, pulsed_flag))
            # Safety fallback if capped pulse cannot meet legal comfort band
            if pulsed_flag and float(self.cfg["pulse_max_p"]) < 2000.0:
                target_specs.append((low, high, False))
        else:
            target_specs.append((low, high, False))
            if do_pulse:
                sync_all = bool(self.cfg["pulse_sync_all_zones"])
                drift = floating - temp
                if heat_breach > 0.0 and heat_breach >= cool_breach and bool(self.cfg["pulse_allow_heat"]):
                    for amp in self.cfg["pulse_heat_levels"]:
                        a = float(amp) * pulse_scale
                        if a <= 0.02:
                            continue
                        mask = active_group & (drift < 0.02 if sync_all else (floating < low + a))
                        lo_p = np.where(mask, np.minimum(low + a, high - 0.15), low)
                        target_specs.append((lo_p, high, True))
                if cool_breach > 0.0 and cool_breach >= heat_breach and bool(self.cfg["pulse_allow_cool"]):
                    for amp in self.cfg["pulse_cool_levels"]:
                        a = float(amp) * pulse_scale
                        if a <= 0.02:
                            continue
                        mask = active_group & (drift > -0.02 if sync_all else (floating > high - a))
                        hi_p = np.where(mask, np.maximum(high - a, low + 0.15), high)
                        target_specs.append((low, hi_p, True))

        best_score = cost_off
        best_plan = off

        for lo_tgt, hi_tgt, is_pulse in target_specs:
            if (not is_pulse) and pulse_mode == "hysteresis" and best_plan["run"] == 1 and best_plan["miss"] <= 0.01:
                continue
            p_arr, s_arr, r_arr = self._build_candidates(
                temp, gain, tie, pull, lo_tgt, hi_tgt, back, outside, water, max_flow
            )
            if is_pulse and pulse_mode == "hysteresis":
                p_cap = float(self.cfg["pulse_max_p"])
                if p_cap < 2000.0:
                    keep = p_arr <= p_cap
                    if np.any(keep):
                        p_arr, s_arr, r_arr = p_arr[keep], s_arr[keep], r_arr[keep]

            conductance, supply, coil, after, miss, energy_cost = self._eval_candidates(
                p_arr, s_arr, r_arr, temp, gain, tie, pull,
                lo_tgt, hi_tgt, low, high, back, outside, water, max_flow, elec_w,
            )
            miss_sum = miss.sum(axis=1)

            if do_pulse and pulse_mode == "amortized":
                # Amortized objective: pick top-K by raw energy+comfort, then rollout exact 2-node coast
                raw_obj = energy_cost + comfort_w * miss_sum
                k_top = min(32, raw_obj.size)
                top_idx = np.argpartition(raw_obj, k_top - 1)[:k_top]
                coast = self._rollout_coast_steps(
                    after[top_idx], mass, gain, tie, load_eff, low, high, max_coast_cap
                )
                amort_obj = energy_cost[top_idx] / (1.0 + coast) + comfort_w * miss_sum[top_idx]
                local_best = int(np.argmin(amort_obj))
                idx = int(top_idx[local_best])
                score = float(amort_obj[local_best])
            else:
                obj = energy_cost + comfort_w * miss_sum
                idx = int(np.argmin(obj))
                score = float(obj[idx])

            if score < best_score:
                best_score = score
                full_best = self.AIR_WK * max_flow * math.sqrt(float(p_arr[idx]) / self.DESIGN_PRESSURE)
                best_plan = {
                    "run": 1,
                    "pressure": float(p_arr[idx]),
                    "setpoint": float(s_arr[idx]),
                    "recirc": float(r_arr[idx]),
                    "damper": np.clip(conductance[idx] / np.maximum(full_best, 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[idx],
                    "supply": np.full(group.size, float(supply[idx, 0])),
                    "coil": coil[idx],
                    "miss": float(miss_sum[idx]),
                    "pulsed": is_pulse,
                }

        return best_plan

    # --------------------------------------------------------------- action
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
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

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_rate = float(self.cfg["mass_rate"])
        mass_now = self.mass + mass_rate * (estimate - self.mass)

        low, high, now, engaged, active_mask = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag) + self._nbr_heat(estimate)

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        mean_oat = float(np.mean(outside)) if outside.size else 290.0
        self.oat_ema = mean_oat if self.oat_ema is None else (0.97 * self.oat_ema + 0.03 * mean_oat)

        water = (
            self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0)
            if self.water_col is not None
            else 330.0
        )
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        elec_w = (
            _compute_elec_weight(hour, day)
            if bool(self.cfg["dynamic_elec_weight"])
            else float(self.cfg["static_elec_weight"])
        )

        # Compute pulse scale & max coast steps (taper to 0 near evening departure!)
        hours_left = max(0.0, self.day_end - hour) if now else 0.0
        taper_h = float(self.cfg["pulse_eod_taper_h"])
        if now and engaged:
            pulse_scale = min(1.0, hours_left / max(taper_h, 1e-6)) if taper_h > 0.0 else 1.0
            max_coast_cap = min(int(self.cfg["pulse_max_coast_steps"]), max(0, int(hours_left * 12.0) - 1))
        else:
            pulse_scale = 0.0
            max_coast_cap = 0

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
                float(outside[a]), water, max_flow[group], engaged,
                elec_w, pulse_scale, max_coast_cap, active_mask[group],
            )
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            if plan.get("pulsed"):
                self.stats["pulse_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]

            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        # Hot water pump & clean energy-balanced boiler setpoint
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        p_mult = float(self.cfg["pump_pressure_mult"])
        pressure = float(np.clip(np.max(want) ** 2 * p_mult, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)

        if self.water_slot:
            w_mode = str(self.cfg["water_mode"])
            idle_t = float(self.cfg["hot_water_idle"])
            active_t = float(self.cfg["hot_water_active"])
            boost_t = float(self.cfg["hot_water_boost"])
            idle_steps = int(self.cfg["water_idle_steps"])
            eod_drop_h = float(self.cfg["water_eod_drop_h"])

            if pressure > 9.0:
                self.boost_until = self.k + (12 if w_mode != "m4" else 36)

            if not engaged or (now and eod_drop_h > 0.0 and hours_left <= eod_drop_h):
                target = idle_t
            elif w_mode == "demand_exact":
                # Exact minimum boiler water temperature required by active coils
                # (100% energy-balanced, zero sawtooth!)
                if self.heat_clock < idle_steps:
                    p_tgt = max(float(self.cfg["water_demand_p_bar"]), 1.0)
                    active_c = coil > 1.0
                    if np.any(active_c):
                        t_need = float(np.max(
                            supply[active_c] + coil[active_c] / (self.COIL_WK * math.sqrt(p_tgt))
                        )) + float(self.cfg["water_margin_k"])
                    else:
                        t_need = float(self.cfg["water_floor_k"])
                    if self.k < self.boost_until:
                        t_need = max(t_need, boost_t)
                    target = float(np.clip(max(t_need, float(self.cfg["water_floor_k"])), idle_t, boost_t))
                else:
                    target = idle_t
            elif w_mode == "oat_ema":
                # Smooth climate-adaptive water setpoint (no sawtooth!)
                oat_c = self.oat_ema - 273.15
                base_t = float(np.clip(336.0 - 0.8 * max(oat_c + 10.0, 0.0), 316.0, 346.0))
                if self.heat_clock < idle_steps:
                    target = boost_t if self.k < self.boost_until else base_t
                else:
                    target = idle_t
            elif w_mode == "tight":
                # Hold tank only as hot as coils need; drop immediately when idle
                if self.heat_clock < idle_steps:
                    if self.k < self.boost_until:
                        target = boost_t
                    elif pressure > 4.0:
                        target = active_t
                    else:
                        target = min(active_t, 322.0)
                else:
                    target = idle_t
            else:
                target = idle_t
                if self.heat_clock < idle_steps:
                    target = boost_t if self.k < self.boost_until else active_t
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)

        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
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


# Stage 3 zero-leakage tuning champions
V7_CLEAN_CONFIG: dict[str, Any] = {
    "water_mode": "oat_ema",
    "water_idle_steps": 1,
    "water_eod_drop_h": 1.25,
    "pump_pressure_mult": 1.002,
    "bayesian_empty": True,
    "bayesian_empty_p": 3e-4,
    "occ_min_samples": 3,
    "occ_release_cold": 10.0,
    "base_margin": 0.015,
    "margin_sigma": 1.0,
    "max_margin": 0.25,
    "exact_continuous_p": False,
    "exact_free_recirc": True,
    "dynamic_elec_weight": True,
    "tou_precool_k": 0.0,
    "lead_early_buffer_steps": 1.0,
    "lead_base_hours": 0.12,
    "lead_hours_per_k": 0.095,
    "mass_w_per_m2k": 5.0,
}

V7_SAFE_CONFIG: dict[str, Any] = {
    **V7_CLEAN_CONFIG,
    "base_margin": 0.022,
    "margin_sigma": 1.25,
    "max_margin": 0.30,
    "lead_early_buffer_steps": 1.5,
    "lead_base_hours": 0.16,
    "lead_hours_per_k": 0.105,
    "bayesian_empty_p": 1e-4,
    "occ_min_samples": 4,
}


V7_PRO_CONFIG: dict[str, Any] = {
    # Zero-comfort-risk physics upgrades on top of rock-solid 2-node Heat-Balance Dispatch
    "water_mode": "oat_ema",
    "water_idle_steps": 1,
    "water_eod_drop_h": 1.25,
    "pump_pressure_mult": 1.002,
    "bayesian_empty": True,
    "bayesian_empty_p": 1e-4,
    "occ_min_samples": 6,
    "occ_release_cold": 10.0,
    "base_margin": 0.055,
    "margin_sigma": 2.3,
    "max_margin": 0.45,
    "exact_continuous_p": False,
    "exact_free_recirc": True,
    "dynamic_elec_weight": True,
    "tou_precool_k": 0.0,
    "lead_early_buffer_steps": 2.5,
    "lead_base_hours": 0.18,
    "lead_hours_per_k": 0.105,
    "mass_w_per_m2k": 8.0,
}

V7_PRO_M6_CONFIG: dict[str, Any] = {
    **V7_PRO_CONFIG,
    "mass_w_per_m2k": 6.5,
    "base_margin": 0.045,
    "margin_sigma": 2.0,
    "water_mode": "demand_exact",
    "water_demand_p_bar": 16.0,
    "water_margin_k": 2.5,
    "water_floor_k": 314.0,
    "water_eod_drop_h": 1.50,
}


class MyMethodV7CleanPolicy(V7HeatBalancePulsePolicy):
    name: str = "my_method_v7_clean"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V7_CLEAN_CONFIG)


class MyMethodV7SafePolicy(V7HeatBalancePulsePolicy):
    name: str = "my_method_v7_safe"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V7_SAFE_CONFIG)


class MyMethodV7ProPolicy(V7HeatBalancePulsePolicy):
    name: str = "my_method_v7_pro"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V7_PRO_CONFIG)


class MyMethodV7ProM6Policy(V7HeatBalancePulsePolicy):
    name: str = "my_method_v7_pro_m6"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec, config=V7_PRO_M6_CONFIG)


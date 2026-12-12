"""Plan V1 — Stage 1.1: Inter-Zone Geometry & Neighbor Wall Conduction.

Upgrades ``V1PhysicsHeatBalancePolicy`` with:
- Full ``_parse_geometry`` (replaces ``_floor_areas``) extracting floor areas,
  exterior wall areas, and shared inter-zone wall lengths.
- Inter-zone wall conduction ``_nbr_heat`` (``NEIGHBOR_W_PER_M_K = 2.0``)
  integrated into ``_step_model``, ``_observe``, and ``_decide``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:
    _ndimage = None

from .v1_physics_heat_balance import V1PhysicsHeatBalancePolicy, _compute_elec_weight, _natural


class V1_1GeometryNbrPolicy(V1PhysicsHeatBalancePolicy):
    """Stage 1.1: V1 Physics Heat-Balance + Inter-Zone Wall Conduction."""

    name: str = "v1_1_geometry_nbr"
    NEIGHBOR_W_PER_M_K: float = 2.0

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec)
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        for a, group in enumerate(self.members):
            self.zone_ahu[group] = a
        self.area, ext_area, wall_len = self._parse_geometry(self.meta.get("zone_map"))
        self.ext_ua = np.maximum(0.5, ext_area * 1.3)
        self.nbr_G = wall_len * self.NEIGHBOR_W_PER_M_K if self.NEIGHBOR_W_PER_M_K > 0.0 else np.zeros((self.nz, self.nz))
        self.nbr_G_sum = self.nbr_G.sum(axis=1)
        self.reset()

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
                    exts[i] = max(0.0, ext_edges[number] * 0.2 * 3.0)
                    tag_to_zone[number + 1] = i

            if self.NEIGHBOR_W_PER_M_K > 0.0:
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

    def _nbr_heat(self, temp: np.ndarray) -> np.ndarray:
        if self.NEIGHBOR_W_PER_M_K <= 0.0:
            return np.zeros_like(temp)
        return self.nbr_G @ temp - self.nbr_G_sum * temp

    def _step_model(self, temperature: np.ndarray, record: tuple[Any, ...], load: np.ndarray) -> np.ndarray:
        conductance, supply, coil = record[0], record[1], record[2]
        nbr_q = self._nbr_heat(temperature)
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load + nbr_q)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _observe(self, reading: np.ndarray) -> None:
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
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
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            nbr_q = self._nbr_heat(self.seen)
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total + nbr_q
            self.gain = np.clip(
                self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
        self.seen = reading.copy()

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
                float(outside[a]), water, max_flow[group], engaged, elec_w,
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


__all__ = ["V1_1GeometryNbrPolicy"]

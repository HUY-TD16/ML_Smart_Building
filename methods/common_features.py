"""Shared building metadata parser, geometry extractor, and physics utilities.

Used by all 3 SOTA method folders to ensure zero hardcoding of observation/action
indices and 100% compatibility with both `smart_buildings/evaluate.py` and
`kaggle_evaluation/smart_buildings_inference_server.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation

# Exact simulator physical constants (from smart_control/simulator & reward)
SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
STATIC_PRESSURE_MIN_PA = 200.0
STATIC_PRESSURE_MAX_PA = 2000.0
WATER_TEMP_MIN_K = 310.0
WATER_TEMP_MAX_K = 350.0
WATER_DP_MAX_BAR = 20.0
MAX_RECIRCULATION = 0.70
MIN_DAMPER = 0.10
MAX_DISCHARGE_AIR_K = 308.15  # 35 C VAV coil cap
COOLING_COP = 3.5
FAN_EFFICIENCY = 0.90
AIR_DENSITY = 1.2
AIR_HEAT_CAPACITY = 1006.0
ECON_K_PER_PA = COOLING_COP / (FAN_EFFICIENCY * AIR_DENSITY * AIR_HEAT_CAPACITY)  # ~0.00322 K/Pa

# PG&E Weekday electricity price (cents/kWh) and Google US-SVL carbon intensity (kg/MWh)
WEEKDAY_ELEC_PRICE_CENTS = np.array([
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
], dtype=np.float64)

CARBON_KG_PER_MWH = np.array([
    88.20, 87.79, 87.88, 87.83, 88.00, 88.20,
    89.71, 93.98, 98.86, 100.79, 101.39, 101.78,
    102.59, 103.44, 104.14, 104.74, 102.07, 97.04,
    93.58, 92.46, 91.73, 90.69, 89.77, 89.00,
], dtype=np.float64)


def norm_to_phys(val_norm: float, vmin: float, vmax: float) -> float:
    return vmin + 0.5 * (float(val_norm) + 1.0) * (vmax - vmin)


def phys_to_norm(val_phys: float, vmin: float, vmax: float) -> float:
    if vmax <= vmin:
        return 0.0
    return float(np.clip(2.0 * (val_phys - vmin) / (vmax - vmin) - 1.0, -1.0, 1.0))


def comfort_regret_per_zone(temp_k: float, lo_k: float, hi_k: float, w_k: float = 5.0) -> float:
    """Exact simulator per-zone comfort shortfall (linear <= 5K, quadratic > 5K)."""
    if temp_k < lo_k:
        dev = lo_k - temp_k
    elif temp_k > hi_k:
        dev = temp_k - hi_k
    else:
        return 0.0
    if dev <= w_k:
        return dev / w_k
    return 1.0 + ((dev - w_k) / w_k) ** 2


class BuildingContext:
    """Pre-parsed static index tables and spatial graph structure for one building.

    Constructed once in `Policy.__init__` so `get_action` runs in <0.5 ms with
    zero string lookups.
    """

    def __init__(self, metadata: Mapping[str, Any], action_spec: Any = None) -> None:
        self.meta = metadata
        self.action_spec = action_spec
        self.n_discrete = int(metadata["n_discrete_action"])
        self.n_continuous = int(metadata["n_continuous_action"])
        self.field_names: list[str] = list(metadata["observation_field_names"])
        self.name_to_idx: dict[str, int] = {n: i for i, n in enumerate(self.field_names)}

        self.temp_indices: list[int] = list(metadata["temp_indices"])
        self.pressure_indices: list[int] = list(metadata["pressure_indices"])
        self.recirculation_indices: list[int] = list(metadata.get("recirculation_indices", []))
        self.water_indices: list[int] = list(metadata["water_indices"])
        self.zone_action_indices: dict[str, dict[str, int]] = dict(metadata.get("zone_action_indices", {}))
        self.num_ahus = len(self.temp_indices)

        # Schedule & bands
        self.morning_start_hour = float(metadata.get("morning_start_hour", 6))
        self.evening_start_hour = float(metadata.get("evening_start_hour", 19))
        self.comfort_low, self.comfort_high = map(float, metadata.get("comfort_temp_window", (294.0, 297.0)))
        self.eco_low, self.eco_high = map(float, metadata.get("eco_temp_window", (289.0, 298.0)))

        # Normalization constants for zone temperature & occupancy
        obs_norm = metadata.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zt_mean = float(zt_norm.get("sample_mean", 295.0))
        self.zt_std = float(zt_norm.get("sample_std", 5.0))

        # Action physical bounds (read from metadata if present, else defaults)
        act_norm = metadata.get("action_normalization_metadata", {})
        sat_n = act_norm.get("supply_air_temperature_setpoint", {})
        self.sat_min = float(sat_n.get("min_native_value", SUPPLY_AIR_MIN_K))
        self.sat_max = float(sat_n.get("max_native_value", SUPPLY_AIR_MAX_K))
        sp_n = act_norm.get("supply_air_static_pressure_setpoint", {})
        self.sp_min = float(sp_n.get("min_native_value", 0.0))
        self.sp_max = float(sp_n.get("max_native_value", STATIC_PRESSURE_MAX_PA))
        wt_n = act_norm.get("supply_water_temperature_setpoint", {})
        self.wt_min = float(wt_n.get("min_native_value", WATER_TEMP_MIN_K))
        self.wt_max = float(wt_n.get("max_native_value", WATER_TEMP_MAX_K))

        # Time & global observation indices (exact simulator field names: hod_sin_000, num_occupants, etc.)
        self.hod_sin_idx = self.name_to_idx.get("hod_sin_000", self.name_to_idx.get("hod_sin"))
        self.hod_cos_idx = self.name_to_idx.get("hod_cos_000", self.name_to_idx.get("hod_cos"))
        self.dow_sin_idx = self.name_to_idx.get("dow_sin_000", self.name_to_idx.get("dow_sin"))
        self.dow_cos_idx = self.name_to_idx.get("dow_cos_000", self.name_to_idx.get("dow_cos"))
        self.comfort_now_idx = self.name_to_idx.get("comfort_mode_now")
        self.comfort_soon_idx = self.name_to_idx.get("comfort_mode_soon")

        self.occ_idx = self.name_to_idx.get("num_occupants")
        if self.occ_idx is None:
            for n, i in self.name_to_idx.items():
                if "occupan" in n:
                    self.occ_idx = i
                    break

        self.hws_temp_sensor_idx = None
        self.hws_run_status_idx = None
        for n, i in self.name_to_idx.items():
            if "supply_water_temperature_sensor" in n:
                self.hws_temp_sensor_idx = i
            elif n.startswith("hws_") and "run_status" in n:
                self.hws_run_status_idx = i

        # Water action indices
        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_dp_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.num_ahus else None
        self.water_discrete_idx = self.num_ahus if self.n_discrete > self.num_ahus else -1

        # Spatial geometry features per zone (area & exterior perimeter exposure)
        self.zone_geo: dict[int, tuple[float, float]] = self._extract_zone_geometry(
            metadata.get("floor_plan"), metadata.get("zone_map")
        )

        # Build AHU -> zones topology (numeric sort matching pid.py so ahu_10 > ahu_9)
        import re
        ahu_map = metadata.get("ahu_zone_assignments", {})
        ahu_ids = sorted(
            ahu_map.keys(),
            key=lambda s: int(m.group(1)) if (m := re.search(r"(\d+)", s)) else 0,
        )
        self.ahus: list[dict[str, Any]] = []
        self.all_zones: list[dict[str, Any]] = []

        for ahu_pos, ahu_id in enumerate(ahu_ids):
            rooms = ahu_map[ahu_id]
            zones_for_ahu = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                obs_t_idx = self.name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if obs_t_idx is None:
                    continue
                room_num = int(room.split("_")[-1]) if room.split("_")[-1].isdigit() else -1
                area_m2, perim_frac = self.zone_geo.get(room_num, (60.0, 0.5))
                act_map = self.zone_action_indices.get(vav_id, {})

                z_rec = {
                    "global_z_idx": len(self.all_zones),
                    "ahu_pos": ahu_pos,
                    "ahu_id": ahu_id,
                    "room_id": room,
                    "vav_id": vav_id,
                    "temp_obs_idx": obs_t_idx,
                    "heat_sp_obs_idx": self.name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"),
                    "cool_sp_obs_idx": self.name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"),
                    "damper_obs_idx": self.name_to_idx.get(f"{vav_id}_supply_air_damper_percentage_command"),
                    "reheat_obs_idx": self.name_to_idx.get(f"{vav_id}_reheat_valve_percentage_command"),
                    "flow_sp_obs_idx": self.name_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint"),
                    "damper_act_idx": act_map.get("supply_air_damper_percentage_command"),
                    "reheat_act_idx": act_map.get("reheat_valve_percentage_command"),
                    "area_m2": area_m2,
                    "perim_frac": perim_frac,
                }
                zones_for_ahu.append(z_rec)
                self.all_zones.append(z_rec)

            ahu_rec = {
                "ahu_pos": ahu_pos,
                "ahu_id": ahu_id,
                "discrete_idx": ahu_pos,
                "temp_act_idx": self.temp_indices[ahu_pos],
                "pressure_act_idx": self.pressure_indices[ahu_pos] if ahu_pos < len(self.pressure_indices) else None,
                "recirc_act_idx": self.recirculation_indices[ahu_pos] if ahu_pos < len(self.recirculation_indices) else None,
                "oat_obs_idx": self.name_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor"),
                "sat_obs_idx": self.name_to_idx.get(f"ahs_{ahu_id}_supply_air_temperature_sensor"),
                "flow_obs_idx": self.name_to_idx.get(f"ahs_{ahu_id}_supply_air_flowrate_sensor"),
                "sp_obs_idx": self.name_to_idx.get(f"ahs_{ahu_id}_supply_air_static_pressure_sensor"),
                "zones": zones_for_ahu,
                "zone_indices": [z["global_z_idx"] for z in zones_for_ahu],
            }
            self.ahus.append(ahu_rec)

        self.num_zones = len(self.all_zones)
        # Fast vectorized index arrays for zone readings
        self._z_temp_idx = np.array([z["temp_obs_idx"] for z in self.all_zones], dtype=np.int64)
        self._z_heat_sp_idx = np.array(
            [z["heat_sp_obs_idx"] if z["heat_sp_obs_idx"] is not None else -1 for z in self.all_zones],
            dtype=np.int64,
        )
        self._z_cool_sp_idx = np.array(
            [z["cool_sp_obs_idx"] if z["cool_sp_obs_idx"] is not None else -1 for z in self.all_zones],
            dtype=np.int64,
        )
        self._z_damper_obs_idx = np.array(
            [z["damper_obs_idx"] if z["damper_obs_idx"] is not None else -1 for z in self.all_zones],
            dtype=np.int64,
        )
        self._z_reheat_obs_idx = np.array(
            [z["reheat_obs_idx"] if z["reheat_obs_idx"] is not None else -1 for z in self.all_zones],
            dtype=np.int64,
        )
        self.z_perim_frac = np.array([z["perim_frac"] for z in self.all_zones], dtype=np.float64)
        self.z_area_m2 = np.array([z["area_m2"] for z in self.all_zones], dtype=np.float64)

        # Fallback OAT index
        self.any_oat_idx = None
        for a in self.ahus:
            if a["oat_obs_idx"] is not None:
                self.any_oat_idx = a["oat_obs_idx"]
                break

    @staticmethod
    def _extract_zone_geometry(floor_plan: np.ndarray | None, zone_map: np.ndarray | None) -> dict[int, tuple[float, float]]:
        """Extract (area_m2, perimeter_exposure_ratio) per 1-based room ID.

        In FileInputFloorPlan/zone_map: 2=exterior space, 1=wall, 0=inside space.
        Connected components of (zone_map == 0) correspond to room_1..room_V.
        """
        geo: dict[int, tuple[float, float]] = {}
        if floor_plan is None or zone_map is None:
            return geo
        try:
            from scipy.ndimage import label as cc_label

            # Exterior space is value 2; dilate by 3 cells (crosses 1-2 cell exterior wall)
            ext_mask = floor_plan == 2
            near_ext = binary_dilation(ext_mask, iterations=3)
            labeled, num_rooms = cc_label(zone_map == 0)
            for rid in range(1, num_rooms + 1):
                zmask = labeled == rid
                cells = int(zmask.sum())
                if cells < 4:
                    continue
                area_m2 = cells * 0.04  # 20cm x 20cm per CV
                perim_cells = int((zmask & near_ext).sum())
                # Exposure ratio: fraction of room's boundary cells touching exterior wall
                perim_ratio = min(1.0, perim_cells / max(4.0 * np.sqrt(cells), 1.0))
                geo[rid] = (float(area_m2), float(perim_ratio))
        except Exception:
            pass
        return geo

    def get_hour_and_day(self, obs: np.ndarray) -> tuple[float, int]:
        """Decode continuous local hour [0, 24) and day-of-week [0..6, 0=Mon]."""
        hour = 12.0
        if self.hod_sin_idx is not None and self.hod_cos_idx is not None:
            angle = float(np.arctan2(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx])))
            if angle < 0.0:
                angle += 2.0 * np.pi
            hour = float(24.0 * angle / (2.0 * np.pi)) % 24.0
        day = 0
        if self.dow_sin_idx is not None and self.dow_cos_idx is not None:
            angle = float(np.arctan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx])))
            if angle < 0.0:
                angle += 2.0 * np.pi
            # Small epsilon guards against float32 landing at 5.9999999 instead of 6.0
            day = int(np.floor(7.0 * angle / (2.0 * np.pi) + 1e-4)) % 7
        return hour, day

    def get_comfort_flags(self, obs: np.ndarray) -> tuple[bool, bool]:
        """Return (comfort_mode_now, comfort_mode_soon) directly from simulator obs."""
        now_f = bool(float(obs[self.comfort_now_idx]) > 0.5) if self.comfort_now_idx is not None else False
        soon_f = bool(float(obs[self.comfort_soon_idx]) > 0.5) if self.comfort_soon_idx is not None else False
        return now_f, soon_f

    def get_occupancy(self, obs: np.ndarray) -> float:
        """Return normalized occupant count (>0 means at least 1 occupant inside)."""
        if self.occ_idx is None:
            return 1.0
        return float(obs[self.occ_idx])

    def get_oat_k(self, obs: np.ndarray) -> float:
        if self.any_oat_idx is not None:
            val = float(obs[self.any_oat_idx])
            if np.isfinite(val):
                return val
        return 293.15

    def get_hws_temp_k(self, obs: np.ndarray) -> float:
        if self.hws_temp_sensor_idx is not None:
            val = float(obs[self.hws_temp_sensor_idx])
            if np.isfinite(val) and val > 250.0:
                return val
        return 320.0

    def get_zone_temps_k(self, obs: np.ndarray) -> np.ndarray:
        return obs[self._z_temp_idx].astype(np.float64) * self.zt_std + self.zt_mean

    def get_zone_bands_k(self, obs: np.ndarray, fallback_lo: float, fallback_hi: float) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self.num_zones, fallback_lo, dtype=np.float64)
        hi = np.full(self.num_zones, fallback_hi, dtype=np.float64)
        valid_lo = self._z_heat_sp_idx >= 0
        valid_hi = self._z_cool_sp_idx >= 0
        if valid_lo.any():
            raw_lo = obs[self._z_heat_sp_idx[valid_lo]].astype(np.float64)
            ok = np.isfinite(raw_lo) & (raw_lo > 250.0) & (raw_lo < 330.0)
            lo_subset = lo[valid_lo]
            lo_subset[ok] = raw_lo[ok]
            lo[valid_lo] = lo_subset
        if valid_hi.any():
            raw_hi = obs[self._z_cool_sp_idx[valid_hi]].astype(np.float64)
            ok = np.isfinite(raw_hi) & (raw_hi > 250.0) & (raw_hi < 330.0)
            hi_subset = hi[valid_hi]
            hi_subset[ok] = raw_hi[ok]
            hi[valid_hi] = hi_subset
        bad = hi <= lo
        if bad.any():
            lo[bad] = fallback_lo
            hi[bad] = fallback_hi
        return lo, hi

    def get_zone_dampers_reheats(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dampers = np.zeros(self.num_zones, dtype=np.float64)
        reheats = np.zeros(self.num_zones, dtype=np.float64)
        vd = self._z_damper_obs_idx >= 0
        vr = self._z_reheat_obs_idx >= 0
        if vd.any():
            dampers[vd] = np.clip(obs[self._z_damper_obs_idx[vd]].astype(np.float64), 0.0, 1.0)
        if vr.any():
            reheats[vr] = np.clip(obs[self._z_reheat_obs_idx[vr]].astype(np.float64), 0.0, 1.0)
        return dampers, reheats

    def time_until_next_work_start_hours(self, hour: float, day: int) -> float:
        """Hours until the next weekday morning_start_hour (0 if currently in work hours)."""
        is_weekday = day < 5
        if is_weekday and self.morning_start_hour <= hour < self.evening_start_hour:
            return 0.0
        if is_weekday and hour < self.morning_start_hour:
            return self.morning_start_hour - hour
        # After evening_start_hour or weekend -> calculate hours until next weekday morning
        days_ahead = 1
        next_day = (day + 1) % 7
        while next_day >= 5:
            days_ahead += 1
            next_day = (next_day + 1) % 7
        return (24.0 - hour) + (days_ahead - 1) * 24.0 + self.morning_start_hour

    def get_tou_price_and_carbon(self, hour: float, day: int) -> tuple[float, float]:
        """Return (elec_price_cents_per_kwh, carbon_kg_per_mwh) at current time."""
        h = int(hour) % 24
        price = float(WEEKDAY_ELEC_PRICE_CENTS[h]) if day < 5 else 16.0
        carbon = float(CARBON_KG_PER_MWH[h])
        return price, carbon

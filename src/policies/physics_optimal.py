"""Unified Physics-Optimal HVAC Controller (`physics_optimal`).

Synthesizes the strongest verified physical, thermodynamic, hydraulic, and
online-identification mechanisms from `template/v1..v4` and `src/policies/v2..v7`:
1. `zone_map` Geometry Extraction (`area` + exterior `ua`) + `size_scale` margin/lead.
2. One-Step Sensor Delay Compensation (`history[-2]` update, `history[-1]` replay).
3. Bounded RLS Reference Observer + Gated Storage ARX Observer (`prev_delta`, `prev_power`).
4. Closed-Form Fine SAT (0.5 K) x Recirculation Grid Search vs OFF (fuel-weighted cost).
5. Near-Minimum Pump Pressure (`dp = max(need)^2 * 1.001`) + Upward Float32 Rounding
   (`np.nextafter`) + Safe Standby Pump Auto-Off (`not mode and not soon and reheat < 1W`).
6. Smoothstep Pre-Warmup (`3p^2 - 2p^3`) + Cold-Group Early Recovery (`> 6 K`, weekday)
   + Comfort Deadband Invariant + Holiday/Empty-Day Setback.
7. Thermal Occupancy Sensing (`70 W/person` departure attribution with `sense_dead` guard).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np


def _natural_key(text: Any) -> tuple[Any, ...]:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text)))


def _connected_room_stats(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(pixel_counts, exterior_edges)` for 1-indexed interior rooms in row-major order."""
    if grid.ndim != 2 or grid.size == 0 or grid.size > 6_000_000:
        return None
    interior = grid == 0
    rows, cols = grid.shape
    try:
        from scipy.ndimage import label as nd_label
        labels, n_comp = nd_label(interior)
    except Exception:
        labels = np.zeros(grid.shape, dtype=np.int32)
        n_comp = 0
        for start in np.flatnonzero(interior.ravel()):
            r0, c0 = divmod(int(start), cols)
            if labels[r0, c0] != 0:
                continue
            n_comp += 1
            labels[r0, c0] = n_comp
            stack = [(r0, c0)]
            while stack:
                rr, cc = stack.pop()
                for nr, nc in ((rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and interior[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = n_comp
                        stack.append((nr, nc))
    if n_comp <= 0:
        return None
    counts = np.bincount(labels.ravel(), minlength=n_comp + 1)[1:]
    edges = np.zeros(n_comp + 1, dtype=np.float64)
    for axis in (0, 1):
        for shift in (-1, 1):
            adj = np.roll(grid, shift, axis=axis)
            beyond = np.roll(grid, shift * 2, axis=axis)
            exposed = ((adj == 2) | ((adj == 1) & (beyond == 2))) & (labels > 0)
            edges += np.bincount(labels[exposed], minlength=n_comp + 1)
    return counts.astype(np.float64), edges[1:]


class PhysicsOptimalPolicy:
    """Standalone unified physical + online-adaptive HVAC controller."""

    name: str = "physics_optimal"

    # Physical constants matching simulator
    AIR_WK: float = 1207.2                # 1.2 * 1006.0 W/K per m^3/s
    WATER_WK: float = 4180.0 * 1000.0 * 0.108 / 3600.0  # 125.4 W/K per unit valve at 1 bar
    DISCHARGE_LIMIT: float = 308.15       # K
    DESIGN_PRESSURE: float = 2000.0       # Pa
    MIN_PRESSURE: float = 200.0           # Pa
    MIN_DAMPER: float = 0.10
    MAX_RECIRC: float = 0.70
    COOLING_COP: float = 3.5
    FAN_EFF: float = 0.90
    PERSON_W: float = 70.0

    # Control & tuning parameters
    BASE_MARGIN: float = 0.08
    ERROR_RESERVE: float = 0.50
    RECOVERY_STEPS: float = 1.0
    PRESTART_HOURS: float = 1.0
    ARRIVAL_LEAD_HOURS: float = 0.25
    SIZE_POWER: float = 0.50
    COLD_CLIP_K: float = 8.0
    GAS_WEIGHT: float = 0.30
    COMFORT_WEIGHT: float = 65000.0
    WATER_TARGET_K: float = 345.0
    FORGETTING: float = 0.997
    DISTURBANCE_RATE: float = 0.35
    PRESSURE_SAFETY: float = 1.001

    # Occupancy sensing (v1)
    OCC_ENABLED: bool = True
    OCC_MIN_SAMPLES: int = 8
    OCC_RELEASE_COLD: float = 3.0
    OCC_RELEASE_WARM: float = 10.0

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.nc = int(building_meta_data["n_continuous_action"])
        self.nd = int(building_meta_data["n_discrete_action"])

        names = [str(n) for n in building_meta_data["observation_field_names"]]
        self.idx = {n: i for i, n in enumerate(names)}
        self.norm = building_meta_data.get("observation_normalization_metadata", {}) or {}
        self.anorm = building_meta_data.get("action_normalization_metadata", {}) or {}

        self.sat_slots = list(building_meta_data["temp_indices"])
        self.pressure_slots = list(building_meta_data["pressure_indices"])
        self.recirc_slots = list(building_meta_data["recirculation_indices"])
        self.water_slots = list(building_meta_data["water_indices"])

        acts = building_meta_data["zone_action_indices"]
        self.zones = sorted(acts, key=_natural_key)
        self.nz = len(self.zones)
        zi = {z: i for i, z in enumerate(self.zones)}
        self.temp_obs = np.array([self.idx[f"{z}_zone_air_temperature_sensor"] for z in self.zones], dtype=np.intp)
        self.flow_obs = np.array([self.idx.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones], dtype=np.intp)
        self.damp_slots = np.array([acts[z]["supply_air_damper_percentage_command"] for z in self.zones], dtype=np.intp)
        self.valve_slots = np.array([acts[z]["reheat_valve_percentage_command"] for z in self.zones], dtype=np.intp)

        assignments = building_meta_data.get("ahu_zone_assignments") or building_meta_data.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural_key)
        self.na = len(self.ahus)
        self.groups: list[np.ndarray] = []
        self.za = np.zeros(self.nz, dtype=np.intp)
        self.out_obs: list[int | None] = []
        for a, ahu in enumerate(self.ahus):
            grp = np.array(
                [zi[str(r).replace("room_", "VAV_")] for r in assignments[ahu] if str(r).replace("room_", "VAV_") in zi],
                dtype=np.intp,
            )
            self.groups.append(grp)
            self.za[grp] = a
            self.out_obs.append(self._find_obs(f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor"))

        self.w_obs = self._find_obs("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_idx = self.idx.get("comfort_mode_now")
        self.soon_idx = self.idx.get("comfort_mode_soon")
        self.occ_idx = self.idx.get("num_occupants")
        self.hod_sin = self.idx.get("hod_sin_000")
        self.hod_cos = self.idx.get("hod_cos_000")
        self.dow_sin = self.idx.get("dow_sin_000")
        self.dow_cos = self.idx.get("dow_cos_000")

        self.start_hour = float(building_meta_data.get("morning_start_hour", 6))
        self.end_hour = float(building_meta_data.get("evening_start_hour", 19))
        self.comfort = np.array(building_meta_data["comfort_temp_window"], dtype=np.float64)
        self.eco = np.array(building_meta_data["eco_temp_window"], dtype=np.float64)

        self.area, self.ua = self._extract_geometry(building_meta_data.get("zone_map"))
        self.prior_gain = 0.75 * np.clip(
            300000.0 / (3800.0 * self.area + 21000.0 * np.sqrt(self.area)), 0.08, 2.5
        )
        self.size_scale = np.clip((float(np.median(self.area)) / self.area) ** self.SIZE_POWER, 0.5, 2.0)

        self.sat_grid = np.concatenate((np.arange(285.0, 305.01, 0.5), [0.0]))
        self.reset()

    def _find_obs(self, exact: str, suffix: str) -> int | None:
        if exact in self.idx:
            return self.idx[exact]
        for k, v in self.idx.items():
            if k.endswith(suffix):
                return v
        return None

    def _extract_geometry(self, zone_map: Any) -> tuple[np.ndarray, np.ndarray]:
        area = np.full(self.nz, 55.0, dtype=np.float64)
        ua = np.full(self.nz, 18.0, dtype=np.float64)
        if zone_map is None:
            return area, ua
        try:
            stats = _connected_room_stats(np.asarray(zone_map))
            if stats is None:
                return area, ua
            counts, edges = stats
            if counts.size != self.nz:
                return area, ua
            for j, z in enumerate(self.zones):
                m = re.search(r"(\d+)$", z)
                num = int(m.group(1)) if m else (j + 1)
                if 1 <= num <= counts.size:
                    area[j] = max(4.0, 0.04 * float(counts[num - 1]))
                    ua[j] = max(0.5, float(edges[num - 1]) * 0.6 * 1.3)
        except Exception:
            pass
        return area, ua

    def reset(self) -> None:
        # Reference Bounded RLS (6 params)
        self.theta = np.zeros((self.nz, 6), dtype=np.float64)
        self.theta[:, 0] = self.prior_gain * self.area * 0.002
        self.theta[:, 1] = self.prior_gain * self.ua * 0.020
        self.theta[:, 2] = 0.18
        self.theta[:, 3] = 0.08
        self.theta[:, 4] = self.prior_gain * self.area * 0.008
        self.theta[:, 5] = self.prior_gain
        self.P = np.broadcast_to(np.diag([0.12, 0.20, 0.15, 0.15, 0.16, 0.8]), (self.nz, 6, 6)).copy()
        self.bias = np.zeros(self.nz, dtype=np.float64)
        self.error = np.full(self.nz, 0.08, dtype=np.float64)

        # Gated Storage ARX (6 params)
        arx_g = self.prior_gain * 1.1
        self.arx_theta = np.column_stack((
            self.theta[:, 0], self.theta[:, 1],
            np.full(self.nz, 0.7), -0.7 * arx_g,
            self.theta[:, 4], arx_g,
        ))
        self.arx_prior = arx_g.copy()
        self.arx_P = np.broadcast_to(np.diag([0.12, 0.20, 0.15, 0.30, 0.16, 0.8]), (self.nz, 6, 6)).copy()
        self.arx_bias = np.zeros(self.nz, dtype=np.float64)
        self.arx_error = np.full(self.nz, 0.08, dtype=np.float64)
        self.arx_gate = np.zeros(self.nz, dtype=bool)
        self.prev_delta = np.zeros(self.nz, dtype=np.float64)

        self.history: list[dict[str, Any]] = []
        self.last_obs: np.ndarray | None = None
        self.slow: np.ndarray | None = None
        self.step = 0
        self.last_heat = -10000
        self.early_mask: np.ndarray | None = None
        self.last_action: dict[str, np.ndarray] | None = None

        # Occupancy sensing state
        self.occ_c1: float | None = None
        self.occ_c2: float | None = None
        self.occ_peak: float = 0.0
        self.occ_leaving: bool = False
        self.occ_day_off: bool = False
        self.occ_dead: bool = False
        self.occ_departures = np.zeros(self.nz, dtype=np.int32)
        self.occ_released = np.zeros(self.nz, dtype=bool)
        self.occ_samples: list[float] = []
        self.last_innovation: np.ndarray | None = None
        self.last_sensitivity: np.ndarray | None = None

    # ------------------------------------------------------------------ decoding / encoding
    def _read_kelvin(self, obs: np.ndarray, idx: int | None, key: str, fallback: float) -> float:
        if idx is None:
            return fallback
        v = float(obs[idx])
        if 150.0 < v < 450.0:
            return v
        n = self.norm.get(key, {})
        std = float(n.get("sample_std", np.sqrt(float(n.get("sample_variance", 1.0)))))
        v = v * std + float(n.get("sample_mean", fallback))
        return v if np.isfinite(v) and 150.0 < v < 450.0 else fallback

    def _zone_temps(self, obs: np.ndarray) -> np.ndarray:
        n = self.norm.get("zone_air_temperature_sensor", {})
        mean = float(n.get("sample_mean", 295.0))
        std = float(n.get("sample_std", np.sqrt(float(n.get("sample_variance", 25.0)))))
        raw = obs[self.temp_obs]
        vals = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.last_obs if self.last_obs is not None else np.full(self.nz, 294.0)
        return np.where(np.isfinite(vals) & (vals > 150.0) & (vals < 450.0), vals, backup)

    def _clock(self, obs: np.ndarray) -> tuple[float, int | None]:
        hour = (self.start_hour + self.step / 12.0) % 24.0
        if self.hod_sin is not None and self.hod_cos is not None:
            hour = float(np.arctan2(obs[self.hod_sin], obs[self.hod_cos]) % (2.0 * np.pi)) * 12.0 / np.pi
        day = None
        if self.dow_sin is not None and self.dow_cos is not None:
            day = int(round((float(np.arctan2(obs[self.dow_sin], obs[self.dow_cos])) % (2.0 * np.pi)) * 7.0 / (2.0 * np.pi))) % 7
        return hour, day

    def _norm_limits(self, kind: str, lo: float, hi: float) -> tuple[float, float, float, float]:
        spec = self.anorm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.anorm.items() if str(k).endswith(kind)), None)
        if spec:
            return (
                float(spec.get("min_native_value", lo)),
                float(spec.get("max_native_value", hi)),
                float(spec.get("min_normalized_value", -1.0)),
                float(spec.get("max_normalized_value", 1.0)),
            )
        return float(lo), float(hi), -1.0, 1.0

    def _encode(self, kind: str, value: Any, lo: float, hi: float) -> Any:
        nlo, nhi, olo, ohi = self._norm_limits(kind, lo, hi)
        arr = np.clip(np.asarray(value, dtype=np.float64), nlo, nhi)
        if nhi <= nlo:
            return np.full_like(arr, olo)
        return np.clip(olo + (arr - nlo) * (ohi - olo) / (nhi - nlo), olo, ohi)

    @staticmethod
    def _decode(value: Any, limits: tuple[float, float, float, float]) -> Any:
        nlo, nhi, olo, ohi = limits
        return nlo + (np.asarray(value, dtype=np.float64) - olo) * (nhi - nlo) / max(ohi - olo, 1e-12)

    def _encode_upward(self, kind: str, desired: Any, limits: tuple[float, float, float, float], lo: float, hi: float) -> np.ndarray:
        enc = np.asarray(self._encode(kind, desired, lo, hi), dtype=np.float32)
        dec = self._decode(enc, limits)
        enc = np.where(dec < desired, np.nextafter(enc, np.float32(np.inf)), enc).astype(np.float32)
        return np.clip(enc, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ observers
    def _ref_features(self, t: np.ndarray, outside: np.ndarray, mode: bool, slow: np.ndarray) -> np.ndarray:
        neighbor = np.zeros(self.nz, dtype=np.float64)
        for g in self.groups:
            if g.size:
                neighbor[g] = float(np.average(t[g], weights=self.area[g]))
        return np.column_stack((
            np.ones(self.nz),
            np.clip((outside - t) / 20.0, -5.0, 5.0),
            np.clip((slow - t) / 5.0, -5.0, 5.0),
            np.clip((neighbor - t) / 5.0, -5.0, 5.0),
            np.full(self.nz, float(mode)),
        ))

    def _arx_features(self, t: np.ndarray, outside: np.ndarray, mode: bool, delta: np.ndarray, power: np.ndarray) -> np.ndarray:
        return np.column_stack((
            np.ones(self.nz),
            np.clip((outside - t) / 20.0, -5.0, 5.0),
            np.clip(delta, -8.0, 8.0),
            np.clip(power / 1000.0, -100.0, 100.0),
            np.full(self.nz, float(mode)),
        ))

    def _update_observers(self, t: np.ndarray) -> None:
        self.last_innovation = None
        self.last_sensitivity = None
        if self.last_obs is None or len(self.history) < 2:
            return
        h = self.history[-2]  # action that produced `last_obs -> t`
        dy = t - self.last_obs

        # 1. Reference Bounded RLS update
        f = self._ref_features(self.last_obs, h["oat"], h["mode"], h["slow"])
        g_ref = self.theta[:, 5] / 1000.0
        pred_ref = (self.last_obs + np.sum(self.theta[:, :5] * f, axis=1) + self.bias + g_ref * (h["G"] * h["sa"] + h["Q"])) / (1.0 + g_ref * h["G"])
        err_ref = np.where(np.isfinite(t - pred_ref), np.minimum(np.abs(t - pred_ref), 2.0), 2.0)
        self.error = 0.94 * self.error + 0.06 * err_ref

        self.last_innovation = np.clip(t - pred_ref, -3.0, 3.0)
        self.last_sensitivity = g_ref / (1.0 + g_ref * h["G"])

        power = (h["G"] * (h["sa"] - t) + h["Q"]) / 1000.0
        x = np.column_stack((f, power))
        good = np.isfinite(x).all(axis=1) & np.isfinite(dy) & (np.abs(dy) <= 3.0)
        if good.any():
            p = self.P[good]
            norm = np.max(np.sum(np.abs(p), axis=2), axis=1)
            p *= np.minimum(1.0, 20.0 / np.maximum(norm, 1e-9))[:, None, None]
            px = np.einsum("nij,nj->ni", p, x[good])
            k = px / np.maximum(self.FORGETTING + np.sum(x[good] * px, axis=1), 1e-9)[:, None]
            innov = np.clip(dy[good] - self.bias[good] - np.sum(x[good] * self.theta[good], axis=1), -2.0, 2.0)
            prop = self.theta[good] + k * innov[:, None]
            lo_b = np.zeros_like(prop)
            hi_b = np.broadcast_to([2.0, 5.0, 2.0, 2.0, 2.0, 1.0], prop.shape).copy()
            lo_b[:, 0] = -2.0
            lo_b[:, 5] = 0.5 * self.prior_gain[good]
            hi_b[:, 5] = 1.5 * self.prior_gain[good]
            self.theta[good] = np.clip(prop, lo_b, hi_b)
            p = (p - np.einsum("ni,nj->nij", k, px)) / self.FORGETTING
            self.P[good] = 0.5 * (p + np.swapaxes(p, 1, 2))
        res_ref = np.clip(dy - np.sum(self.theta * x, axis=1), -5.0, 5.0)
        res_ref = np.where(np.isfinite(res_ref), res_ref, self.bias)
        self.bias = np.clip((1.0 - self.DISTURBANCE_RATE) * self.bias + self.DISTURBANCE_RATE * res_ref, -5.0, 5.0)

        # 2. Gated Storage ARX update
        prev = self.history[-3] if len(self.history) > 2 else None
        prev_pow = (prev["G"] * (prev["sa"] - self.last_obs) + prev["Q"]) if prev is not None else np.zeros(self.nz)
        f_arx = self._arx_features(self.last_obs, h["oat"], h["mode"], self.prev_delta, prev_pow)
        mult = 1.0 + self.arx_theta[:, 1] / 20.0
        g_arx = self.arx_theta[:, 5] / 1000.0
        pred_arx = (mult * self.last_obs + np.sum(self.arx_theta[:, :5] * f_arx, axis=1) + self.arx_bias + g_arx * (h["G"] * h["sa"] + h["Q"])) / (mult + g_arx * h["G"])
        err_arx = np.where(np.isfinite(t - pred_arx), np.minimum(np.abs(t - pred_arx), 2.0), 2.0)
        self.arx_error = 0.94 * self.arx_error + 0.06 * err_arx

        f_end = self._arx_features(t, h["oat"], h["mode"], self.prev_delta, prev_pow)
        x_a = np.column_stack((f_end, power))
        good_a = np.isfinite(x_a).all(axis=1) & np.isfinite(dy) & (np.abs(dy) <= 8.0)
        if good_a.any():
            pa = self.arx_P[good_a]
            norm_a = np.max(np.sum(np.abs(pa), axis=2), axis=1)
            pa *= np.minimum(1.0, 10.0 / np.maximum(norm_a, 1e-12))[:, None, None]
            pxa = np.einsum("nij,nj->ni", pa, x_a[good_a])
            ka = pxa / np.maximum(self.FORGETTING + np.sum(x_a[good_a] * pxa, axis=1), 1e-9)[:, None]
            innova = np.clip(dy[good_a] - self.arx_bias[good_a] - np.sum(x_a[good_a] * self.arx_theta[good_a], axis=1), -2.0, 2.0)
            propa = self.arx_theta[good_a] + ka * innova[:, None]
            lo_a = np.zeros_like(propa)
            hi_a = np.broadcast_to([2.0, 10.0, 0.99, 0.0, 2.0, 1.0], propa.shape).copy()
            lo_a[:, 0] = -2.0
            lo_a[:, 3] = -4.0
            lo_a[:, 5] = 0.25 * self.arx_prior[good_a]
            hi_a[:, 5] = 4.0 * self.arx_prior[good_a]
            propa = np.clip(propa, lo_a, hi_a)
            propa[:, 3] = np.maximum(propa[:, 3], -0.99 * propa[:, 5])
            self.arx_theta[good_a] = propa
            pa = (pa - np.einsum("ni,nj->nij", ka, pxa)) / self.FORGETTING
            self.arx_P[good_a] = 0.5 * (pa + np.swapaxes(pa, 1, 2))
        res_a = np.clip(dy - np.sum(self.arx_theta * x_a, axis=1), -5.0, 5.0)
        res_a = np.where(np.isfinite(res_a), res_a, self.arx_bias)
        self.arx_bias = np.clip((1.0 - self.DISTURBANCE_RATE) * self.arx_bias + self.DISTURBANCE_RATE * res_a, -5.0, 5.0)
        self.prev_delta = dy.copy()

        # Gate ARX strictly when it beats reference and has physical gain
        arx_resp = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
        ratio = arx_resp / np.maximum(self.theta[:, 5], 0.01)
        self.arx_gate = (
            (self.step >= 24)
            & np.isfinite(arx_resp) & (arx_resp > 0.01)
            & (self.arx_error < 0.9 * self.error)
            & (self.error > 0.002)
            & (ratio >= 0.35) & (ratio <= 2.5)
        )

    def _free_drift(self, t: np.ndarray, outside: np.ndarray, mode: bool, slow: np.ndarray, use_arx: bool = False) -> np.ndarray:
        f = self._ref_features(t, outside, mode, slow)
        raw_ref = np.sum(self.theta[:, :5] * f, axis=1) + self.bias
        ref_drift = np.clip(raw_ref, -self.COLD_CLIP_K, 5.0)
        if not use_arx or not np.any(self.arx_gate):
            return ref_drift
        h = self.history[-2] if (self.history and len(self.history) > 1) else (self.history[-1] if self.history else None)
        p_pow = np.zeros(self.nz) if h is None else (h["G"] * (h["sa"] - t) + h["Q"])
        delta = self.prev_delta if self.history else np.zeros(self.nz)
        fa = self._arx_features(t, outside, mode, delta, p_pow)
        mult = 1.0 + self.arx_theta[:, 1] / 20.0
        arx_drift = np.clip((np.sum(self.arx_theta[:, :5] * fa, axis=1) + self.arx_bias) / mult, -self.COLD_CLIP_K, 5.0)
        return np.where(self.arx_gate, arx_drift, ref_drift)

    # ------------------------------------------------------------------ occupancy sensing (v1)
    def _sense_occupancy(self, obs: np.ndarray) -> None:
        if not self.OCC_ENABLED or self.occ_dead or self.occ_idx is None:
            return
        count = float(obs[self.occ_idx])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.occ_dead = True
            self.occ_released[:] = False
            return
        count = float(round(count))
        prev, older = self.occ_c1, self.occ_c2
        self.occ_c2, self.occ_c1 = prev, count
        if prev is None:
            return
        if count == 0.0 and prev == 0.0:
            self.occ_departures[:] = 0
            self.occ_released[:] = False
            self.occ_leaving = False
            self.occ_day_off = False
            return
        self.occ_peak = max(self.occ_peak, count)
        if older is None or prev == older:
            return
        change = prev - older
        if change > 0.0 and self.occ_leaving:
            self.occ_day_off = True
            self.occ_released[:] = False
        if change < 0.0:
            self.occ_leaving = True
        if self.last_innovation is None or self.last_sensitivity is None:
            return
        moved = int(round(abs(change)))
        sign = 1.0 if change >= 0.0 else -1.0
        raw = sign * self.last_innovation / (self.PERSON_W * np.maximum(self.last_sensitivity, 1e-6))
        surprise = raw - float(np.median(raw))
        for g in self.groups:
            if g.size >= 4:
                surprise[g] = raw[g] - float(np.median(raw[g]))
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            if 0.3 < best < 3.0 and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.occ_samples.append(best)
                if len(self.occ_samples) > 400:
                    del self.occ_samples[0]
        if change > 0.0 or self.occ_day_off or len(self.occ_samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.occ_samples))
        if 1.4826 * float(np.median(np.abs(people))) > 0.30:
            return
        credit = np.zeros(self.nz, dtype=np.int32)
        for z in range(self.nz):
            val = float(people[z])
            if val >= 0.62:
                if val <= 1.50:
                    credit[z] = 1
                elif abs(val - round(val)) <= 0.42:
                    credit[z] = int(round(val))
                else:
                    return
            elif val > 0.45:
                return
        cap = max(1, int(np.ceil(self.occ_peak / max(1, self.nz) - 1e-9)))
        if int(credit.sum()) != moved or np.any(self.occ_departures + credit > cap):
            return
        self.occ_departures += credit
        self.occ_released |= self.occ_departures >= cap

    # ------------------------------------------------------------------ targets
    def _targets(self, obs: np.ndarray, t: np.ndarray, hour: float, day: int | None) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_idx] > 0.5) if self.now_idx is not None else (self.start_hour <= hour < self.end_hour)
        soon = bool(obs[self.soon_idx] > 0.5) if self.soon_idx is not None else now
        occ = float(obs[self.occ_idx]) if self.occ_idx is not None else 1.0
        elapsed = (hour - self.start_hour) % 24.0
        empty_day = now and np.isfinite(occ) and occ == 0.0 and 0.5 - 1e-6 <= elapsed < (self.end_hour - self.start_hour) % 24.0

        eff_err = np.where(self.arx_gate, self.arx_error, self.error)
        if now and not empty_day:
            self.early_mask = None
            pad = self.BASE_MARGIN + np.clip(self.ERROR_RESERVE * (eff_err - 0.08), 0.0, 0.25)
            pad = np.where(eff_err < 0.01, pad - 0.5 * self.BASE_MARGIN, pad)
            pad = pad + self.BASE_MARGIN * (self.size_scale - 1.0)
            lo = self.comfort[0] + pad
            hi = self.comfort[1] - pad
            if self.OCC_ENABLED and not self.occ_dead and not self.occ_day_off and self.occ_leaving and self.occ_released.any():
                lo = np.where(self.occ_released, self.comfort[0] - self.OCC_RELEASE_COLD, lo)
                hi = np.where(self.occ_released, self.comfort[1] + self.OCC_RELEASE_WARM, hi)
        elif soon and not now:
            rem = (self.start_hour - hour) % 24.0
            p = float(np.clip(1.0 - rem / max(self.PRESTART_HOURS, 1e-6), 0.0, 1.0))
            shaped = 3.0 * p * p - 2.0 * p * p * p  # Smoothstep pre-warmup (v2)
            lo = np.full(self.nz, self.eco[0] + shaped * (self.comfort[0] - self.eco[0]) + self.BASE_MARGIN)
            hi = np.full(self.nz, self.eco[1] + shaped * (self.comfort[1] - self.eco[1]) - self.BASE_MARGIN)
            # Size-scaled arrival lead (v4)
            full_lo = self.comfort[0] + self.BASE_MARGIN * self.size_scale
            tgt_lo = np.minimum(full_lo, t + np.maximum(full_lo - t, 0.0) / self.RECOVERY_STEPS)
            lo = np.where(rem <= self.ARRIVAL_LEAD_HOURS * self.size_scale, np.maximum(lo, tgt_lo), lo)
        else:
            lo = np.full(self.nz, 274.0)
            hi = np.full(self.nz, 307.0)
            # Cold-group 2h early recovery on weekdays (v4)
            rem = (self.start_hour - hour) % 24.0
            if not now and rem <= 2.0 and (day is None or day < 5):
                if self.early_mask is None:
                    self.early_mask = np.zeros(self.nz, dtype=bool)
                    for g in self.groups:
                        if g.size:
                            self.early_mask[g] = float(np.mean(self.comfort[0] - t[g])) > 6.0
                if np.any(self.early_mask):
                    p2 = float(np.clip(1.0 - rem / 2.0, 0.0, 1.0))
                    s2 = 3.0 * p2 * p2 - 2.0 * p2 * p2 * p2
                    tgt2 = self.eco[0] + s2 * (self.comfort[0] - self.eco[0]) + self.BASE_MARGIN
                    tgt2 = np.minimum(tgt2, t + np.maximum(tgt2 - t, 0.0) / self.RECOVERY_STEPS)
                    lo = np.where(self.early_mask, np.maximum(lo, tgt2), lo)
            else:
                self.early_mask = None

        lo = np.minimum(lo, t + np.maximum(lo - t, 0.0) / self.RECOVERY_STEPS)
        hi = np.maximum(hi, t - np.maximum(t - hi, 0.0) / self.RECOVERY_STEPS)
        return lo, hi, now, soon

    # ------------------------------------------------------------------ closed-form dispatch
    def _choose_ahu(
        self, group: np.ndarray, t_all: np.ndarray, drift_all: np.ndarray,
        lo_all: np.ndarray, hi_all: np.ndarray, flow_all: np.ndarray,
        outside: float, water: float,
    ) -> dict[str, Any]:
        t = t_all[group]
        d = drift_all[group]
        lo = lo_all[group]
        hi = hi_all[group]
        cap = flow_all[group]
        resp = self.theta[group, 5]

        inside = float(np.average(t, weights=self.area[group]))
        sat_cands = self.sat_grid.copy()
        sat_cands[-1] = float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))
        setpoint = np.repeat(sat_cands, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRC)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((sat_cands - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRC)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]

        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / resp
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / resp
        c_flow = cool_need[None, :] / (self.AIR_WK * np.maximum(hi[None, :] - sa, 0.05))
        h_flow = heat_need[None, :] / (self.AIR_WK * np.maximum(self.DISCHARGE_LIMIT - lo[None, :], 0.5))
        w_cap = self.WATER_WK * np.sqrt(20.0) * np.maximum(water - sa, 0.0)
        h_flow = np.minimum(h_flow, w_cap / (self.AIR_WK * np.maximum(self.DISCHARGE_LIMIT - sa, 0.1)))
        need_flow = np.maximum(c_flow, h_flow)

        frac = np.max(need_flow / cap[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * frac * frac, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        p_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(need_flow / (cap[None, :] * p_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * cap[None, :] * p_ratio[:, None]
        cond = flow * self.AIR_WK

        wanted_reh = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / resp[None, :] + cond * (lo[None, :] - sa), 0.0)
        reh_lim = np.minimum(cond * np.maximum(self.DISCHARGE_LIMIT - sa, 0.0), w_cap)
        reheat = np.minimum(wanted_reh, reh_lim)

        pred = (t[None, :] + d[None, :] + resp[None, :] * (cond * sa + reheat) / 1000.0) / (
            1.0 + resp[None, :] * cond / 1000.0
        )
        viol = np.maximum(lo[None, :] - pred, 0.0) + np.maximum(pred - hi[None, :], 0.0)
        therm_pen = np.sum(viol + 2.0 * viol * viol, axis=1)

        tot_flow = flow.sum(axis=1)
        fan = tot_flow * pressure * (2.0 - recirc) / self.FAN_EFF
        chiller = tot_flow * self.AIR_WK * np.maximum(mixed - supply, 0.0) / self.COOLING_COP
        obj = fan + chiller + self.GAS_WEIGHT * reheat.sum(axis=1) + self.COMFORT_WEIGHT * therm_pen

        off_pred = t + d
        off_viol = np.maximum(lo - off_pred, 0.0) + np.maximum(off_pred - hi, 0.0)
        off_obj = self.COMFORT_WEIGHT * float(np.sum(off_viol + 2.0 * off_viol * off_viol))

        best = int(np.argmin(obj))
        if off_obj <= obj[best]:
            return {
                "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.MAX_RECIRC,
                "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                "supply": np.full(group.size, mixed[best]), "reheat": np.zeros(group.size),
            }
        return {
            "run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
            "recirc": float(recirc[best]), "damper": dampers[best], "conductance": cond[best],
            "supply": np.full(group.size, supply[best]), "reheat": reheat[best],
        }

    # ------------------------------------------------------------------ step
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        flat = np.asarray(obs, dtype=np.float64).reshape(-1)
        reading = self._zone_temps(flat)
        if self.slow is None:
            self.slow = reading.copy()
        self._update_observers(reading)
        try:
            self._sense_occupancy(flat)
        except Exception:
            self.occ_dead = True
            self.occ_released[:] = False

        # One-step sensor delay compensation: replay `history[-1]` onto `reading`
        t_est = reading.copy()
        if self.history:
            h = self.history[-1]
            drift_h = self._free_drift(t_est, h["oat"], h["mode"], self.slow, use_arx=False)
            g = self.theta[:, 5] / 1000.0
            t_est = (t_est + drift_h + g * (h["G"] * h["sa"] + h["Q"])) / (1.0 + g * h["G"])
            t_est = np.clip(t_est, reading - 8.0, reading + 8.0)

        hour, day = self._clock(flat)
        lo, hi, mode, soon = self._targets(flat, t_est, hour, day)
        outside = np.array([self._read_kelvin(flat, idx, "outside_air_temperature_sensor", 290.0) for idx in self.out_obs])
        drift = self._free_drift(t_est, outside[self.za], mode, self.slow, use_arx=False)

        flow = np.full(self.nz, 2.0, dtype=np.float64)
        valid_f = self.flow_obs >= 0
        if np.any(valid_f):
            flow[valid_f] = flat[self.flow_obs[valid_f]]
        flow = np.where(np.isfinite(flow) & (flow > 0.0), np.clip(flow, 0.01, 100.0), 2.0)

        tw = self._read_kelvin(flat, self.w_obs, "supply_water_temperature_sensor", 340.0)
        cont = np.full(self.nc, -1.0, dtype=np.float32)
        disc = np.zeros(self.nd, dtype=np.int32)
        G = np.zeros(self.nz, dtype=np.float64)
        Q = np.zeros(self.nz, dtype=np.float64)
        sa = outside[self.za].copy()

        for a, grp in enumerate(self.groups):
            if not grp.size:
                continue
            choice = self._choose_ahu(grp, t_est, drift, lo, hi, flow, float(outside[a]), tw)
            disc[a] = np.int32(choice["run"])
            ahu_name = self.ahus[a]
            cont[self.sat_slots[a]] = np.float32(self._encode(f"{ahu_name}_supply_air_temperature_setpoint", choice["setpoint"], 285.0, 305.0))
            if self.pressure_slots[a] is not None:
                cont[self.pressure_slots[a]] = np.float32(self._encode(f"{ahu_name}_supply_air_static_pressure_setpoint", choice["pressure"], 0.0, 2000.0))
            if self.recirc_slots[a] is not None:
                cont[self.recirc_slots[a]] = np.float32(self._encode(f"{ahu_name}_recirculation_percentage_command", choice["recirc"], 0.0, 1.0))
            cont[self.damp_slots[grp]] = np.float32(self._encode("supply_air_damper_percentage_command", choice["damper"], 0.0, 1.0))
            G[grp] = choice["conductance"]
            sa[grp] = choice["supply"]
            Q[grp] = choice["reheat"]

        # Near-minimum pump pressure + upward float32 rounding + safe standby pump off
        if np.any(Q > 10.0) or np.any(t_est + drift < lo):
            self.last_heat = self.step
        water_tgt = self.WATER_TARGET_K if (self.step - self.last_heat < 288) else 310.0

        p_lim = self._norm_limits("differential_pressure_setpoint", 0.0, 20.0)
        v_lim = self._norm_limits("reheat_valve_percentage_command", 0.0, 1.0)
        v_cap = min(1.0, v_lim[1])
        needs = Q / (self.WATER_WK * np.maximum(tw - sa, 1.0))
        dp_raw = float(np.clip((float(np.max(needs)) / max(v_cap, 1e-6)) ** 2 * self.PRESSURE_SAFETY, 0.0, min(20.0, p_lim[1])))

        if not mode and not soon and float(np.sum(Q)) < 1.0:
            dp_act = 0.0
            valves_act = np.zeros(self.nz, dtype=np.float64)
            disc[-1] = np.int32(0)
            cont[self.valve_slots] = np.float32(-1.0)
            if len(self.pressure_slots) > self.na:
                cont[self.pressure_slots[-1]] = np.float32(-1.0)
        elif dp_raw > 1e-8:
            enc_dp = self._encode_upward("differential_pressure_setpoint", dp_raw, p_lim, 0.0, 20.0)
            dp_act = float(self._decode(enc_dp, p_lim))
            des_v = needs / max(float(np.sqrt(max(dp_act, 1e-12))), 1e-9)
            enc_v = self._encode_upward("reheat_valve_percentage_command", des_v, v_lim, 0.0, 1.0)
            valves_act = np.clip(self._decode(enc_v, v_lim), 0.0, 1.0)
            disc[-1] = np.int32(1)
            cont[self.valve_slots] = enc_v
            if len(self.pressure_slots) > self.na:
                cont[self.pressure_slots[-1]] = enc_dp
        else:
            dp_act = 0.0
            valves_act = np.zeros(self.nz, dtype=np.float64)
            disc[-1] = np.int32(0)
            cont[self.valve_slots] = np.float32(-1.0)
            if len(self.pressure_slots) > self.na:
                cont[self.pressure_slots[-1]] = np.float32(-1.0)

        if self.water_slots:
            cont[self.water_slots[0]] = np.float32(self._encode("supply_water_temperature_setpoint", water_tgt, 310.0, 350.0))

        Q_delivered = np.minimum(
            self.WATER_WK * float(np.sqrt(max(dp_act, 0.0))) * valves_act * np.maximum(tw - sa, 0.0),
            G * np.maximum(self.DISCHARGE_LIMIT - sa, 0.0),
        )
        self.history.append({
            "G": G, "sa": sa, "Q": Q_delivered,
            "oat": outside[self.za], "mode": mode, "slow": self.slow.copy(),
        })
        if len(self.history) > 3:
            self.history.pop(0)

        self.slow += (t_est - self.slow) / 48.0
        self.last_obs = reading.copy()
        self.step += 1

        out = {
            "continuous_action": np.clip(np.nan_to_num(cont, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(disc, 0, 1).astype(np.int32),
        }
        self.last_action = out
        return out

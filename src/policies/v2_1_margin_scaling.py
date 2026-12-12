"""Plan V2 — Stage 2.1: Room-Size & Low-Noise Margin Scaling + Fast Geometry.

Upgrades ``V2AdaptivePhysicsOnlineARXPolicy`` with:
- Fast ``scipy.ndimage``-accelerated ``_parse_geometry`` (with pure-NumPy fallback).
- Area-normalized ``size_scale_m`` (``SIZE_MARGIN_EXP = 0.50``, clipped to ``[0.65, 1.65]``)
  and action cap detection (``valve_cap``, ``pump_cap``).
- Low-noise margin discount (``LOW_NOISE_THR = 0.015``, ``LOW_NOISE_DISCOUNT = 0.40``)
  and tightened baseline margins (``BASE_MARGIN: 0.042 -> 0.038``, ``MARGIN_SIGMA: 2.0 -> 1.90``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:
    _ndimage = None

from .v2_adaptive_physics_online_arx import V2AdaptivePhysicsOnlineARXPolicy


class V2_1MarginScalingPolicy(V2AdaptivePhysicsOnlineARXPolicy):
    """Stage 2.1: V2 + Room-Size/Low-Noise Margin Scaling."""

    name: str = "v2_1_margin_scaling"

    BASE_MARGIN: float = 0.038
    MARGIN_SIGMA: float = 1.90
    SIZE_MARGIN_EXP: float = 0.50
    SIZE_MARGIN_LO: float = 0.65
    SIZE_MARGIN_HI: float = 1.65
    LOW_NOISE_THR: float = 0.015
    LOW_NOISE_DISCOUNT: float = 0.40
    MIN_MARGIN_FLOOR: float = 0.016

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None) -> None:
        super().__init__(building_meta_data, action_spec)
        med_area = max(float(np.median(self.area)), 1.0)
        ratio = med_area / np.maximum(self.area, 1.0)
        self.size_scale_m = np.clip(ratio ** self.SIZE_MARGIN_EXP, self.SIZE_MARGIN_LO, self.SIZE_MARGIN_HI)

        _, v_hi, _, _ = self._norm_limits("reheat_valve_percentage_command", 0.0, 1.0)
        _, p_hi, _, _ = self._norm_limits("differential_pressure_setpoint", 0.0, 20.0)
        self.valve_cap = min(1.0, max(v_hi, 0.1))
        self.pump_cap = max(p_hi, 1.0)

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

    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        eff_noise = np.minimum(self.noise, self.arx_err)

        quiet_factor = np.clip((self.LOW_NOISE_THR - eff_noise) / max(self.LOW_NOISE_THR, 1e-6), 0.0, 1.0)
        adj_base = self.BASE_MARGIN * (1.0 - self.LOW_NOISE_DISCOUNT * quiet_factor) * self.size_scale_m
        margin = np.clip(
            adj_base + self.MARGIN_SIGMA * eff_noise * np.sqrt(self.size_scale_m),
            self.MIN_MARGIN_FLOOR,
            self.MAX_MARGIN,
        )

        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            n_est = max(float(self.nz), float(self.peak))
            k_req = math.ceil(math.log(self.BAYESIAN_EMPTY_P) / (n_est * math.log(35.0 / 36.0)))
            confirm_h = float(np.clip(k_req / 12.0, 0.25, self.EMPTY_CONFIRM_MAX_H))
            if np.isfinite(count) and count == 0.0 and elapsed >= confirm_h:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
            return low, high, now, True

        wait = self._hours_to_start(hour, day)
        gap_z = np.maximum(0.0, np.maximum(comfort_low - estimate, estimate - comfort_high))
        lead_z = np.clip(
            (self.PREHEAT_ZONE_BASE_H + self.PREHEAT_ZONE_H_PER_K * gap_z) * self.lead_scale,
            0.35,
            self.LEAD_MAX_HOURS,
        )
        active_z = (wait <= lead_z) | (wait <= 0.35)
        if np.any(active_z):
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.LEAD_EARLY_BUFFER_STEPS)
            if wait <= 0.42 or self.PREHEAT_POWER_EXP == 1.0:
                frac = min(1.0, 1.0 / steps_left)
            else:
                frac = min(1.0, (1.0 / steps_left) ** self.PREHEAT_POWER_EXP)
            lo_ramp = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low)
            hi_ramp = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high)
            low = np.where(active_z, np.minimum(lo_ramp, comfort_low), idle_low)
            high = np.where(active_z, np.maximum(hi_ramp, comfort_high), idle_high)
            return low, high, now, True
        return idle_low, idle_high, now, False


__all__ = ["V2_1MarginScalingPolicy"]

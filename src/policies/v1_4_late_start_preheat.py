"""Plan V1 — Stage 1.4: Per-Zone Late-Start Pre-Conditioning & 06:00 Finish Lock.

Upgrades ``V1_3FineSolverBoilerPolicy`` with the exact V2 ``_targets``:
- Replaces global ``LEAD_BASE_HOURS``/``LEAD_HOURS_PER_K``/``LEAD_MIN_HOURS``
  with per-zone physical lead time (``PREHEAT_ZONE_BASE_H = 0.12``,
  ``PREHEAT_ZONE_H_PER_K = 0.095``) and convex late-start ramp
  (``PREHEAT_POWER_EXP = 1.25``) switching to linear catch-up in the final
  25 minutes (``LEAD_EARLY_BUFFER_STEPS = 2.5``).

At Stage 1.4, every component EXCEPT OccupancySense V2.1 is 100% identical to
``V2AdaptivePhysicsOnlineARXPolicy`` (Stage 1.5).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v1_3_fine_solver_boiler import V1_3FineSolverBoilerPolicy


class V1_4LateStartPreheatPolicy(V1_3FineSolverBoilerPolicy):
    """Stage 1.4: Stage 1.3 + Per-Zone Late-Start Pre-Conditioning (06:00 Lock)."""

    name: str = "v1_4_late_start_preheat"

    PREHEAT_ZONE_BASE_H: float = 0.12
    PREHEAT_ZONE_H_PER_K: float = 0.095
    PREHEAT_POWER_EXP: float = 1.25
    LEAD_EARLY_BUFFER_STEPS: float = 2.5

    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        eff_noise = np.minimum(self.noise, self.arx_err)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * eff_noise, self.BASE_MARGIN, self.MAX_MARGIN)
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
            # Guaranteed linear finish in final 25 min absorbs 1-step observation delay cleanly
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


__all__ = ["V1_4LateStartPreheatPolicy"]

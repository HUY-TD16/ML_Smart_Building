"""Plan V4 — Stage 4.2: Cooling-Aware 6-Step Neighbor-Wall Domino Shield.

Upgrades ``V4_1DualObserverOccPolicy`` with OccupancySense V6 neighbor-wall
domino protection:
- Tracks per-zone release step (``_v6_mark_released``).
- Applies a 6-step (30-min) ``1.45x`` sigma shield on active neighbors adjacent
  to newly-released cooling rooms (``_v6_nbr_shield_mult``).
"""

from __future__ import annotations

import numpy as np

from .v4_1_dual_observer_occ import V4_1DualObserverOccPolicy


class V4_2DominoShieldSafetyPolicy(V4_1DualObserverOccPolicy):
    """Stage 4.2: Stage 4.1 + 6-Step Neighbor-Wall Domino Shield."""

    name: str = "v4_2_domino_shield_safety"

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


__all__ = ["V4_2DominoShieldSafetyPolicy"]

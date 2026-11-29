"""v4 Policy: V4ArcticHeatingPolicy (`physics_expert`).

v4 change vs `v3_anti_osc`: caps pure-heating AHU static pressure at the 308.15 K
VAV discharge saturation knee (<= 550 Pa, preventing 30% freezing outside-air
flooding in `fairbanks`/`denver`) and adds cold-ambient hot-water reset feedforward.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA, V3AntiOscillationPolicy


class V4ArcticHeatingPolicy(V3AntiOscillationPolicy):
    """Complete zero-shot physics policy across all 5 climate regimes."""

    name: str = "v4_arctic_heat"

    # At 550 Pa, VAV airflow = 1.05 m^3/s -> C_air = 1265 W/K, right at the 308.15 K
    # coil saturation knee against C_water = 561 W/K; >550 Pa only injects cold OA.
    MAX_HEATING_STATIC_PA: float = 550.0

    def _compute_heating_ahu(
        self, ctrl: Mapping[str, Any], state: dict[str, Any], max_heat_err: float, min_temp_k: float,
    ) -> tuple[float, float, float]:
        state["heat_integral"] = float(np.clip(state["heat_integral"] + max_heat_err, 0.0, self.integral_limit))
        d_cold = max(0.0, state["prev_min_temp"] - min_temp_k) if state["prev_min_temp"] is not None else 0.0

        if max_heat_err <= 1.5:
            p_cmd = -1.0
        else:
            frac = float(np.clip(
                (max_heat_err - 1.5) / 2.5 + 0.15 * (state["heat_integral"] / self.integral_limit) + 0.2 * d_cold,
                0.0, 1.0,
            ))
            target_pa = MIN_RUNNING_STATIC_PA + frac * (self.MAX_HEATING_STATIC_PA - MIN_RUNNING_STATIC_PA)
            p_cmd = self._to_norm(target_pa, self.static_pa_min, self.static_pa_max)

        return 1.0, p_cmd, float(np.clip(max_heat_err / 2.5, 0.0, 1.0))

    def _water_temp_fraction(
        self, max_shortfall_k: float, heating_efforts: list[float], min_oat_k: float | None,
    ) -> float:
        # Standing tank loss diff (350 K vs 330 K) is <130 W; run hot in sub-zero weather.
        demand = max_shortfall_k / 2.5
        ambient = float(np.clip((283.15 - min_oat_k) / 20.0, 0.0, 1.0)) if min_oat_k is not None else 0.5
        max_eff = max(heating_efforts) if heating_efforts else 0.0
        return float(np.clip(max(0.25, demand, ambient, max_eff), 0.0, 1.0))


class PhysicsExpertPolicy(V4ArcticHeatingPolicy):
    """Alias subclass whose `.name` matches the `physics_expert` registry key."""

    name: str = "physics_expert"

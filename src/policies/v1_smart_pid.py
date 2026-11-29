"""Task 1 Policy: V1SmartPIDPolicy."""

from __future__ import annotations

from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class V1SmartPIDPolicy(PIDWaterResetPolicy):
    """v1 change vs `pid_water` (PIDWaterResetPolicy): shuts off the hot-water
    pump completely (`disc=0`, `pressure=-1.0`) whenever no zone requests heat,
    eliminating idle pump electricity in warm climates while preserving full
    pump head (`+1.0`) during heating.
    """

    name = "v1_smart_pid"

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        # obs: (D,) float32 — flat observation vector (length D varies per building)
        action = super().get_action(obs)
        # cont: (3K + 2 + 2V,) float32 normalized in [-1.0, 1.0]
        cont = action["continuous_action"]
        # disc: (K + 1,) int32 in {0, 1} (K AHUs + 1 hot-water pump)
        disc = action["discrete_action"]

        # water_temp_idx action in [-1.0, 1.0] <-> [310.0 K, 350.0 K].
        # PIDWaterResetPolicy sets > -1.0 (310 K) only when at least one zone calls for heat.
        is_heating = (
            self.water_temp_idx is not None
            and float(cont[self.water_temp_idx]) > -1.0
        )

        if not is_heating:
            # Gotcha: 0.0 in [-1.0, 1.0] is 50% pump head (10.0), NOT off.
            # Must explicitly write -1.0 (0.0 native head) and discrete 0 to shut off pump.
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = np.float32(-1.0)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = np.int32(0)
        # Why we do NOT throttle pump pressure when is_heating is True:
        # Reheat coil water flow scales with sqrt(differential_pressure); lowering
        # pump head starves coils in extreme cold (fairbanks) and triggers quadratic
        # (>5 K) comfort penalties.

        return {"continuous_action": cont, "discrete_action": disc}

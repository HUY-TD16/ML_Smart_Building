"""Custom HVAC control policies developed in src/policies.

Add new policy classes to `CUSTOM_POLICIES` so they are automatically available
in `src/evaluation/run_eval.py` and `src/evaluation/quick_benchmark.py` without
modifying `starter_kit/`.
"""

from __future__ import annotations

from typing import Any

from src.policies.v1_smart_pid import V1SmartPIDPolicy
from src.policies.v2_schedule_occ import V2ScheduleOccupancyPolicy
from src.policies.v3_anti_osc import V3AntiOscillationPolicy
from src.policies.v4_arctic_heat import PhysicsExpertPolicy, V4ArcticHeatingPolicy

CUSTOM_POLICIES: dict[str, type[Any]] = {
    "v1_smart_pid": V1SmartPIDPolicy,
    "v2_schedule_occ": V2ScheduleOccupancyPolicy,
    "v3_anti_osc": V3AntiOscillationPolicy,
    "v4_arctic_heat": V4ArcticHeatingPolicy,
    "physics_expert": PhysicsExpertPolicy,
}

__all__ = [
    "V1SmartPIDPolicy",
    "V2ScheduleOccupancyPolicy",
    "V3AntiOscillationPolicy",
    "V4ArcticHeatingPolicy",
    "PhysicsExpertPolicy",
    "CUSTOM_POLICIES",
]

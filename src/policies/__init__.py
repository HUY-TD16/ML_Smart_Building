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
from src.policies.v5_anti_sawtooth import V5AntiSawtoothPolicy
from src.policies.v6_pulse_and_coast import V6PulseAndCoastPolicy
from src.policies.v7_online_sysid import V7OnlineSysIDPolicy
from src.policies.v8_mpc_world_model import V8MPCWorldModelPolicy
from src.policies.po_v1_delay_geom import POV1DelayGeomPolicy
from src.policies.physics_optimal import PhysicsOptimalPolicy
from src.policies.physics_optimal_v2 import PhysicsOptimalV2Policy
from src.policies.ml_v1_v13_fusion import MLV1V13FusionPolicy
from src.policies.ml_v2_horizon_mpc import MLV2HorizonMPCPolicy
from src.policies.ml_v3_champion_fusion import MLV3ChampionFusionPolicy
from src.policies.ml_v4_joint_solver import MLV4JointSolverPolicy
from src.policies.ml_v5_occsense_v5 import MLV5OccSenseV5Policy
from src.policies.ml_v6_strict_dominance import MLV6StrictDominancePolicy
from src.policies.ml_v7_auto_plant_sysid import MLV7AutoPlantSysIDPolicy
from src.policies.ml_v6_commissioned import MLV6CommissionedPolicy
from src.policies.ml_v8_horizon_trajectory_mpc import MLV8HorizonTrajectoryMPCPolicy

CUSTOM_POLICIES: dict[str, type[Any]] = {
    "v1_smart_pid": V1SmartPIDPolicy,
    "v2_schedule_occ": V2ScheduleOccupancyPolicy,
    "v3_anti_osc": V3AntiOscillationPolicy,
    "v4_arctic_heat": V4ArcticHeatingPolicy,
    "v5_anti_sawtooth": V5AntiSawtoothPolicy,
    "v6_pulse_and_coast": V6PulseAndCoastPolicy,
    "v7_online_sysid": V7OnlineSysIDPolicy,
    "v8_mpc_world_model": V8MPCWorldModelPolicy,
    "po_v1_delay_geom": POV1DelayGeomPolicy,
    "physics_optimal": PhysicsOptimalPolicy,
    "physics_optimal_v2": PhysicsOptimalV2Policy,
    "ml_v1_v13_fusion": MLV1V13FusionPolicy,
    "ml_v2_horizon_mpc": MLV2HorizonMPCPolicy,
    "ml_v3_champion_fusion": MLV3ChampionFusionPolicy,
    "ml_v4_joint_solver": MLV4JointSolverPolicy,
    "ml_v5_occsense_v5": MLV5OccSenseV5Policy,
    "ml_v6_strict_dominance": MLV6StrictDominancePolicy,
    "ml_v6_commissioned": MLV6CommissionedPolicy,
    "ml_v7_auto_plant_sysid": MLV7AutoPlantSysIDPolicy,
    "ml_v8_horizon_trajectory_mpc": MLV8HorizonTrajectoryMPCPolicy,
    "physics_expert": PhysicsExpertPolicy,
}

__all__ = [
    "V1SmartPIDPolicy",
    "V2ScheduleOccupancyPolicy",
    "V3AntiOscillationPolicy",
    "V4ArcticHeatingPolicy",
    "V5AntiSawtoothPolicy",
    "V6PulseAndCoastPolicy",
    "V7OnlineSysIDPolicy",
    "V8MPCWorldModelPolicy",
    "POV1DelayGeomPolicy",
    "PhysicsOptimalPolicy",
    "PhysicsOptimalV2Policy",
    "MLV1V13FusionPolicy",
    "MLV2HorizonMPCPolicy",
    "MLV3ChampionFusionPolicy",
    "MLV4JointSolverPolicy",
    "PhysicsExpertPolicy",
    "CUSTOM_POLICIES",
]

"""HVAC control policies (progressive lineage v1 -> v5).

Maps 1-to-1 to the five standalone submission notebooks in ``notebooks/submissions/``:
- ``v1`` (01): ``V1PhysicsHeatBalancePolicy`` (pure physics heat-balance baseline)
- ``v2`` (02): ``V2AdaptivePhysicsOnlineARXPolicy`` (+ geometry + online RLS ARX + OccSense V2.1)
- ``v3`` (03): ``V3NightlyBatchMLConformalPolicy`` (+ nightly Conformal Quantile & Ridge EOD ML)
- ``v4`` (04): ``V4MatchedFilterOccSlabEODPolicy`` (+ Matched-Filter OccSense V4 + Slab/EOD drain)
- ``v5`` (05): ``V5FinalDualObserverSafetyPolicy`` (+ Dual-Observer ARX V5/V6 + Domino Shield — Final)
"""

from __future__ import annotations

from .v1_physics_heat_balance import (
    V1PhysicsHeatBalancePolicy,
    V7ProHeatBalancePolicy,
)
from .v1_1_geometry_nbr import V1_1GeometryNbrPolicy
from .v1_2_online_arx import V1_2OnlineARXPolicy
from .v1_3_fine_solver_boiler import V1_3FineSolverBoilerPolicy
from .v1_4_late_start_preheat import V1_4LateStartPreheatPolicy
from .v2_adaptive_physics_online_arx import (
    V2AdaptivePhysicsOnlineARXPolicy,
    V9ChampionPolicy,
)
from .v3_nightly_batch_ml_conformal import (
    V3NightlyBatchMLConformalPolicy,
    V11MLChampionPolicy,
)
from .v4_matched_filter_occ_slab_eod import (
    V4MatchedFilterOccSlabEODPolicy,
    V13ChampionPolicy,
)
from .v5_final_dual_observer_safety import (
    V5FinalDualObserverSafetyPolicy,
    V15ChampionPolicy,
)

PLAN_V1_STAGES: dict[str, type] = {
    "v1.0": V1PhysicsHeatBalancePolicy,
    "v1.1": V1_1GeometryNbrPolicy,
    "v1.2": V1_2OnlineARXPolicy,
    "v1.3": V1_3FineSolverBoilerPolicy,
    "v1.4": V1_4LateStartPreheatPolicy,
    "v1.5": V2AdaptivePhysicsOnlineARXPolicy,
}

POLICY_REGISTRY: dict[str, type] = {
    "v1": V1PhysicsHeatBalancePolicy,
    "01": V1PhysicsHeatBalancePolicy,
    "v1_physics_heat_balance": V1PhysicsHeatBalancePolicy,
    "v1.1": V1_1GeometryNbrPolicy,
    "v1.2": V1_2OnlineARXPolicy,
    "v1.3": V1_3FineSolverBoilerPolicy,
    "v1.4": V1_4LateStartPreheatPolicy,
    "v1.5": V2AdaptivePhysicsOnlineARXPolicy,
    "v2": V2AdaptivePhysicsOnlineARXPolicy,
    "02": V2AdaptivePhysicsOnlineARXPolicy,
    "v2_adaptive_physics_online_arx": V2AdaptivePhysicsOnlineARXPolicy,
    "v3": V3NightlyBatchMLConformalPolicy,
    "03": V3NightlyBatchMLConformalPolicy,
    "v3_nightly_batch_ml_conformal": V3NightlyBatchMLConformalPolicy,
    "v4": V4MatchedFilterOccSlabEODPolicy,
    "04": V4MatchedFilterOccSlabEODPolicy,
    "v4_matched_filter_occ_slab_eod": V4MatchedFilterOccSlabEODPolicy,
    "v5": V5FinalDualObserverSafetyPolicy,
    "05": V5FinalDualObserverSafetyPolicy,
    "final": V5FinalDualObserverSafetyPolicy,
    "v5_final_dual_observer_safety": V5FinalDualObserverSafetyPolicy,
}


def get_policy_class(name: str) -> type:
    """Return a policy class by short tag (``v1``..``v5``, ``01``..``05``, ``final``) or full name."""
    key = name.strip().lower()
    if key not in POLICY_REGISTRY:
        available = sorted(POLICY_REGISTRY.keys())
        raise KeyError(f"Unknown policy {name!r}. Available: {available}")
    return POLICY_REGISTRY[key]


__all__ = [
    "V1PhysicsHeatBalancePolicy",
    "V2AdaptivePhysicsOnlineARXPolicy",
    "V3NightlyBatchMLConformalPolicy",
    "V4MatchedFilterOccSlabEODPolicy",
    "V5FinalDualObserverSafetyPolicy",
    "V7ProHeatBalancePolicy",
    "V9ChampionPolicy",
    "V11MLChampionPolicy",
    "V13ChampionPolicy",
    "V15ChampionPolicy",
    "V1_1GeometryNbrPolicy",
    "V1_2OnlineARXPolicy",
    "V1_3FineSolverBoilerPolicy",
    "V1_4LateStartPreheatPolicy",
    "PLAN_V1_STAGES",
    "POLICY_REGISTRY",
    "get_policy_class",
]

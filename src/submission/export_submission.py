"""Export standalone pure-NumPy Kaggle submission notebooks for intermediate policy stages.

Builds self-contained ``.ipynb`` files under ``notebooks/submissions/`` by bundling
the required ``src/policies/`` base class + subclass chain together with the
official ``SmartBuildingsInferenceServer`` wrapper.
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SUBMISSIONS_DIR = REPO_ROOT / "notebooks" / "submissions"

KAGGLE_HEADER = '''from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:
    _ndimage = None

_CANDIDATES = [
    Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),
    Path('/kaggle/input/neurips-2026-smart-buildings'),
]
_DATA_ROOT = next((p for p in _CANDIDATES if (p / 'kaggle_evaluation').exists()), _CANDIDATES[0])
COMPETITION_DATA_FOLDER = str(_DATA_ROOT) + '/'
if str(_DATA_ROOT / 'kaggle_evaluation') not in sys.path:
    sys.path.append(str(_DATA_ROOT / 'kaggle_evaluation'))
if str(_DATA_ROOT) not in sys.path:
    sys.path.append(str(_DATA_ROOT))

from kaggle_evaluation import smart_buildings_inference_server
'''


@dataclass(frozen=True)
class ExportSpec:
    tag: str
    notebook_name: str
    target_class: str
    chain: tuple[tuple[str, str], ...]  # ordered (policy_rel_path, class_name), base first
    title: str
    summary: str


STAGE_EXPORT_SPECS: tuple[ExportSpec, ...] = (
    ExportSpec(
        tag="v1.1",
        notebook_name="01_1_geometry_nbr.ipynb",
        target_class="V1_1GeometryNbrPolicy",
        chain=(
            ("src/policies/v1_physics_heat_balance.py", "V1PhysicsHeatBalancePolicy"),
            ("src/policies/v1_1_geometry_nbr.py", "V1_1GeometryNbrPolicy"),
        ),
        title="V1.1 — Inter-Zone Geometry & Neighbor Wall Conduction",
        summary="Upgrades `v1` with `_parse_geometry` and `_nbr_heat` (`NEIGHBOR_W_PER_M_K = 2.0`).",
    ),
    ExportSpec(
        tag="v1.2",
        notebook_name="01_2_online_arx.ipynb",
        target_class="V1_2OnlineARXPolicy",
        chain=(
            ("src/policies/v1_physics_heat_balance.py", "V1PhysicsHeatBalancePolicy"),
            ("src/policies/v1_1_geometry_nbr.py", "V1_1GeometryNbrPolicy"),
            ("src/policies/v1_2_online_arx.py", "V1_2OnlineARXPolicy"),
        ),
        title="V1.2 — Gated 2nd-Order Online RLS Storage ARX + Margin Tightening",
        summary="Upgrades `v1.1` with gated 2nd-order Online RLS ARX guard (`ARX_ERROR_RATIO = 0.90`) and tightened margins (`0.042 / 2.0`).",
    ),
    ExportSpec(
        tag="v1.3",
        notebook_name="01_3_fine_solver_boiler.ipynb",
        target_class="V1_3FineSolverBoilerPolicy",
        chain=(
            ("src/policies/v1_physics_heat_balance.py", "V1PhysicsHeatBalancePolicy"),
            ("src/policies/v1_1_geometry_nbr.py", "V1_1GeometryNbrPolicy"),
            ("src/policies/v1_2_online_arx.py", "V1_2OnlineARXPolicy"),
            ("src/policies/v1_3_fine_solver_boiler.py", "V1_3FineSolverBoilerPolicy"),
        ),
        title="V1.3 (`V8b` Foundation) — Fine 0.5 K AHU Solver, Continuous P_exact & OAT/F32 Boiler",
        summary="Upgrades `v1.2` with fine 0.5 K SAT grid, continuous `P_exact`, quadratic comfort cost, OAT boiler curve, and upward float32 pump encoding.",
    ),
    ExportSpec(
        tag="v1.4",
        notebook_name="01_4_late_start_preheat.ipynb",
        target_class="V1_4LateStartPreheatPolicy",
        chain=(
            ("src/policies/v1_physics_heat_balance.py", "V1PhysicsHeatBalancePolicy"),
            ("src/policies/v1_1_geometry_nbr.py", "V1_1GeometryNbrPolicy"),
            ("src/policies/v1_2_online_arx.py", "V1_2OnlineARXPolicy"),
            ("src/policies/v1_3_fine_solver_boiler.py", "V1_3FineSolverBoilerPolicy"),
            ("src/policies/v1_4_late_start_preheat.py", "V1_4LateStartPreheatPolicy"),
        ),
        title="V1.4 — Per-Zone Late-Start Pre-Conditioning & 06:00 Finish Lock",
        summary="Upgrades `v1.3` with independent per-zone late-start pre-conditioning (`PREHEAT_POWER_EXP = 1.25`) and 06:00 linear finish lock.",
    ),
    ExportSpec(
        tag="v2.1",
        notebook_name="02_1_margin_scaling.ipynb",
        target_class="V2_1MarginScalingPolicy",
        chain=(
            ("src/policies/v2_adaptive_physics_online_arx.py", "V2AdaptivePhysicsOnlineARXPolicy"),
            ("src/policies/v2_1_margin_scaling.py", "V2_1MarginScalingPolicy"),
        ),
        title="V2.1 — Room-Size & Low-Noise Margin Scaling + Fast Geometry",
        summary="Upgrades `v2` with area-normalized `size_scale_m`, low-noise margin discount, `scipy.ndimage` geometry parsing, and tightened base margins (`0.038 / 1.90`).",
    ),
    ExportSpec(
        tag="v2.2",
        notebook_name="02_2_finish_lock_eod_shutoff.ipynb",
        target_class="V2_2FinishLockEODShutoffPolicy",
        chain=(
            ("src/policies/v2_adaptive_physics_online_arx.py", "V2AdaptivePhysicsOnlineARXPolicy"),
            ("src/policies/v2_1_margin_scaling.py", "V2_1MarginScalingPolicy"),
            ("src/policies/v2_2_finish_lock_eod_shutoff.py", "V2_2FinishLockEODShutoffPolicy"),
        ),
        title="V2.2 (`V10` Foundation) — 06:00 Finish Lock + EOD AHU Shutoff",
        summary="Upgrades `v2.1` with `EOD_SHUTOFF_STEPS = 1`, `LEAD_EARLY_BUFFER_STEPS = 3.0`, `ahu_was_on` cold-start return weights, and 3 dynamic cooling SATs.",
    ),
    ExportSpec(
        tag="v2.3",
        notebook_name="02_3_conformal_margin_ml.ipynb",
        target_class="V2_3ConformalMarginMLPolicy",
        chain=(
            ("src/policies/v2_adaptive_physics_online_arx.py", "V2AdaptivePhysicsOnlineARXPolicy"),
            ("src/policies/v2_1_margin_scaling.py", "V2_1MarginScalingPolicy"),
            ("src/policies/v2_2_finish_lock_eod_shutoff.py", "V2_2FinishLockEODShutoffPolicy"),
            ("src/policies/v2_3_conformal_margin_ml.py", "V2_3ConformalMarginMLPolicy"),
        ),
        title="V2.3 — Nightly Batch ML #1: Asymmetric Split-Conformal Quantile Margin",
        summary="Upgrades `v2.2` with nightly Asymmetric Split-Conformal Quantile calibration (`q = 0.94`, `scale = 1.15`, `blend = 0.60`, 7-day rolling buffer).",
    ),
    ExportSpec(
        tag="v3.1",
        notebook_name="03_1_matched_filter_occ.ipynb",
        target_class="V3_1MatchedFilterOccPolicy",
        chain=(
            ("src/policies/v3_nightly_batch_ml_conformal.py", "V3NightlyBatchMLConformalPolicy"),
            ("src/policies/v3_1_matched_filter_occ.py", "V3_1MatchedFilterOccPolicy"),
        ),
        title="V3.1 (`V12` Milestone) — OccupancySense V4 (Matched-Filter & Active-Zone Veto)",
        summary="Upgrades `v3` with 2-step matched-filter OccupancySense V4, heteroscedastic LLR, Pigeonhole Principle room cap, and active-zone HVAC spike veto.",
    ),
    ExportSpec(
        tag="v3.2",
        notebook_name="03_2_slab_deep_freeze.ipynb",
        target_class="V3_2SlabDeepFreezePolicy",
        chain=(
            ("src/policies/v3_nightly_batch_ml_conformal.py", "V3NightlyBatchMLConformalPolicy"),
            ("src/policies/v3_1_matched_filter_occ.py", "V3_1MatchedFilterOccPolicy"),
            ("src/policies/v3_2_slab_deep_freeze.py", "V3_2SlabDeepFreezePolicy"),
        ),
        title="V3.2 — Slab Deep-Freeze Preheat (`mass_cold_gap > 17.0 K`)",
        summary="Upgrades `v3.1` with post-weekend extreme-cold slab recovery (preheat window up to `8.0 h`, softened ramp exponent down to `0.80`, and boiler pre-boost).",
    ),
    ExportSpec(
        tag="v4.1",
        notebook_name="04_1_dual_observer_occ.ipynb",
        target_class="V4_1DualObserverOccPolicy",
        chain=(
            ("src/policies/v4_matched_filter_occ_slab_eod.py", "V4MatchedFilterOccSlabEODPolicy"),
            ("src/policies/v4_1_dual_observer_occ.py", "V4_1DualObserverOccPolicy"),
        ),
        title="V4.1 (`V14` Milestone) — Dual-Observer ARX OccupancySense V5",
        summary="Upgrades `v4` with inverse-variance fusion of 1-node and 2nd-order RLS ARX residuals (`3.3x` SNR) plus Consistency & Neighbor Shock Guards.",
    ),
    ExportSpec(
        tag="v4.2",
        notebook_name="04_2_domino_shield_safety.ipynb",
        target_class="V4_2DominoShieldSafetyPolicy",
        chain=(
            ("src/policies/v4_matched_filter_occ_slab_eod.py", "V4MatchedFilterOccSlabEODPolicy"),
            ("src/policies/v4_1_dual_observer_occ.py", "V4_1DualObserverOccPolicy"),
            ("src/policies/v4_2_domino_shield_safety.py", "V4_2DominoShieldSafetyPolicy"),
        ),
        title="V4.2 — Cooling-Aware 6-Step Neighbor-Wall Domino Shield",
        summary="Upgrades `v4.1` with 6-step (30-min) `1.45x` sigma shielding for active neighbors adjacent to newly-released cooling rooms.",
    ),
)


def _extract_from_func_to_cls(src: str, first_fn: str, cls_name: str) -> str:
    lines = src.splitlines()
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == first_fn)
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    return "\n".join(lines[fn_node.lineno - 1 : cls_node.end_lineno])


def _extract_class(src: str, cls_name: str) -> str:
    lines = src.splitlines()
    tree = ast.parse(src)
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    return "\n".join(lines[cls_node.lineno - 1 : cls_node.end_lineno])


def _make_notebook(md_text: str, code_text: str) -> dict:
    def _to_lines(s: str) -> list[str]:
        parts = s.splitlines(keepends=True)
        return parts if parts else [""]

    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": _to_lines(md_text)},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_lines(code_text),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def export_stage(spec: ExportSpec, *, root: Path = REPO_ROOT, out_dir: Path = SUBMISSIONS_DIR) -> Path:
    """Export one intermediate policy stage into a standalone Kaggle submission notebook."""
    base_rel, base_cls = spec.chain[0]
    base_src = (root / base_rel).read_text(encoding="utf-8")
    parts = [_extract_from_func_to_cls(base_src, "_natural", base_cls)]

    for sub_rel, sub_cls in spec.chain[1:]:
        sub_src = (root / sub_rel).read_text(encoding="utf-8")
        parts.append(_extract_class(sub_src, sub_cls))

    policy_name = spec.notebook_name.replace(".ipynb", "")
    wrapper = f'''


class SubmissionPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._policy = {spec.target_class}(building_meta_data, action_spec)
        self._cont_low = action_spec['continuous_action'].low
        self._cont_high = action_spec['continuous_action'].high
        self._disc_low = action_spec['discrete_action'].low
        self._disc_high = action_spec['discrete_action'].high
        print(f'[{policy_name}] Controlling building with {{self._policy.nz}} zones', flush=True)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        act = self._policy.get_action(obs)
        return {{
            'continuous_action': np.clip(act['continuous_action'], self._cont_low, self._cont_high).astype(np.float32),
            'discrete_action': np.clip(act['discrete_action'], self._disc_low, self._disc_high).astype(np.int32),
        }}


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
'''

    code_text = (
        f'"""Kaggle submission for `{policy_name}` (NeurIPS 2026 Smart Buildings)."""\n\n'
        + KAGGLE_HEADER
        + "\n"
        + "\n\n\n".join(parts)
        + wrapper
    )
    ast.parse(code_text)

    md_text = (
        f"# NeurIPS 2026 Smart Buildings — `{spec.title}`\n\n"
        f"Standalone pure-NumPy Kaggle submission notebook for **`{spec.tag}` (`{spec.target_class}`)**.\n\n"
        f"- **Summary:** {spec.summary}\n"
        f"- **Offline & Pure-NumPy:** No external ML libraries or network access required (`Internet OFF`).\n"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / spec.notebook_name
    out_path.write_text(
        json.dumps(_make_notebook(md_text, code_text), indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tags",
        nargs="+",
        default=["all"],
        help="Stage tags to export (e.g. v1.1 v2.3) or 'all' for all 11 intermediate stages.",
    )
    args = parser.parse_args(argv)

    want_all = any(t.lower() == "all" for t in args.tags)
    wanted = {t.lower() for t in args.tags}
    specs = [s for s in STAGE_EXPORT_SPECS if want_all or s.tag.lower() in wanted]
    if not specs:
        raise SystemExit(f"No stage matched {args.tags!r}")

    for spec in specs:
        out_path = export_stage(spec)
        print(f"[EXPORTED] {spec.tag:4s} -> {out_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

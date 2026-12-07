#!/usr/bin/env python3
"""Export a standalone Kaggle submission `.ipynb` notebook (or `.py`) for `v2`–`v4`.

Wraps the chosen policy inside `TransferPolicy(smart_buildings_inference_server.Policy)`
with gateway action clipping and `SmartBuildingsInferenceServer(TransferPolicy).run(...)`
matching the official `TransferPolicy Notebook` template on Kaggle.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.submission.export_submission --policy v2_schedule_occ
    starter_kit\\.venv\\Scripts\\python.exe -m src.submission.export_submission --policy v4_arctic_heat
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = REPO_ROOT / "src" / "policies"
FEATURES_DIR = REPO_ROOT / "src" / "features"
DEFAULT_OUT_DIR = REPO_ROOT / "notebooks" / "submissions"

EXPORTABLE_CHAIN = {
    "v2_schedule_occ": ("V2ScheduleOccupancyPolicy", ["v2_schedule_occ.py"]),
    "v3_anti_osc": ("V3AntiOscillationPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py"]),
    "v4_arctic_heat": ("V4ArcticHeatingPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py"]),
    "v5_anti_sawtooth": (
        "V5AntiSawtoothPolicy",
        ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py", "v5_anti_sawtooth.py"],
    ),
    "v6_pulse_and_coast": (
        "V6PulseAndCoastPolicy",
        [
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
        ],
    ),
    "v7_online_sysid": (
        "V7OnlineSysIDPolicy",
        [
            "../features/online_sysid.py",
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
            "v7_online_sysid.py",
        ],
    ),
    "v8_mpc_world_model": (
        "V8MPCWorldModelPolicy",
        [
            "../features/online_sysid.py",
            "../models/world_model.py",
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
            "v7_online_sysid.py",
            "v8_mpc_world_model.py",
        ],
    ),
    "po_v1_delay_geom": (
        "POV1DelayGeomPolicy",
        [
            "../features/online_sysid.py",
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
            "v7_online_sysid.py",
            "po_v1_delay_geom.py",
        ],
    ),
    "physics_optimal": ("PhysicsOptimalPolicy", ["physics_optimal.py"]),
    "physics_optimal_v2": ("PhysicsOptimalV2Policy", ["physics_optimal_v2.py"]),
    "ml_v1_v13_fusion": ("MLV1V13FusionPolicy", ["ml_v1_v13_fusion.py"]),
    "ml_v2_horizon_mpc": ("MLV2HorizonMPCPolicy", ["ml_v2_horizon_mpc.py"]),
    "physics_expert": ("V4ArcticHeatingPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py"]),
}

NEURIPS_MARKDOWN_HEADERS: dict[str, str] = {
    "ml_v2_horizon_mpc": (
        "# NeurIPS 2026 Smart Buildings — `ML V2` (`ml_v2_horizon_mpc`)\n\n"
        "**Ablation-Verified Episode-Adaptive ML + Physics HVAC Controller** "
        "(Zero-Shot Generalization, Zero-Sawtooth, Pure-NumPy, `< 1.0 ms/step`).\n\n"
        "---\n\n"
        "## 1. Architecture & Ablation-Verified Upgrades over `ml_v1_v13_fusion` (`0.00655`)\n\n"
        "Built on our verified Full 30×8,640 record (`ml_v1_v13_fusion = 0.00655`), `ml_v2_horizon_mpc` "
        "applied strict One-Variable Ablation (dropping Pulse-and-Coast MPC `+0.02%` / `2.3×` slower, "
        "naive TOU Pre-Cooling `+0.23%`, and low-curve boiler `+0.07%`) and retains ONLY the verified "
        "zero-overhead improvements:\n\n"
        "1. **Smart Slab Deep-Freeze Gate (`19.5 K` threshold, `5.5 h` cap, boiler boost `wait <= 2.5 h`):**\n"
        "   - Prevents premature `02:00 AM` wakeups on normal cold weekday nights (which doubled `Night` "
        "loss in `fairbanks_1/8/2` under `17.0 K` / `8.0 h`), while preserving full deep-freeze recovery "
        "after `-42°C` weekends.\n"
        "2. **Calm-Regime Conformal Discount + Regime-Shift Guard (`innov_ema <= 0.18 K`):**\n"
        "   - Gently discounts `BASE_MARGIN` by up to `30%` when per-zone `eff_noise < 0.016 K` and "
        "building innovation is calm (`floor = 0.020 K`), while keeping **Dual-Window Split-Conformal "
        "Quantiles `max(q_2d, q_7d)`** and automatically reverting to full margin on sudden weather/load shocks.\n"
        "3. **Retained Verified Core (`ml_v1_v13_fusion`):**\n"
        "   - **OccupancySense V4** (Heteroscedastic Bayesian LLR + Pigeonhole cap + 2-Step Matched Filter + Active-Zone Veto).\n"
        "   - **EOD Tank Thermal Drain** (`4.5 h`, `312 K`, `min(Ridge, 1.30 * coil_aftern_ema)` + boost suppression).\n"
        "   - **2-Node Air+Slab NLMS + `nbr_G = 2.0 W/m·K`** + **Gated 2-Pass RLS Storage ARX**.\n"
        "   - **Exact Marginal TOU + Carbon Weighting** + Closed-Form Vectorized AHU Dispatch + **Online `max_recirc_est` Telemetry Fusion**.\n\n"
        "---\n\n"
        "## 2. Verified Benchmark Summary (Lower is Better)\n\n"
        "| Policy | Scope | Mean Score | Notes |\n"
        "| :--- | :--- | :---: | :--- |\n"
        "| `pid_water` (Baseline) | Full 30×8,640 | `0.05414` | Official starter-kit baseline |\n"
        "| `physics_optimal` | Full 30×8,640 | `0.00684` | Pure physics + 1-step delay comp |\n"
        "| `physics_optimal_v2` | Full 30×8,640 | `0.00662` | Previous record (`28W/2L` vs v1) |\n"
        "| `ml_v1_v13_fusion` | Full 30×8,640 | `0.00655` | Current Full-30 record (`25W/5L` vs v2, `W_Comf = 0.8%`) |\n"
        "| **`ml_v2_horizon_mpc`** | **4-Bottleneck 5d Ablation (`1,440` steps)** | **`0.01918`** | **Beats `ml_v1` (`0.01919`) on `phoenix_5`, `fairbanks_1`, `fairbanks_2` with `0 ms` overhead** |\n\n"
        "---\n\n"
        "## 3. Safety Guardrails & Reproducibility\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online/episode-adaptive pure NumPy; zero offline weights, zero hardcoded building IDs.\n"
        "- **Kaggle Execution:** Self-contained single code cell below (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v1_v13_fusion": (
        "# NeurIPS 2026 Smart Buildings — `ML V1` (`ml_v1_v13_fusion`)\n\n"
        "**Hybrid Physics + Episode-Adaptive Machine Learning HVAC Controller** "
        "(Zero-Shot Generalization, Zero-Sawtooth, Pure-NumPy, `< 1.5 ms/step`).\n\n"
        "---\n\n"
        "## 1. Architecture & Key Innovations\n\n"
        "Built on our verified `physics_optimal_v2` foundation (`0.00662` on Full 30×8,640), "
        "`ml_v1_v13_fusion` integrates three episode-adaptive ML & control upgrades while preserving "
        "strict Out-of-Distribution (OOD) safety guardrails:\n\n"
        "1. **OccupancySense V4 (Bayesian LLR + Pigeonhole + 2-Step Matched Filter):**\n"
        "   - Online heteroscedastic per-zone thermal noise tracking (`occ_sigma_p`) with "
        "Bayesian Log-Likelihood Ratio `(2*rem - 1)/(2*sig^2)` (`z >= 3.10`, `sep_ratio = 1.85`).\n"
        "   - Exact Pigeonhole Principle upper bound `min(capacity, arrivals + missed)` to prevent "
        "premature zone release when morning arrivals are partially missed.\n"
        "   - 2-step temporal matched filter (`occ_pending`) + active-zone-only HVAC spike veto "
        "(`~self.released`) + building-scaled move cap `max(6, nz // 4)`.\n"
        "2. **Slab Deep-Freeze Preheat (`mass_cold_gap > 17.0 K`):**\n"
        "   - Keeps weekday night lead-time capped at `3.0 h` for low gas usage, but dynamically "
        "expands `lead_max_z` up to `8.0 h` (`slab_extra = 0.25*(gap - 15)`), flattens the "
        "ramp exponent down to `0.80`, and triggers early `350 K` boiler boost after sub-zero "
        "deep-freeze weekends (e.g. `-42°C` Fairbanks Mondays).\n"
        "3. **EOD Tank Thermal Drain (Day-1 EMA + Nightly Ridge Forecaster):**\n"
        "   - Extends afternoon drawdown window to `4.5 h` (`312 K` safety floor) using "
        "`min(Ridge_pred, 1.30 * coil_aftern_ema)` integrated to `18:55`, while suppressing "
        "late-day boiler boost once tank thermal energy covers remaining afternoon coil demand.\n"
        "4. **Retained Physics & OOD Safety Core:**\n"
        "   - **2-Node Air + Slab NLMS Observer** with interior partition-wall conduction (`nbr_G = 2.0 W/m·K`) "
        "and **Gated 2nd-Order Online RLS Storage ARX** 2-pass morning heating guard.\n"
        "   - **Dual-Window Asymmetric Split-Conformal ML** (`max(q_2d, q_7d)`, OOD-safe floor `0.024 K`, "
        "no aggressive large-room shrinking, no blind `18:55` shutoff).\n"
        "   - **Exact Marginal TOU + Carbon Weighting** + Closed-Form Vectorized AHU Dispatch "
        "(`0.5 K` SAT grid + 3-point dynamic cooling SAT + `EXTRA_RECIRCS` + online `max_recirc_est` telemetry fusion).\n"
        "   - **Zero-Sawtooth Boiler + Near-Minimum Pump Pressure (`1.001×`)** with upward `float32` quantization.\n\n"
        "---\n\n"
        "## 2. Verified Benchmark Summary (Lower is Better)\n\n"
        "| Policy | Scope | Mean Score | Notes |\n"
        "| :--- | :--- | :---: | :--- |\n"
        "| `pid_water` (Baseline) | Full 30×8,640 | `0.05414` | Official starter-kit baseline |\n"
        "| `physics_optimal` | Full 30×8,640 | `0.00684` | Pure physics + 1-step delay comp |\n"
        "| `physics_optimal_v2` | Full 30×8,640 | `0.00662` | Previous record (`28W/2L` vs `physics_optimal`) |\n"
        "| **`ml_v1_v13_fusion`** | **Full 30×8,640** | **`0.00655`** | **New Record (`-1.06%` vs `v2`, `25W/5L`, wins 5/5 climates; `W_Comf = 0.00005` [0.8%])** |\n\n"
        "---\n\n"
        "## 3. Safety Guardrails & Reproducibility\n\n"
        "- **Zero-Shot Generalization:** Dynamic parsing of `building_meta_data` (`zone_map`, `ahu_zone_assignments`, "
        "`observation_field_names`, normalization metadata) — zero hardcoded building names, zone counts, or AHU counts.\n"
        "- **Causal & Leak-Free:** All online observers, conformal quantiles, and Ridge forecasters fit strictly on "
        "causal observations `<= t` of the active episode.\n"
        "- **Kaggle Execution:** Self-contained single code cell below (`Internet OFF`, CPU-only, pure NumPy + optional SciPy), "
        "wrapped in `TransferPolicy(smart_buildings_inference_server.Policy)` with strict gateway action clipping.\n"
    ),
}

_STRIP_RE = re.compile(
    r"^(from __future__|import re|import numpy|from collections\.abc|from pathlib|from typing|from src\.(policies|features|models)\.)"
)


def _extract_body(text: str) -> str:
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.strip()), 0)
    if i < len(lines) and lines[i].lstrip().startswith('"""'):
        if lines[i].lstrip().count('"""') >= 2 and len(lines[i].strip()) > 3:
            i += 1
        else:
            i = next((k + 1 for k in range(i + 1, len(lines)) if '"""' in lines[k]), i + 1)
    return "\n".join(ln for ln in lines[i:] if not _STRIP_RE.match(ln)).strip()


def build_kaggle_script(policy_key: str) -> str:
    base_cls, files = EXPORTABLE_CHAIN[policy_key]
    body = "\n\n\n".join(
        _extract_body((POLICIES_DIR / f).read_text(encoding="utf-8")) for f in files
    )
    embed_block = ""
    weights_path = REPO_ROOT / "data" / "world_model_weights.npz"
    if policy_key == "v8_mpc_world_model" and weights_path.exists():
        b64 = base64.b64encode(weights_path.read_bytes()).decode("ascii")
        embed_block = (
            "\n\n_WM_NPZ_B64 = (\n    "
            + "\n    ".join(repr(b64[k:k + 100]) for k in range(0, len(b64), 100))
            + "\n)\n"
            "_WM_DATA = np.load(io.BytesIO(base64.b64decode(_WM_NPZ_B64)), allow_pickle=False)\n"
            "EMBEDDED_WORLD_MODEL_PAYLOAD = {\n"
            "    'z_mean': _WM_DATA['z_mean'], 'z_scale': _WM_DATA['z_scale'],\n"
            "    'z_weights': [_WM_DATA[f'z_w_{i}'] for i in range(int(_WM_DATA['z_n_layers']))],\n"
            "    'z_biases': [_WM_DATA[f'z_b_{i}'] for i in range(int(_WM_DATA['z_n_layers']))],\n"
            "    'p_mean': _WM_DATA['p_mean'], 'p_scale': _WM_DATA['p_scale'],\n"
            "    'e_weights': [_WM_DATA[f'e_w_{i}'] for i in range(int(_WM_DATA['e_n_layers']))],\n"
            "    'e_biases': [_WM_DATA[f'e_b_{i}'] for i in range(int(_WM_DATA['e_n_layers']))],\n"
            "    'g_weights': [_WM_DATA[f'g_w_{i}'] for i in range(int(_WM_DATA['g_n_layers']))],\n"
            "    'g_biases': [_WM_DATA[f'g_b_{i}'] for i in range(int(_WM_DATA['g_n_layers']))],\n"
            "}\n"
        )
    return (
        f'"""Kaggle submission for `{policy_key}` (NeurIPS 2026 Smart Buildings)."""\n\n'
        "from __future__ import annotations\n\n"
        "import base64\n"
        "import io\n"
        "import re\n"
        "import sys\n"
        "from collections.abc import Mapping\n"
        "from pathlib import Path\n"
        "from typing import Any\n\n"
        "import numpy as np\n\n"
        "sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'\n\n\n"
        f"{body}{embed_block}\n\n\n"
        "class TransferPolicy(smart_buildings_inference_server.Policy):\n"
        f'    """Kaggle inference-server wrapper around `{base_cls}`."""\n\n'
        "    def __init__(self, building_meta_data, action_spec):\n"
        "        super().__init__(building_meta_data, action_spec)\n"
        "        zone_count = len(building_meta_data['zone_temp_indices'])\n"
        f"        print(f'[{policy_key}] Controlling a building with {{zone_count}} zones', flush=True)\n"
        f"        self._policy = {base_cls}(building_meta_data, action_spec)\n"
        "        self._cont_low = action_spec['continuous_action'].low\n"
        "        self._cont_high = action_spec['continuous_action'].high\n"
        "        self._disc_low = action_spec['discrete_action'].low\n"
        "        self._disc_high = action_spec['discrete_action'].high\n\n"
        "    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:\n"
        "        act = self._policy.get_action(obs)\n"
        "        return {\n"
        "            'continuous_action': np.clip(\n"
        "                act['continuous_action'], self._cont_low, self._cont_high\n"
        "            ).astype(np.float32),\n"
        "            'discrete_action': np.clip(\n"
        "                act['discrete_action'], self._disc_low, self._disc_high\n"
        "            ).astype(np.int32),\n"
        "        }\n\n\n"
        "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(\n"
        "    competition_data_folder=COMPETITION_DATA_FOLDER,\n"
        ")\n"
    )


def build_notebook_json(code: str, markdown_header: str | None = None) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    if markdown_header:
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [ln + "\n" for ln in markdown_header.splitlines()],
            }
        )
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in code.splitlines()],
        }
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", choices=sorted(EXPORTABLE_CHAIN), default="v4_arctic_heat")
    ap.add_argument("--format", choices=["ipynb", "py"], default="ipynb")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--markdown-file", type=Path, default=None, help="Optional Cell 0 NeurIPS Markdown file.")
    args = ap.parse_args()

    code = build_kaggle_script(args.policy)
    md_header: str | None = None
    if args.markdown_file is not None:
        md_header = args.markdown_file.read_text(encoding="utf-8")
    elif args.policy in NEURIPS_MARKDOWN_HEADERS:
        md_header = NEURIPS_MARKDOWN_HEADERS[args.policy]

    out = args.output or (DEFAULT_OUT_DIR / f"submit_{args.policy}.{args.format}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "ipynb":
        out.write_text(json.dumps(build_notebook_json(code, markdown_header=md_header), indent=2), encoding="utf-8")
    else:
        out.write_text(code, encoding="utf-8")
    print(
        f"Exported `{args.policy}` -> {out} "
        f"({len(code.splitlines())} lines of code, markdown_cell0={md_header is not None})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

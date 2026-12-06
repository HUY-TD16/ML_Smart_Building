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
    "physics_expert": ("V4ArcticHeatingPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py"]),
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


def build_notebook_json(code: str) -> dict[str, Any]:
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [ln + "\n" for ln in code.splitlines()],
            }
        ],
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
    args = ap.parse_args()

    code = build_kaggle_script(args.policy)
    out = args.output or (DEFAULT_OUT_DIR / f"submit_{args.policy}.{args.format}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "ipynb":
        out.write_text(json.dumps(build_notebook_json(code), indent=2), encoding="utf-8")
    else:
        out.write_text(code, encoding="utf-8")
    print(f"Exported `{args.policy}` -> {out} ({len(code.splitlines())} lines of code)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

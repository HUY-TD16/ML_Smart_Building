#!/usr/bin/env python3
"""Evaluate policies from `src.policies` without modifying `starter_kit/`.

This wrapper dynamically injects `CUSTOM_POLICIES` into
`smart_buildings.evaluate.POLICY_MAP` at runtime and executes the official
evaluator from `starter_kit/`.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.run_eval --policies v1_smart_pid --steps 288
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"

for p in (str(REPO_ROOT), str(STARTER_KIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smart_buildings import evaluate as sb_evaluate  # noqa: E402
from src.policies import CUSTOM_POLICIES  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    # Dynamically register all custom policies from src/policies
    sb_evaluate.POLICY_MAP.update(CUSTOM_POLICIES)
    # Gin config files use paths relative to starter_kit/
    os.chdir(STARTER_KIT_DIR)
    sb_evaluate.main(argv)


if __name__ == "__main__":
    main()

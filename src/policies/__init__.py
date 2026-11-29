"""Custom HVAC control policies developed in src/policies.

Add new policy classes to `CUSTOM_POLICIES` so they are automatically available
in `src/evaluation/run_eval.py` and `src/evaluation/quick_benchmark.py` without
modifying `starter_kit/`.
"""

from __future__ import annotations

from typing import Any

from src.policies.v1_smart_pid import V1SmartPIDPolicy

CUSTOM_POLICIES: dict[str, type[Any]] = {
    "v1_smart_pid": V1SmartPIDPolicy,
}

__all__ = ["V1SmartPIDPolicy", "CUSTOM_POLICIES"]

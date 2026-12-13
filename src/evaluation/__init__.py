"""Local evaluation and parallel benchmark utilities."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ALL_STAGES",
    "MAIN_5",
    "run_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import benchmark

        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

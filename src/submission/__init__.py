"""Packaging and offline verification utilities for Kaggle submissions."""

from __future__ import annotations

from typing import Any

__all__ = [
    "SUBMISSION_SPECS",
    "SubmissionSpec",
    "VerificationResult",
    "verify_all",
    "verify_notebook",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import verify_submission

        return getattr(verify_submission, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

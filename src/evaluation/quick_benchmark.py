#!/usr/bin/env python3
"""Quick benchmark runner to test and compare policies in `src/policies/` locally.

Modes:
  --mode smoke      : Run 1 day (288 steps) on 2 contrasting climates
                      (fairbanks_1 cold & phoenix_5 hot) for BOTH your policy
                      and `pid_water`, then print a side-by-side comparison.
  --mode 5climates  : Run full 30 days (8640 steps) on 5 climates of
                      building_train_1 and score against baseline_returns.json.
  --mode full       : Run full 30 days (8640 steps) on all 30 scenarios and
                      compute the official Leaderboard Score.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.quick_benchmark --mode smoke
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.quick_benchmark --mode 5climates
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.quick_benchmark --mode full
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"


def get_python_executable() -> str:
    """Prefer the local .venv Python inside starter_kit if available."""
    venv_py_win = STARTER_KIT_DIR / ".venv" / "Scripts" / "python.exe"
    venv_py_unix = STARTER_KIT_DIR / ".venv" / "bin" / "python"
    if venv_py_win.exists():
        return str(venv_py_win)
    if venv_py_unix.exists():
        return str(venv_py_unix)
    return sys.executable


def run_cmd(cmd: list[str], cwd: Path = REPO_ROOT) -> int:
    print(f"\n>>> Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd))
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["smoke", "5climates", "full"],
        default="smoke",
        help="Benchmark mode (default: smoke)",
    )
    parser.add_argument(
        "--policy",
        default="v1_smart_pid",
        help="Policy key to test (default: v1_smart_pid)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Custom results directory (relative to starter_kit/)",
    )
    args = parser.parse_args()

    py = get_python_executable()

    if args.mode == "smoke":
        res_dir = args.results_dir or Path("results/smoke_test")
        rc = run_cmd(
            [
                py,
                "-m",
                "src.evaluation.run_eval",
                "--policies",
                args.policy,
                "pid_water",
                "--buildings",
                "building_train_1",
                "--weathers",
                "fairbanks_1",
                "phoenix_5",
                "--steps",
                "288",
                "--results-dir",
                str(res_dir),
            ]
        )
        if rc != 0:
            return rc
        return run_cmd(
            [
                py,
                "-m",
                "src.evaluation.compare_runs",
                str(STARTER_KIT_DIR / res_dir),
            ]
        )

    elif args.mode == "5climates":
        res_dir = args.results_dir or Path("results/bench_5climates")
        rc = run_cmd(
            [
                py,
                "-m",
                "src.evaluation.run_eval",
                "--policies",
                args.policy,
                "--buildings",
                "building_train_1",
                "--steps",
                "8640",
                "--results-dir",
                str(res_dir),
            ]
        )
        if rc != 0:
            return rc
        run_cmd(
            [
                py,
                "-m",
                "src.evaluation.compare_runs",
                str(STARTER_KIT_DIR / res_dir),
            ]
        )
        return run_cmd(
            [
                py,
                "score_leaderboard.py",
                str(res_dir),
                "--policy",
                args.policy,
            ],
            cwd=STARTER_KIT_DIR,
        )

    else:  # full
        res_dir = args.results_dir or Path(f"results/{args.policy}_full")
        rc = run_cmd(
            [
                py,
                "-m",
                "src.evaluation.run_eval",
                "--policies",
                args.policy,
                "--steps",
                "8640",
                "--results-dir",
                str(res_dir),
            ]
        )
        if rc != 0:
            return rc
        run_cmd(
            [
                py,
                "-m",
                "src.evaluation.compare_runs",
                str(STARTER_KIT_DIR / res_dir),
            ]
        )
        return run_cmd(
            [
                py,
                "score_leaderboard.py",
                str(res_dir),
                "--policy",
                args.policy,
                "--expect",
                "30",
            ],
            cwd=STARTER_KIT_DIR,
        )


if __name__ == "__main__":
    raise SystemExit(main())

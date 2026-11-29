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

Pass `--jobs N` (e.g. `--jobs 5`) to evaluate scenarios in parallel across N
worker processes.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.quick_benchmark --mode smoke --policy v4_arctic_heat
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.quick_benchmark --mode 5climates --policy v4_arctic_heat --jobs 5
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.quick_benchmark --mode full --policy v4_arctic_heat --jobs 6
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"
SCENARIOS_DIR = STARTER_KIT_DIR / "smart_buildings" / "training_scenarios"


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


def discover_scenarios(building_filter: str | None = None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for b_dir in sorted(SCENARIOS_DIR.iterdir()):
        if not b_dir.is_dir():
            continue
        if building_filter and b_dir.name != building_filter:
            continue
        for w_dir in sorted(b_dir.iterdir()):
            if w_dir.is_dir() and (w_dir / "config.gin").exists():
                pairs.append((b_dir.name, w_dir.name))
    return pairs


def run_parallel_scenarios(
    py: str,
    policies: list[str],
    pairs: list[tuple[str, str]],
    steps: int,
    res_dir: Path,
    jobs: int,
) -> int:
    print(
        f"\n>>> Evaluating {len(pairs)} scenario(s) across {jobs} parallel worker(s)..."
    )

    def _worker(pair: tuple[str, str]) -> tuple[str, int, str]:
        b_name, w_name = pair
        cmd = [
            py,
            "-m",
            "src.evaluation.run_eval",
            "--policies",
            *policies,
            "--buildings",
            b_name,
            "--weathers",
            w_name,
            "--steps",
            str(steps),
            "--results-dir",
            str(res_dir),
        ]
        proc = subprocess.run(
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True
        )
        return f"{b_name}/{w_name}", proc.returncode, proc.stdout + proc.stderr

    failed = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_worker, p) for p in pairs]
        for fut in as_completed(futures):
            scen, rc, out = fut.result()
            if rc != 0:
                failed += 1
                print(f"[FAIL] {scen} (exit {rc}):\n{out}")
            else:
                reward_lines = [
                    ln.strip()
                    for ln in out.splitlines()
                    if "Total reward:" in ln or "Running " in ln
                ]
                print(f"[DONE] {scen} -> {' | '.join(reward_lines)}")
    return 1 if failed else 0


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
        default="v4_arctic_heat",
        help="Policy key to test (default: v4_arctic_heat)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Custom results directory (relative to starter_kit/)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of parallel scenario processes (default: 1)",
    )
    args = parser.parse_args()

    py = get_python_executable()
    jobs = max(1, int(args.jobs))

    if args.mode == "smoke":
        res_dir = args.results_dir or Path("results/smoke_test")
        pairs = [("building_train_1", "fairbanks_1"), ("building_train_1", "phoenix_5")]
        if jobs > 1:
            rc = run_parallel_scenarios(
                py, [args.policy, "pid_water"], pairs, 288, res_dir, min(jobs, 2)
            )
        else:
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
        res_dir = args.results_dir or Path(f"results/{args.policy}_5climates")
        if jobs > 1:
            pairs = discover_scenarios("building_train_1")
            rc = run_parallel_scenarios(
                py, [args.policy], pairs, 8640, res_dir, min(jobs, len(pairs))
            )
        else:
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
        if jobs > 1:
            pairs = discover_scenarios()
            rc = run_parallel_scenarios(
                py, [args.policy], pairs, 8640, res_dir, min(jobs, len(pairs))
            )
        else:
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

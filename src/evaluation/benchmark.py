"""Parallel multi-stage benchmark runner for NeurIPS 2026 Smart Buildings policies.

Evaluates any subset of policies (``main5`` or ``all`` 16 progressive milestones
``v1 -> v1.1 -> ... -> v4.2 -> v5``) on ``starter_kit`` scenarios using the exact
official leaderboard metric (``LB = |mean(reward)|``, lower is better) plus
weighted ``W_Comfort``, ``W_Energy``, ``W_Carbon`` breakdown and ``ms/step`` latency.

Compact summary tables (``.csv``, ``.json``, ``.md``) are saved to ``results/``
at the repository root.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"
RESULTS_DIR = REPO_ROOT / "results"

MAIN_5: tuple[str, ...] = ("v1", "v2", "v3", "v4", "v5")
ALL_STAGES: tuple[str, ...] = (
    "v1", "v1.1", "v1.2", "v1.3", "v1.4",
    "v2", "v2.1", "v2.2", "v2.3",
    "v3", "v3.1", "v3.2",
    "v4", "v4.1", "v4.2",
    "v5",
)

FIVE_CLIMATES: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"),
    ("building_train_1", "denver_7"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_1", "singapore_8"),
)


def resolve_scenarios(suite: str) -> list[tuple[str, str]]:
    """Resolve named scenario suite into ``(building, weather)`` pairs."""
    key = suite.strip().lower()
    if key == "smoke":
        return [("building_train_1", "fairbanks_1")]
    if key == "5climates":
        return list(FIVE_CLIMATES)
    if key == "full":
        base = STARTER_KIT_DIR / "smart_buildings" / "training_scenarios"
        pairs = sorted(
            (cfg.parts[-3], cfg.parts[-2])
            for cfg in base.glob("building_train_*/*/config.gin")
        )
        if not pairs:
            raise FileNotFoundError(f"No training scenarios found under {base}")
        return pairs
    raise ValueError(f"Unknown suite {suite!r}. Choose from: smoke, 5climates, full")


def resolve_policies(tokens: list[str]) -> list[str]:
    """Expand preset tokens (``all``, ``main5``) or explicit policy tags."""
    out: list[str] = []
    for tok in tokens:
        low = tok.strip().lower()
        if low in ("all", "all16", "all14"):
            out.extend(ALL_STAGES)
        elif low == "main5":
            out.extend(MAIN_5)
        else:
            out.append(low)
    seen: set[str] = set()
    dedup: list[str] = []
    for tag in out:
        if tag not in seen:
            seen.add(tag)
            dedup.append(tag)
    return dedup


def _run_one(args: tuple[str, str, str, int]) -> dict[str, Any]:
    """Worker: evaluate a single (policy, building, weather, steps) rollout."""
    policy_tag, building, weather, num_steps = args

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT_DIR))
    os.chdir(STARTER_KIT_DIR)

    from smart_buildings.evaluate import (
        SimulationTracker,
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )
    from src.policies import get_policy_class

    cfg = Path("smart_buildings/training_scenarios") / building / weather / "config.gin"
    env = load_hybrid_environment(str(cfg))
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    with tempfile.TemporaryDirectory() as tmpdir:
        meta = create_building_meta_data(env, Path(tmpdir))
    action_spec = env.action_spec()

    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs

    policy_cls = get_policy_class(policy_tag)
    policy = policy_cls(meta, action_spec)

    t_pol_ms = 0.0
    steps_done = 0
    for _ in range(num_steps):
        t0 = time.perf_counter()
        raw_act = policy.get_action(obs)
        t_pol_ms += (time.perf_counter() - t0) * 1000.0
        act = validate_action(raw_act, action_spec)
        obs, _, terminated, truncated, _ = tracker.step(act)
        steps_done += 1
        if terminated or truncated:
            break

    rewards = tracker.rewards
    comps = tracker.reward_components
    n = max(len(rewards), 1)
    lb = abs(float(np.sum(rewards)) / n)
    w_comfort = float(tracker.productivity_weight) * (
        sum(float(r.get("normalized_productivity_regret", 0.0)) for r in comps) / max(len(comps), 1)
    )
    w_energy = float(tracker.energy_weight) * (
        sum(float(r.get("normalized_energy_cost", 0.0)) for r in comps) / max(len(comps), 1)
    )
    w_carbon = float(tracker.carbon_weight) * (
        sum(float(r.get("normalized_carbon_emission", 0.0)) for r in comps) / max(len(comps), 1)
    )

    return {
        "policy": policy_tag,
        "class_name": policy_cls.__name__,
        "scenario": f"{building}/{weather}",
        "weather": weather,
        "steps": steps_done,
        "lb": lb,
        "w_comfort": w_comfort,
        "w_energy": w_energy,
        "w_carbon": w_carbon,
        "avg_ms": t_pol_ms / max(steps_done, 1),
    }


def _aggregate(
    policies: list[str],
    scenarios: list[tuple[str, str]],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    for r in rows:
        by_pol[r["policy"]].append(r)

    summary: list[dict[str, Any]] = []
    v1_lb: float | None = None
    for p in policies:
        recs = by_pol[p]
        mean_lb = float(np.mean([r["lb"] for r in recs]))
        if v1_lb is None:
            v1_lb = mean_lb
        entry: dict[str, Any] = {
            "policy": p,
            "class_name": recs[0]["class_name"] if recs else "",
            "n_scenarios": len(recs),
            "steps": recs[0]["steps"] if recs else 0,
            "mean_lb": mean_lb,
            "vs_first_pct": (mean_lb - v1_lb) / max(v1_lb, 1e-12) * 100.0,
            "w_comfort": float(np.mean([r["w_comfort"] for r in recs])),
            "w_energy": float(np.mean([r["w_energy"] for r in recs])),
            "w_carbon": float(np.mean([r["w_carbon"] for r in recs])),
            "avg_ms": float(np.mean([r["avg_ms"] for r in recs])),
        }
        for _, w in scenarios:
            match = [r["lb"] for r in recs if r["weather"] == w]
            entry[f"lb_{w}"] = float(np.mean(match)) if match else float("nan")
        summary.append(entry)
    return summary


def _format_markdown(
    suite: str,
    steps: int,
    scenarios: list[tuple[str, str]],
    summary: list[dict[str, Any]],
    elapsed_s: float,
) -> str:
    weathers = [w for _, w in scenarios]
    show_per_climate = len(weathers) <= 6

    cols = ["Policy", "Mean LB (↓)", "vs First", "Comfort", "Energy", "Carbon", "ms/step"]
    if show_per_climate:
        cols.extend(weathers)

    lines = [
        f"# Benchmark Results — `{suite}` ({len(scenarios)} scenarios × {steps} steps, wall={elapsed_s:.1f}s)",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |",
    ]
    for s in summary:
        row = [
            f"`{s['policy']}`",
            f"**{s['mean_lb']:.5f}**",
            f"{s['vs_first_pct']:+.2f}%",
            f"{s['w_comfort']:.5f}",
            f"{s['w_energy']:.5f}",
            f"{s['w_carbon']:.5f}",
            f"{s['avg_ms']:.2f}",
        ]
        if show_per_climate:
            row.extend(f"{s[f'lb_{w}']:.5f}" for w in weathers)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def run_benchmark(
    policies: list[str],
    suite: str = "5climates",
    steps: int = 2016,
    workers: int | None = None,
    out_dir: Path = RESULTS_DIR,
) -> tuple[list[dict[str, Any]], str]:
    """Run all (policy, scenario) jobs in parallel and persist CSV/JSON/MD outputs."""
    scenarios = resolve_scenarios(suite)
    jobs = [(p, b, w, steps) for p in policies for (b, w) in scenarios]
    max_workers = workers or min(os.cpu_count() or 4, 8, len(jobs))

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if max_workers <= 1:
        for job in jobs:
            rows.append(_run_one(job))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_one, job) for job in jobs]
            for fut in as_completed(futures):
                rows.append(fut.result())
    elapsed_s = time.perf_counter() - t0

    summary = _aggregate(policies, scenarios, rows)
    md_text = _format_markdown(suite, steps, scenarios, summary, elapsed_s)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"benchmark_{suite}_{steps}"

    csv_path = out_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    json_path = out_dir / f"{stem}.json"
    json_path.write_text(
        json.dumps(
            {
                "suite": suite,
                "steps": steps,
                "elapsed_seconds": round(elapsed_s, 2),
                "scenarios": [f"{b}/{w}" for b, w in scenarios],
                "summary": summary,
                "per_scenario": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_path = out_dir / f"{stem}.md"
    md_path.write_text(md_text, encoding="utf-8")
    return summary, md_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["all"],
        help="Policy tags or presets: 'all' (16 stages), 'main5', or explicit list e.g. v1 v2 v5",
    )
    parser.add_argument(
        "--suite",
        default="5climates",
        choices=["smoke", "5climates", "full"],
        help="Scenario suite (default: 5climates)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2016,
        help="Steps per scenario (288=1d, 2016=7d, 8640=30d; default: 2016)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes (default: min(cpu_count, 8))",
    )
    args = parser.parse_args(argv)

    policies = resolve_policies(args.policies)
    _, md_text = run_benchmark(
        policies=policies,
        suite=args.suite,
        steps=args.steps,
        workers=args.workers,
    )
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

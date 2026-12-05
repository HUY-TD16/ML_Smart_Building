#!/usr/bin/env python3
"""Parallel Antithetic OpenAI-ES Trainer for Method 3 (Heterogeneous GNN Residual RL).

Trains strictly on `train_buildings` (from phase1/validation_split.yaml), NEVER
touching val_buildings (building_train_7, building_train_8) or unseen minneapolis.
Directly optimizes the exact simulator multi-objective return across diverse climates
(Hot, Cold, Mild) using rank-centered antithetic Evolution Strategies.

Saves trained weights to `methods/method3_graph_residual_rl/weights.npz` and
training metrics to `methods/method3_graph_residual_rl/train_log.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
COMP_ROOT = WORKSPACE_ROOT / "neurips-2026-smart-buildings"
for p in (str(WORKSPACE_ROOT), str(COMP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from methods.method3_graph_residual_rl.policy import (
    DEFAULT_WEIGHTS_PATH,
    GraphResidualRLPolicy,
    TOTAL_PARAMS,
    init_zero_residual_params,
)


def _eval_one_pair(args: tuple) -> tuple[int, str, float]:
    """Worker: evaluate one (candidate_idx, scenario) pair and return (idx, scenario, mean_loss)."""
    import gc
    cand_idx, theta, rel, num_steps = args
    os.chdir(COMP_ROOT)
    from smart_buildings import evaluate as ev

    sdir = COMP_ROOT / "smart_buildings" / "training_scenarios" / rel
    env = ev.load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, sdir)
    spec = env.action_spec()

    obs, _ = env.reset()
    pol = GraphResidualRLPolicy(meta, spec, theta=theta)

    ep_rew = 0.0
    steps_run = 0
    for _ in range(num_steps):
        act = pol.get_action(obs)
        obs, rew, term, trunc, _ = env.step(act)
        ep_rew += float(rew)
        steps_run += 1
        if term or trunc:
            break
    loss = -ep_rew / max(steps_run, 1)
    del pol, env, meta
    gc.collect()
    return cand_idx, rel, loss


def _eval_batch_parallel(
    pool: ProcessPoolExecutor,
    thetas: list[np.ndarray],
    scenarios: list[str],
    num_steps: int,
) -> np.ndarray:
    """Evaluate all (candidate, scenario) pairs in parallel and return fitness (-mean_lb) per candidate."""
    jobs = [
        (i, thetas[i], rel, num_steps)
        for i in range(len(thetas))
        for rel in scenarios
    ]
    per_cand: list[list[float]] = [[] for _ in range(len(thetas))]
    for cand_idx, _rel, loss in pool.map(_eval_one_pair, jobs):
        per_cand[cand_idx].append(loss)
    return np.array([-float(np.mean(losses)) for losses in per_cand], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-scenarios",
        nargs="+",
        default=[
            "building_train_1/phoenix_5",
            "building_train_1/fairbanks_1",
            "building_train_1/atlanta_2",
        ],
        help="Training scenarios (MUST belong to train_buildings only!)",
    )
    parser.add_argument("--steps", type=int, default=576, help="Steps per rollout (576 = 2 days)")
    parser.add_argument("--generations", type=int, default=8, help="Number of ES generations")
    parser.add_argument("--half-pop", type=int, default=5, help="Antithetic pairs per gen (pop = 2*half_pop)")
    parser.add_argument("--sigma", type=float, default=0.08, help="ES exploration std")
    parser.add_argument("--lr", type=float, default=0.04, help="Adam/ES learning rate")
    parser.add_argument("--l2", type=float, default=1e-4, help="L2 weight decay for generalization")
    parser.add_argument("--workers", type=int, default=10, help="Parallel CPU workers")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Safety guard: enforce strict zero-leakage validation split
    for s in args.train_scenarios:
        if any(bad in s for bad in ("building_train_7", "building_train_8", "minneapolis")):
            raise ValueError(f"DATA LEAKAGE BLOCKED: {s} is in held-out validation split!")

    rng = np.random.default_rng(args.seed)
    theta = init_zero_residual_params(seed=args.seed)
    best_theta = theta.copy()

    # Adam state for stable ES updates
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    t0_all = time.perf_counter()
    print(f"=== Training Method 3 (Heterogeneous GNN Residual RL, {TOTAL_PARAMS} params) ===")
    print(f"Train scenarios: {args.train_scenarios} | steps={args.steps} | gens={args.generations} | pop={2*args.half_pop}")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Evaluate step-0 base (zero residual)
        base_fit = float(_eval_batch_parallel(pool, [theta], args.train_scenarios, args.steps)[0])
        best_fit = base_fit
        print(f"Gen 00 (base G36 init) | train_LB={-base_fit:.5f}", flush=True)

        history = [{"gen": 0, "center_lb": round(-base_fit, 6), "best_lb": round(-best_fit, 6), "elapsed_s": 0.0}]

        for gen in range(1, args.generations + 1):
            t_gen = time.perf_counter()
            # Antithetic perturbations (reduces gradient variance dramatically!)
            eps_half = rng.normal(0.0, 1.0, size=(args.half_pop, TOTAL_PARAMS))
            eps_all = np.vstack([eps_half, -eps_half])

            sigma_g = args.sigma * (0.92 ** (gen - 1))
            cand_thetas = [theta + sigma_g * eps_all[i] for i in range(len(eps_all))]
            fits = _eval_batch_parallel(pool, cand_thetas, args.train_scenarios, args.steps)

            idx_max = int(np.argmax(fits))
            if fits[idx_max] > best_fit:
                best_fit = float(fits[idx_max])
                best_theta = cand_thetas[idx_max].copy()

            # Centered rank transformation (OpenAI-ES standard)
            ranks = np.argsort(np.argsort(fits)).astype(np.float64)
            shaped = ranks / max(len(fits) - 1, 1) - 0.5
            grad = (eps_all.T @ shaped) / (len(fits) * sigma_g) - args.l2 * theta

            # Adam ascent step
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad ** 2)
            m_hat = m / (1.0 - beta1 ** gen)
            v_hat = v / (1.0 - beta2 ** gen)
            theta = theta + args.lr * m_hat / (np.sqrt(v_hat) + eps_adam)

            center_fit = float(_eval_batch_parallel(pool, [theta], args.train_scenarios, args.steps)[0])
            if center_fit > best_fit:
                best_fit = float(center_fit)
                best_theta = theta.copy()

            dt_g = time.perf_counter() - t_gen
            print(
                f"Gen {gen:02d} | center_LB={-center_fit:.5f} | pop_mean_LB={-np.mean(fits):.5f} | "
                f"best_LB={-best_fit:.5f} | {dt_g:.1f}s",
                flush=True,
            )
            history.append({
                "gen": gen,
                "center_lb": round(-center_fit, 6),
                "pop_mean_lb": round(-float(np.mean(fits)), 6),
                "best_lb": round(-best_fit, 6),
                "elapsed_s": round(time.perf_counter() - t0_all, 1),
            })

    # Save best weights
    np.savez(
        DEFAULT_WEIGHTS_PATH,
        theta=best_theta,
        train_scenarios=np.array(args.train_scenarios),
        best_train_lb=np.array([-best_fit]),
    )
    log_path = DEFAULT_WEIGHTS_PATH.parent / "train_log.json"
    with open(log_path, "w") as f:
        json.dump(
            {
                "train_scenarios": args.train_scenarios,
                "steps": args.steps,
                "generations": args.generations,
                "pop_size": 2 * args.half_pop,
                "total_params": TOTAL_PARAMS,
                "base_train_lb": round(-base_fit, 6),
                "best_train_lb": round(-best_fit, 6),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"\nSaved trained GNN weights to {DEFAULT_WEIGHTS_PATH} (best train LB: {-best_fit:.5f} vs base {-base_fit:.5f})")


if __name__ == "__main__":
    main()

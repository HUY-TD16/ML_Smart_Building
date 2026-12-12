"""Offline compliance, AST equivalence, and runtime verification for Kaggle submissions.

Checks all 5 progressive submission notebooks in ``notebooks/submissions/``:
1. Syntax & Kaggle wrapper presence (``SubmissionPolicy`` / ``TransferPolicy`` + ``SmartBuildingsInferenceServer``).
2. Offline / pure-NumPy compliance (no network/shell/heavy-ML imports; ``scipy`` only in ``try/except``).
3. Exact AST equivalence between each notebook's policy class + helpers and its counterpart in ``src/policies/``.
4. Runtime simulation against ``starter_kit`` (action shape, dtype, finiteness, spec bounds, and ms/step latency).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter_kit"

ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset({
    "__future__",
    "collections",
    "dataclasses",
    "functools",
    "itertools",
    "math",
    "pathlib",
    "re",
    "sys",
    "typing",
    "warnings",
})
ALLOWED_CORE_MODULES: frozenset[str] = ALLOWED_STDLIB_MODULES | frozenset({
    "numpy",
    "kaggle_evaluation",
})
ALLOWED_OPTIONAL_MODULES: frozenset[str] = frozenset({"scipy"})
FORBIDDEN_MODULES: frozenset[str] = frozenset({
    "http",
    "lightgbm",
    "pip",
    "requests",
    "sklearn",
    "socket",
    "subprocess",
    "tensorflow",
    "torch",
    "urllib",
    "xgboost",
})


@dataclass(frozen=True)
class SubmissionSpec:
    tag: str
    notebook_rel: str
    policy_rel: str
    nb_class: str
    py_class: str


SUBMISSION_SPECS: tuple[SubmissionSpec, ...] = (
    SubmissionSpec(
        tag="01",
        notebook_rel="notebooks/submissions/01_physics_heat_balance.ipynb",
        policy_rel="src/policies/v1_physics_heat_balance.py",
        nb_class="V7ProHeatBalancePolicy",
        py_class="V1PhysicsHeatBalancePolicy",
    ),
    SubmissionSpec(
        tag="02",
        notebook_rel="notebooks/submissions/02_adaptive_physics_online_arx.ipynb",
        policy_rel="src/policies/v2_adaptive_physics_online_arx.py",
        nb_class="V9ChampionPolicy",
        py_class="V2AdaptivePhysicsOnlineARXPolicy",
    ),
    SubmissionSpec(
        tag="03",
        notebook_rel="notebooks/submissions/03_nightly_batch_ml_conformal.ipynb",
        policy_rel="src/policies/v3_nightly_batch_ml_conformal.py",
        nb_class="V11MLChampionPolicy",
        py_class="V3NightlyBatchMLConformalPolicy",
    ),
    SubmissionSpec(
        tag="04",
        notebook_rel="notebooks/submissions/04_matched_filter_occ_slab_eod.ipynb",
        policy_rel="src/policies/v4_matched_filter_occ_slab_eod.py",
        nb_class="V13ChampionPolicy",
        py_class="V4MatchedFilterOccSlabEODPolicy",
    ),
    SubmissionSpec(
        tag="05",
        notebook_rel="notebooks/submissions/05_final_dual_observer_safety.ipynb",
        policy_rel="src/policies/v5_final_dual_observer_safety.py",
        nb_class="V15ChampionPolicy",
        py_class="V5FinalDualObserverSafetyPolicy",
    ),
)


@dataclass
class VerificationResult:
    spec: SubmissionSpec
    syntax_ok: bool
    offline_ok: bool
    ast_match: bool
    runtime_ok: bool | None
    avg_ms: float | None
    p95_ms: float | None
    errors: list[str]

    @property
    def passed(self) -> bool:
        rt = True if self.runtime_ok is None else self.runtime_ok
        return self.syntax_ok and self.offline_ok and self.ast_match and rt


def load_notebook_code(notebook_path: Path) -> str:
    """Extract concatenated Python code cells from a Jupyter notebook."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell.get("source", []))
        for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    if not code_cells:
        raise ValueError(f"No code cells found in {notebook_path}")
    return "\n\n".join(code_cells)


def check_syntax_and_wrapper(code: str) -> tuple[bool, list[str]]:
    """Verify valid AST and Kaggle inference-server Policy wrapper invocation."""
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    wrapper_names = {"SubmissionPolicy", "TransferPolicy"}
    has_wrapper = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in wrapper_names:
            for base in node.bases:
                base_src = ast.unparse(base)
                if "Policy" in base_src:
                    has_wrapper = True
    if not has_wrapper:
        errors.append("Missing Kaggle wrapper class (SubmissionPolicy/TransferPolicy inheriting Policy)")

    has_server_run = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run":
            recv = ast.unparse(node.func.value)
            if "SmartBuildingsInferenceServer" in recv:
                has_server_run = True
                break
    if not has_server_run:
        errors.append("Missing SmartBuildingsInferenceServer(...).run(...) entrypoint")

    return len(errors) == 0, errors


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Collect AST node ids of module/class/function docstring literals."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    ids.add(id(first.value))
    return ids


def check_offline_compliance(code: str) -> tuple[bool, list[str]]:
    """Verify pure-NumPy/stdlib offline compliance and no external URLs in code literals."""
    errors: list[str] = []
    tree = ast.parse(code)

    def _visit(node: ast.AST, in_try: bool) -> None:
        if isinstance(node, ast.Try):
            for child in node.body:
                _visit(child, True)
            for handler in node.handlers:
                for child in handler.body:
                    _visit(child, in_try)
            for child in node.orelse + node.finalbody:
                _visit(child, in_try)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                _check_mod(top, in_try, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                _check_mod(top, in_try, node.lineno)

        for child in ast.iter_child_nodes(node):
            _visit(child, in_try)

    def _check_mod(top: str, in_try: bool, lineno: int) -> None:
        if top in FORBIDDEN_MODULES:
            errors.append(f"Forbidden import '{top}' at line {lineno}")
        elif top in ALLOWED_CORE_MODULES:
            return
        elif top in ALLOWED_OPTIONAL_MODULES:
            if not in_try:
                errors.append(f"Optional module '{top}' at line {lineno} must be inside try/except")
        else:
            errors.append(f"Disallowed import '{top}' at line {lineno}")

    _visit(tree, False)

    doc_ids = _docstring_node_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            low = node.value.lower()
            if "http://" in low or "https://" in low:
                errors.append(f"External URL literal found at line {node.lineno}: {node.value!r}")

    return len(errors) == 0, errors


def check_ast_equivalence(
    nb_code: str,
    policy_path: Path,
    nb_class: str,
    py_class: str,
) -> tuple[bool, list[str]]:
    """Compare AST of main policy class body and helper functions against src/policies."""
    errors: list[str] = []
    py_code = policy_path.read_text(encoding="utf-8")

    t_nb = ast.parse(nb_code)
    t_py = ast.parse(py_code)

    c_nb = next((n for n in t_nb.body if isinstance(n, ast.ClassDef) and n.name == nb_class), None)
    c_py = next((n for n in t_py.body if isinstance(n, ast.ClassDef) and n.name == py_class), None)
    if c_nb is None:
        return False, [f"Class {nb_class!r} not found in notebook"]
    if c_py is None:
        return False, [f"Class {py_class!r} not found in {policy_path}"]

    if [ast.dump(x) for x in c_nb.body] != [ast.dump(x) for x in c_py.body]:
        errors.append(f"Class body AST mismatch between {nb_class} and {py_class}")

    for fn_name in ("_natural", "_compute_elec_weight"):
        f_nb = next((n for n in t_nb.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        f_py = next((n for n in t_py.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        if f_nb is None or f_py is None or ast.dump(f_nb) != ast.dump(f_py):
            errors.append(f"Helper function {fn_name!r} AST mismatch")

    return len(errors) == 0, errors


def _capture_notebook_wrapper(nb_code: str) -> type:
    """Execute notebook code with a mock kaggle_evaluation server to capture its wrapper Policy."""
    captured: list[type] = []

    class _BasePolicy:
        def __init__(self, building_meta_data: dict[str, Any], action_spec: Any) -> None:
            pass

    class _MockServer:
        def __init__(self, policy_cls: type) -> None:
            captured.append(policy_cls)

        def run(self, *args: Any, **kwargs: Any) -> None:
            return None

    pkg = types.ModuleType("kaggle_evaluation")
    srv = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")
    srv.Policy = _BasePolicy
    srv.SmartBuildingsInferenceServer = _MockServer
    pkg.smart_buildings_inference_server = srv

    saved_pkg = sys.modules.get("kaggle_evaluation")
    saved_srv = sys.modules.get("kaggle_evaluation.smart_buildings_inference_server")
    saved_path = list(sys.path)
    sys.modules["kaggle_evaluation"] = pkg
    sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = srv
    try:
        ns: dict[str, Any] = {"__name__": "__main__"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(nb_code, "<submission_notebook>", "exec"), ns)
    finally:
        sys.path[:] = saved_path
        if saved_pkg is None:
            sys.modules.pop("kaggle_evaluation", None)
        else:
            sys.modules["kaggle_evaluation"] = saved_pkg
        if saved_srv is None:
            sys.modules.pop("kaggle_evaluation.smart_buildings_inference_server", None)
        else:
            sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = saved_srv

    if not captured:
        raise RuntimeError("SmartBuildingsInferenceServer was never instantiated by notebook code")
    return captured[-1]


def check_runtime_and_speed(
    nb_code: str,
    env: Any,
    meta: dict[str, Any],
    action_spec: dict[str, Any],
    steps: int,
    max_ms: float,
) -> tuple[bool, float, float, list[str]]:
    """Run captured notebook Policy on starter_kit environment and validate outputs & latency."""
    errors: list[str] = []
    wrapper_cls = _capture_notebook_wrapper(nb_code)

    obs, _ = env.reset()
    with contextlib.redirect_stdout(io.StringIO()):
        policy = wrapper_cls(meta, action_spec)

    cont_spec = action_spec["continuous_action"]
    disc_spec = action_spec["discrete_action"]
    latencies_ms: list[float] = []

    for step in range(steps):
        t0 = time.perf_counter()
        act = policy.get_action(obs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        ca = act.get("continuous_action")
        da = act.get("discrete_action")
        if ca is None or da is None:
            errors.append(f"Step {step}: missing continuous_action or discrete_action")
            break
        if ca.shape != cont_spec.shape or ca.dtype != np.float32:
            errors.append(f"Step {step}: invalid continuous_action shape={ca.shape}, dtype={ca.dtype}")
            break
        if da.shape != disc_spec.shape or da.dtype != np.int32:
            errors.append(f"Step {step}: invalid discrete_action shape={da.shape}, dtype={da.dtype}")
            break
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            errors.append(f"Step {step}: non-finite action values")
            break
        if np.any(ca < cont_spec.low - 1e-6) or np.any(ca > cont_spec.high + 1e-6):
            errors.append(f"Step {step}: continuous_action out of spec bounds")
            break
        if np.any(da < disc_spec.low) or np.any(da > disc_spec.high):
            errors.append(f"Step {step}: discrete_action out of spec bounds")
            break

        obs, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            break

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else float("nan")
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else float("nan")
    if not errors and avg_ms > max_ms:
        errors.append(f"Mean latency {avg_ms:.2f} ms/step exceeds limit {max_ms:.2f} ms/step")

    return len(errors) == 0, avg_ms, p95_ms, errors


def _load_starter_kit_env(building: str, weather: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load starter_kit hybrid environment and building metadata safely."""
    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT_DIR))
    prev_cwd = Path.cwd()
    os.chdir(STARTER_KIT_DIR)
    try:
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        cfg = Path("smart_buildings/training_scenarios") / building / weather / "config.gin"
        if not cfg.exists():
            raise FileNotFoundError(f"Scenario config not found: {STARTER_KIT_DIR / cfg}")
        env = load_hybrid_environment(str(cfg))
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = create_building_meta_data(env, Path(tmpdir))
        spec = env.action_spec()
        return env, meta, spec
    finally:
        os.chdir(prev_cwd)


def verify_notebook(
    spec: SubmissionSpec,
    *,
    root: Path = REPO_ROOT,
    env: Any = None,
    meta: dict[str, Any] | None = None,
    action_spec: dict[str, Any] | None = None,
    steps: int = 24,
    max_ms: float = 3.5,
) -> VerificationResult:
    """Run all static and optional runtime verification checks for a single submission notebook."""
    nb_path = root / spec.notebook_rel
    py_path = root / spec.policy_rel
    errors: list[str] = []

    nb_code = load_notebook_code(nb_path)
    syntax_ok, syn_errs = check_syntax_and_wrapper(nb_code)
    errors.extend(syn_errs)

    offline_ok, off_errs = (check_offline_compliance(nb_code) if syntax_ok else (False, []))
    errors.extend(off_errs)

    ast_match, ast_errs = (
        check_ast_equivalence(nb_code, py_path, spec.nb_class, spec.py_class) if syntax_ok else (False, [])
    )
    errors.extend(ast_errs)

    runtime_ok: bool | None = None
    avg_ms: float | None = None
    p95_ms: float | None = None
    if env is not None and meta is not None and action_spec is not None and syntax_ok:
        runtime_ok, avg_ms, p95_ms, rt_errs = check_runtime_and_speed(
            nb_code, env, meta, action_spec, steps=steps, max_ms=max_ms,
        )
        errors.extend(rt_errs)

    return VerificationResult(
        spec=spec,
        syntax_ok=syntax_ok,
        offline_ok=offline_ok,
        ast_match=ast_match,
        runtime_ok=runtime_ok,
        avg_ms=avg_ms,
        p95_ms=p95_ms,
        errors=errors,
    )


def verify_all(
    *,
    only: str | None = None,
    skip_runtime: bool = False,
    building: str = "building_train_1",
    weather: str = "fairbanks_1",
    steps: int = 24,
    max_ms: float = 3.5,
) -> list[VerificationResult]:
    """Verify all matching submission notebooks and return structured results."""
    specs = [
        s for s in SUBMISSION_SPECS
        if not only or only.lower() in s.tag.lower() or only.lower() in s.notebook_rel.lower()
    ]
    if not specs:
        raise ValueError(f"No submission notebooks matched filter {only!r}")

    env = meta = action_spec = None
    if not skip_runtime:
        env, meta, action_spec = _load_starter_kit_env(building, weather)

    results: list[VerificationResult] = []
    for spec in specs:
        results.append(
            verify_notebook(
                spec,
                env=env,
                meta=meta,
                action_spec=action_spec,
                steps=steps,
                max_ms=max_ms,
            )
        )
    return results


def _format_table(results: list[VerificationResult]) -> str:
    header = (
        f"{'Notebook':<40} | {'Syntax':<6} | {'Offline':<7} | {'AST':<5} | "
        f"{'Avg(ms)':>7} | {'P95(ms)':>7} | {'Status':<6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        nb_name = Path(r.spec.notebook_rel).name
        syn = "OK" if r.syntax_ok else "FAIL"
        off = "OK" if r.offline_ok else "FAIL"
        ast_s = "MATCH" if r.ast_match else "DIFF"
        avg_s = f"{r.avg_ms:7.2f}" if r.avg_ms is not None else "    n/a"
        p95_s = f"{r.p95_ms:7.2f}" if r.p95_ms is not None else "    n/a"
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"{nb_name:<40} | {syn:<6} | {off:<7} | {ast_s:<5} | {avg_s} | {p95_s} | {status:<6}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24, help="Simulation steps per notebook (default: 24)")
    parser.add_argument("--max-ms", type=float, default=3.5, help="Max allowed mean latency in ms/step (default: 3.5)")
    parser.add_argument("--building", default="building_train_1", help="Starter-kit building name")
    parser.add_argument("--weather", default="fairbanks_1", help="Starter-kit weather strip")
    parser.add_argument("--only", default=None, help="Filter substring for notebook tag/filename (e.g. 05)")
    parser.add_argument("--skip-runtime", action="store_true", help="Run static syntax/offline/AST checks only")
    args = parser.parse_args(argv)

    results = verify_all(
        only=args.only,
        skip_runtime=args.skip_runtime,
        building=args.building,
        weather=args.weather,
        steps=args.steps,
        max_ms=args.max_ms,
    )
    print(_format_table(results))

    failed = [r for r in results if not r.passed]
    if failed:
        print("\nFailures:")
        for r in failed:
            for err in r.errors:
                print(f"  - [{Path(r.spec.notebook_rel).name}] {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

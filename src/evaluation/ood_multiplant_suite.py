#!/usr/bin/env python3
"""Phase P0 — Multi-Plant & Multi-Construction OOD Benchmark Suite.

Generates and evaluates a diverse 12-scenario unseen OOD suite covering hidden
competition generalization axes absent from the 6 shipped training buildings:

  Slice A (4 scenarios): AirSourceHeatPump (ASHP) heat source (zero tank,
      electric heating billed via COP(OAT), 180 kW capacity ceiling).
  Slice B (4 scenarios): Construction extremes (`curtain_wall` 350 kg/m3 vs
      `heavy_masonry` 2400 kg/m3 — 7x facade heat-capacity variance).
  Slice C (4 scenarios): Tight plant caps & equipment shifts (saturated
      `ahu.max_air_flow_rate = 10.0 m3/s`, `max_recirculation = 0.85`,
      and high-swing diurnal cooling/heating).

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.ood_multiplant_suite --generate
    starter_kit\\.venv\\Scripts\\python.exe -m src.evaluation.ood_multiplant_suite --eval --policies exact_v13,ml_v6_strict_dominance --steps 864 --jobs 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gc
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT = REPO_ROOT / "starter_kit"
WEATHER_DIR = STARTER_KIT / "smart_buildings" / "weather"
SUITE_DIR = REPO_ROOT / "data" / "ood_multiplant_suite"

for _p in (str(REPO_ROOT), str(STARTER_KIT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@dataclass(frozen=True)
class OODScenarioSpec:
    """Declarative specification for one unseen Multi-Plant OOD scenario."""

    name: str
    slice_name: str
    seed: int
    weather_preset: str
    construction: str
    shape: str
    num_floors: int
    width: int
    height: int
    min_room_size: int
    max_room_size: int
    occupants_per_zone: int
    heat_source: str = "boiler"  # "boiler" or "ashp"
    ashp_max_capacity_w: float = 180000.0
    ashp_nominal_cop: float = 3.2
    ahu_max_air_flow_rate: float | None = None
    max_recirculation: float = 0.70
    composite_coverage: float = 0.65
    notes: str = ""


OOD_SPECS: list[OODScenarioSpec] = [
    # ------------------------------------------------------------------
    # Slice A — AirSourceHeatPump (ASHP): Zero-Tank + COP(OAT) + 180 kW Cap
    # ------------------------------------------------------------------
    OODScenarioSpec(
        name="ood_ashp_fairbanks",
        slice_name="A_ASHP",
        seed=701,
        weather_preset="fairbanks_1",
        construction="medium_concrete",
        shape="h_shape",
        num_floors=2,
        width=320,
        height=180,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="ashp",
        ashp_max_capacity_w=180000.0,
        ashp_nominal_cop=3.2,
        notes="Sub-arctic ASHP (-42C -> COP=1.0, 180kW cap saturation)",
    ),
    OODScenarioSpec(
        name="ood_ashp_minneapolis",
        slice_name="A_ASHP",
        seed=702,
        weather_preset="minneapolis_1",
        construction="light_steel_frame",
        shape="u_shape",
        num_floors=2,
        width=310,
        height=175,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="ashp",
        ashp_max_capacity_w=180000.0,
        ashp_nominal_cop=3.2,
        notes="Cold continental ASHP + light steel frame",
    ),
    OODScenarioSpec(
        name="ood_ashp_denver",
        slice_name="A_ASHP",
        seed=703,
        weather_preset="denver_2",
        construction="curtain_wall",
        shape="rectangle",
        num_floors=2,
        width=260,
        height=160,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=3,
        heat_source="ashp",
        ashp_max_capacity_w=180000.0,
        ashp_nominal_cop=3.2,
        notes="Diurnal cold-sunny ASHP + leaky curtain_wall (3 occ/zone)",
    ),
    OODScenarioSpec(
        name="ood_ashp_atlanta",
        slice_name="A_ASHP",
        seed=704,
        weather_preset="atlanta_2",
        construction="heavy_masonry",
        shape="t_shape",
        num_floors=2,
        width=310,
        height=180,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="ashp",
        ashp_max_capacity_w=180000.0,
        ashp_nominal_cop=3.2,
        notes="Shoulder mild ASHP (COP ~3.5-4.0) + heavy masonry",
    ),
    # ------------------------------------------------------------------
    # Slice B — Construction Extremes (7x Envelope Density, 4x Slab Mass)
    # ------------------------------------------------------------------
    OODScenarioSpec(
        name="ood_curtain_fairbanks",
        slice_name="B_CONSTRUCTION",
        seed=705,
        weather_preset="fairbanks_8",
        construction="curtain_wall",
        shape="composite",
        num_floors=2,
        width=320,
        height=180,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="boiler",
        composite_coverage=0.72,
        notes="Ultra-leaky massless curtain_wall in sub-arctic",
    ),
    OODScenarioSpec(
        name="ood_curtain_phoenix",
        slice_name="B_CONSTRUCTION",
        seed=706,
        weather_preset="phoenix_5",
        construction="curtain_wall",
        shape="rectangle",
        num_floors=2,
        width=260,
        height=165,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=3,
        heat_source="boiler",
        notes="Ultra-leaky curtain_wall in 45C desert + diurnal mornings",
    ),
    OODScenarioSpec(
        name="ood_masonry_minneapolis",
        slice_name="B_CONSTRUCTION",
        seed=707,
        weather_preset="minneapolis_4",
        construction="heavy_masonry",
        shape="rectangle",
        num_floors=3,
        width=240,
        height=155,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="boiler",
        notes="3-floor heavy_masonry (2400 kg/m3 facade, 40 kg/m3 slab)",
    ),
    OODScenarioSpec(
        name="ood_masonry_phoenix",
        slice_name="B_CONSTRUCTION",
        seed=708,
        weather_preset="phoenix_4",
        construction="heavy_masonry",
        shape="h_shape",
        num_floors=2,
        width=310,
        height=175,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="boiler",
        notes="Heavy masonry thermal battery in diurnal desert",
    ),
    # ------------------------------------------------------------------
    # Slice C — Tight Flow-Caps, High-Recirc OOD & High-Swing Diurnal
    # ------------------------------------------------------------------
    OODScenarioSpec(
        name="ood_flowcap_phoenix",
        slice_name="C_PLANT_SHIFT",
        seed=709,
        weather_preset="phoenix_5",
        construction="light_steel_frame",
        shape="u_shape",
        num_floors=2,
        width=310,
        height=175,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=3,
        heat_source="boiler",
        ahu_max_air_flow_rate=10.0,
        notes="Tight AHU cap (10 m3/s vs 20 m3/s default) in hot Phoenix",
    ),
    OODScenarioSpec(
        name="ood_flowcap_singapore",
        slice_name="C_PLANT_SHIFT",
        seed=710,
        weather_preset="singapore_8",
        construction="curtain_wall",
        shape="rectangle",
        num_floors=2,
        width=260,
        height=165,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=3,
        heat_source="boiler",
        ahu_max_air_flow_rate=10.0,
        notes="Tight AHU cap (10 m3/s) + curtain_wall in tropical Singapore",
    ),
    OODScenarioSpec(
        name="ood_recirc85_fairbanks",
        slice_name="C_PLANT_SHIFT",
        seed=711,
        weather_preset="fairbanks_2",
        construction="light_steel_frame",
        shape="t_shape",
        num_floors=2,
        width=310,
        height=180,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="boiler",
        max_recirculation=0.85,
        notes="OOD higher ventilation cap (max_recirculation=0.85 vs 0.70)",
    ),
    OODScenarioSpec(
        name="ood_diurnal_atlanta",
        slice_name="C_PLANT_SHIFT",
        seed=712,
        weather_preset="atlanta_5",
        construction="medium_concrete",
        shape="rectangle",
        num_floors=2,
        width=260,
        height=165,
        min_room_size=32,
        max_room_size=48,
        occupants_per_zone=2,
        heat_source="boiler",
        notes="High diurnal swing (cool mornings + hot afternoons) for Free-Econ MPC",
    ),
]


def _load_weather_preset(preset_name: str) -> dict[str, Any]:
    path = WEATHER_DIR / f"{preset_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Weather preset not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _patch_gin_for_spec(gin_path: Path, spec: OODScenarioSpec) -> None:
    """Applies clean, simulator-native gin patches for ASHP, recirc cap, and POSIX paths."""
    text = gin_path.read_text(encoding="utf-8")

    # 1. Normalize Windows backslashes in floor_plan/zone_map/weather paths so gin never escapes \f or \t.
    def _fix_path(match: re.Match[str]) -> str:
        prefix, raw_p, suffix = match.group(1), match.group(2), match.group(3)
        return f'{prefix}{raw_p.replace(chr(92), "/")}{suffix}'

    text = re.sub(
        r'((?:floor_plan_filepath|zone_map_filepath)\s*=\s*")([^"]+)(")',
        _fix_path,
        text,
    )
    text = re.sub(
        r"(weather_csv_path\s*=\s*')([^']+)(')",
        _fix_path,
        text,
    )

    # 2. Custom max_recirculation override if different from default 0.70.
    if abs(spec.max_recirculation - 0.70) > 1e-6:
        new_text, n_sub = re.subn(
            r"max_recirculation\s*=\s*0\.7\b",
            f"max_recirculation = {spec.max_recirculation:.2f}",
            text,
        )
        if n_sub == 0:
            raise RuntimeError(f"Failed to patch max_recirculation in {gin_path}")
        text = new_text

    # 3. Swap Boiler -> native AirSourceHeatPump when requested.
    if spec.heat_source == "ashp":
        boiler_block = re.compile(
            r"hvac/Boiler:\s*\n"
            r"\s*supply_water_temperature_setpoint\s*=\s*%supply_water_temperature_setpoint\s*\n"
            r"\s*heating_rate\s*=\s*%boiler_heating_rate\s*\n"
            r"\s*cooling_rate\s*=\s*%boiler_cooling_rate\s*\n\s*\n"
            r"hvac/HotWaterSystem:\s*\n"
            r"\s*pump\s*=\s*@hvac/WaterPump\(\)\s*\n"
            r"\s*heat_source\s*=\s*@hvac/Boiler\(\)\s*\n"
            r"\s*device_id\s*=\s*'hws'",
            re.MULTILINE,
        )
        ashp_block = (
            "hvac/AirSourceHeatPump:\n"
            "  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n"
            f"  max_heating_capacity_w = {spec.ashp_max_capacity_w:.1f}\n"
            f"  nominal_cop = {spec.ashp_nominal_cop:.2f}\n\n"
            "hvac/HotWaterSystem:\n"
            "  pump = @hvac/WaterPump()\n"
            "  heat_source = @hvac/AirSourceHeatPump()\n"
            "  device_id = 'hws'"
        )
        new_text, n_sub = boiler_block.subn(ashp_block, text, count=1)
        if n_sub != 1:
            raise RuntimeError(f"Failed to patch Boiler -> ASHP block in {gin_path}")
        text = new_text

    gin_path.write_text(text, encoding="utf-8")


def generate_ood_suite(output_dir: Path = SUITE_DIR, force: bool = False) -> list[dict[str, Any]]:
    """Generates all 12 Multi-Plant & Multi-Construction OOD scenarios."""
    os.chdir(STARTER_KIT)
    from smart_buildings.smart_control.utils import scenario_generator as sg

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for spec in OOD_SPECS:
        sc_dir = output_dir / spec.name
        gin_path = sc_dir / "config.gin"
        if gin_path.exists() and not force:
            # Verify existing metadata if manifest already exists
            print(f"  [SKIP] {spec.name} already exists ({gin_path})")
            continue

        weather_raw = _load_weather_preset(spec.weather_preset)
        res = None
        used_seed = spec.seed
        last_err: Exception | None = None
        for seed_offset in range(25):
            used_seed = spec.seed + seed_offset * 100
            cfg = sg.ScenarioConfig(
                name=spec.name,
                seed=used_seed,
                output_base_dir=str(output_dir),
                write_metrics_dir=False,
                construction=spec.construction,
                floor_plan=sg.FloorPlanConfig(
                    width=spec.width,
                    height=spec.height,
                    num_floors=spec.num_floors,
                    min_room_size=spec.min_room_size,
                    max_room_size=spec.max_room_size,
                    building_shape=spec.shape,
                    composite_coverage=spec.composite_coverage,
                ),
                ahu=sg.AHUConfig(
                    num_ahus=2,
                    max_air_flow_rate=spec.ahu_max_air_flow_rate,
                    max_zones_per_ahu=10,
                ),
                weather=sg.WeatherConfig(
                    weather_csv=weather_raw["weather_csv"],
                    convection_coefficient=float(weather_raw["convection_coefficient"]),
                    start_timestamp=str(weather_raw["start_timestamp"]),
                ),
                simulation=sg.SimulationConfig(
                    occupants_per_zone=spec.occupants_per_zone,
                    start_timestamp=str(weather_raw["start_timestamp"]),
                ),
            )
            try:
                res = sg.generate_scenario_from_config(cfg)
                break
            except ValueError as e:
                last_err = e
                continue

        if res is None:
            raise RuntimeError(f"Could not generate {spec.name}: {last_err}")

        _patch_gin_for_spec(Path(res["gin_config_path"]), spec)

        # Quick sanity load to confirm gin parses and heat source matches spec!
        from smart_buildings import evaluate as sb

        env = sb.load_hybrid_environment(Path(res["gin_config_path"]))
        hws = env.building.simulator._hvac.hot_water_system
        ahus = env.building.simulator._hvac.air_handler._ahus
        actual_hs = type(hws._heat_source).__name__
        actual_cap = float(ahus[0].max_air_flow_rate)
        actual_recirc = float(getattr(ahus[0], "_max_recirculation", 0.70))
        del env
        gc.collect()

        entry = {
            "name": spec.name,
            "slice": spec.slice_name,
            "seed": used_seed,
            "weather_preset": spec.weather_preset,
            "construction": spec.construction,
            "heat_source": actual_hs,
            "num_rooms": int(res["num_rooms"]),
            "num_ahus": int(res["num_ahus"]),
            "ahu_max_air_flow_rate": actual_cap,
            "max_recirculation": actual_recirc,
            "occupants_per_zone": spec.occupants_per_zone,
            "notes": spec.notes,
        }
        manifest.append(entry)
        print(
            f"  [OK] {spec.name:24s} | {spec.slice_name:14s} | {actual_hs:17s} | "
            f"{spec.construction:17s} | rooms={entry['num_rooms']:2d} ahus={entry['num_ahus']} "
            f"cap={actual_cap:4.1f} recirc={actual_recirc:.2f} | {spec.weather_preset}"
        )

    manifest_path = output_dir / "manifest.json"
    if manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\nSaved manifest ({len(manifest)} scenarios) -> {manifest_path}")
    elif manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest


def _instantiate_policy(policy_name: str, meta: dict[str, Any], action_spec: Any) -> Any:
    from src.policies import CUSTOM_POLICIES
    from src.policies.ml_v4_joint_solver import MLV4JointSolverPolicy

    if policy_name == "exact_v13":
        class ExactV13RefPolicy(MLV4JointSolverPolicy):
            name = "exact_v13"
            ENABLE_JOINT_PRESSURE = False
            ENABLE_PUMP_COST = False
            ENABLE_EOD_COAST = False

        return ExactV13RefPolicy(meta, action_spec)

    if policy_name not in CUSTOM_POLICIES:
        raise KeyError(
            f"Unknown policy '{policy_name}'. Available: exact_v13, {', '.join(sorted(CUSTOM_POLICIES))}"
        )
    return CUSTOM_POLICIES[policy_name](meta, action_spec)


def _eval_one_job(
    spec_dict: dict[str, Any],
    policy_name: str,
    steps: int,
    suite_dir_str: str,
) -> dict[str, Any]:
    """Runs a single (scenario, policy) rollout with full plant/physics diagnostics."""
    os.chdir(STARTER_KIT)
    from smart_buildings import evaluate as sb

    sc_name = spec_dict["name"]
    cfg_dir = Path(suite_dir_str) / sc_name
    env = sb.load_hybrid_environment(cfg_dir / "config.gin")
    meta = sb.create_building_meta_data(env, cfg_dir)
    pol = _instantiate_policy(policy_name, meta, env.action_spec())

    obs, _ = env.reset()
    t0 = time.perf_counter()
    t_act = 0.0

    tot_loss = 0.0
    w_comf = 0.0
    w_ener = 0.0
    w_carb = 0.0
    elec_kwh = 0.0
    gas_kwh = 0.0

    # Plant & physics diagnostics
    ahu_on_steps = 0
    ahu_total_steps = 0
    ahu_occ_on_steps = 0
    ahu_occ_total_steps = 0
    ahu_flow_sat_steps = 0
    ashp_cap_sat_steps = 0
    heat_steps = 0
    oat_hist: list[float] = []
    hr_hist: list[float] = []

    hvac = env.building.simulator._hvac
    ahus = hvac.air_handler._ahus
    vavs = hvac._vavs
    hws = hvac.hot_water_system
    is_ashp = type(hws._heat_source).__name__ == "AirSourceHeatPump"
    ashp_cap_w = float(getattr(hws._heat_source, "_max_capacity_w", 0.0)) if is_ashp else 0.0

    for _s in range(steps):
        ta = time.perf_counter()
        act = pol.get_action(obs)
        t_act += time.perf_counter() - ta

        obs, r, term, trunc, _ = env.step(act)
        ri = env.building.reward_info
        rr = env.reward_function.compute_reward(ri)
        sc = float(rr.reward_scale) if rr.reward_scale else 1.0

        tot_loss += abs(float(r))
        w_comf += abs(float(rr.productivity_weight) * float(rr.normalized_productivity_regret) * sc)
        w_ener += abs(float(rr.energy_cost_weight) * float(rr.normalized_energy_cost) * sc)
        w_carb += abs(float(rr.carbon_emission_weight) * float(rr.normalized_carbon_emission) * sc)

        # Electricity vs Gas kWh (step = 300 s = 1/12 h)
        step_e_w = 0.0
        step_g_w = 0.0
        for a_info in ri.air_handler_reward_infos.values():
            step_e_w += abs(float(a_info.blower_electrical_energy_rate))
            step_e_w += abs(float(a_info.air_conditioning_electrical_energy_rate))
        for b_info in ri.boiler_reward_infos.values():
            step_g_w += abs(float(b_info.natural_gas_heating_energy_rate))
            step_e_w += abs(float(b_info.pump_electrical_energy_rate))
        for hp_info in ri.heat_pump_reward_infos.values():
            step_e_w += abs(float(hp_info.electricity_heating_energy_rate))
            step_e_w += abs(float(hp_info.pump_electrical_energy_rate))
        elec_kwh += step_e_w / 12000.0
        gas_kwh += step_g_w / 12000.0

        # AHU duty cycle & flow-cap saturation
        occ_now = float(rr.total_occupancy)
        for ahu in ahus:
            ahu_total_steps += 1
            is_on = int(ahu.run_command.value) == 1 if hasattr(ahu.run_command, "value") else int(ahu.run_command) == 1
            if is_on:
                ahu_on_steps += 1
            if occ_now > 0.0:
                ahu_occ_total_steps += 1
                if is_on:
                    ahu_occ_on_steps += 1
        # Check if any VAV had supply_air_flow_ratio < 0.999 (AHU total airflow capped!)
        sat_any = any(
            getattr(v, "supply_air_flow_ratio", 1.0) < 0.999
            for v in vavs.values()
        )
        if sat_any:
            ahu_flow_sat_steps += 1

        # ASHP capacity saturation check
        if is_ashp:
            # Check raw thermal power demand vs 180 kW ceiling
            flow_w = float(hws.total_flow_rate)
            if flow_w > 1e-6:
                heat_steps += 1
                d_t = max(
                    0.0,
                    float(hws._heat_source.supply_water_temperature_setpoint)
                    - float(hws.return_water_temperature_sensor),
                )
                req_q = flow_w * 1000.0 * 4180.0 * d_t
                if req_q > ashp_cap_w * 0.99:
                    ashp_cap_sat_steps += 1

        oat_hist.append(float(ahus[0].outside_air_temperature_sensor))
        ts = env.building.current_timestamp
        hr_hist.append(ts.hour + ts.minute / 60.0)

        if term or trunc:
            break

    n_steps = len(oat_hist)
    elapsed = time.perf_counter() - t0

    # Diurnal free-economizer morning opportunity fraction
    oat_arr = np.asarray(oat_hist, dtype=np.float64)
    hr_arr = np.asarray(hr_hist, dtype=np.float64)
    n_days = max(1, n_steps // 288)
    free_econ_days = 0
    for d in range(n_days):
        sl = slice(d * 288, min(n_steps, (d + 1) * 288))
        h_d = hr_arr[sl]
        o_d = oat_arr[sl]
        am_mask = (h_d >= 6.0) & (h_d <= 10.5)
        pm_mask = (h_d >= 12.0) & (h_d <= 18.5)
        if am_mask.any() and pm_mask.any():
            if float(o_d[am_mask].min()) < 295.0 and float(o_d[pm_mask].max()) > 299.0:
                free_econ_days += 1

    del env
    gc.collect()

    return {
        "scenario": sc_name,
        "slice": spec_dict["slice"],
        "policy": policy_name,
        "heat_source": spec_dict["heat_source"],
        "construction": spec_dict["construction"],
        "weather": spec_dict["weather_preset"],
        "steps": n_steps,
        "score": tot_loss / max(1, n_steps),
        "w_comf": w_comf / max(1, n_steps),
        "w_ener": w_ener / max(1, n_steps),
        "w_carb": w_carb / max(1, n_steps),
        "elec_kwh": elec_kwh,
        "gas_kwh": gas_kwh,
        "ahu_on_pct": 100.0 * ahu_on_steps / max(1, ahu_total_steps),
        "ahu_occ_on_pct": 100.0 * ahu_occ_on_steps / max(1, ahu_occ_total_steps),
        "flow_sat_pct": 100.0 * ahu_flow_sat_steps / max(1, n_steps),
        "ashp_sat_pct": 100.0 * ashp_cap_sat_steps / max(1, heat_steps) if is_ashp else 0.0,
        "free_econ_days": f"{free_econ_days}/{n_days}",
        "oat_min_c": float(oat_arr.min() - 273.15),
        "oat_max_c": float(oat_arr.max() - 273.15),
        "ms_per_step": 1000.0 * t_act / max(1, n_steps),
        "wall_sec": elapsed,
    }


def run_benchmark(
    policies: list[str],
    steps: int = 864,
    jobs: int = 6,
    suite_dir: Path = SUITE_DIR,
) -> list[dict[str, Any]]:
    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"OOD suite manifest not found at {manifest_path}. Run with --generate first."
        )
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    tasks = [(m, pol) for m in manifest for pol in policies]
    print(
        f"\n>>> Benchmarking {len(policies)} policies x {len(manifest)} OOD scenarios "
        f"= {len(tasks)} runs ({steps} steps each, {jobs} workers)..."
    )
    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {
            ex.submit(_eval_one_job, m, pol, steps, str(suite_dir)): (m["name"], pol)
            for m, pol in tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            sc_name, pol = futs[fut]
            res = fut.result()
            results.append(res)
            print(
                f"  done {sc_name:24s} [{pol:22s}] score={res['score']:.5f} "
                f"(C={res['w_comf']:.5f} E={res['w_ener']:.5f} G={res['w_carb']:.5f}) "
                f"AHU_occ={res['ahu_occ_on_pct']:5.1f}% FlowSat={res['flow_sat_pct']:4.1f}% "
                f"ASHPSat={res['ashp_sat_pct']:4.1f}% ({res['ms_per_step']:.2f}ms/st)",
                flush=True,
            )

    out_path = suite_dir / f"benchmark_results_{steps}steps.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results -> {out_path} (total wall: {time.perf_counter() - t_start:.1f}s)")

    _print_summary(manifest, results, policies)
    return results


def _print_summary(
    manifest: list[dict[str, Any]],
    results: list[dict[str, Any]],
    policies: list[str],
) -> None:
    by_key = {(r["scenario"], r["policy"]): r for r in results}
    base_pol = policies[0]

    print("\n" + "=" * 124)
    print(f"PHASE P0 MULTI-PLANT OOD SUMMARY (Baseline: {base_pol})")
    print("=" * 124)
    hdr = (
        f"{'Scenario':24s} | {'Slice':14s} | {'Plant/Const':18s} | "
        + " | ".join(f"{p[:12]:>12s}" for p in policies)
    )
    if len(policies) >= 2:
        hdr += f" | {'Delta%':>8s}"
    hdr += " | C_base  | AHU_occ% | FlowSat% | ASHPSat% | FreeEcon"
    print(hdr)
    print("-" * len(hdr))

    slices = sorted({m["slice"] for m in manifest})
    for sl in slices:
        sl_items = [m for m in manifest if m["slice"] == sl]
        for m in sl_items:
            sc = m["name"]
            r0 = by_key[(sc, base_pol)]
            tag = (
                "ASHP" if m["heat_source"] == "AirSourceHeatPump" else m["construction"][:12]
            )
            row = f"{sc:24s} | {sl:14s} | {tag:18s} | "
            row += " | ".join(f"{by_key[(sc, p)]['score']:12.5f}" for p in policies)
            if len(policies) >= 2:
                r1 = by_key[(sc, policies[-1])]
                dp = 100.0 * (r1["score"] - r0["score"]) / max(1e-9, r0["score"])
                row += f" | {dp:+7.2f}%"
            row += (
                f" | {r0['w_comf']:.5f} | {r0['ahu_occ_on_pct']:7.1f}% | "
                f"{r0['flow_sat_pct']:7.1f}% | {r0['ashp_sat_pct']:7.1f}% | {r0['free_econ_days']}"
            )
            print(row)

        # Slice mean
        means = [
            float(np.mean([by_key[(m["name"], p)]["score"] for m in sl_items]))
            for p in policies
        ]
        srow = f"  >> MEAN {sl:14s} | {'':14s} | {'':18s} | " + " | ".join(
            f"{v:12.5f}" for v in means
        )
        if len(policies) >= 2:
            dp = 100.0 * (means[-1] - means[0]) / max(1e-9, means[0])
            srow += f" | {dp:+7.2f}%"
        print(srow)
        print("-" * len(hdr))

    # Overall mean
    all_means = [
        float(np.mean([by_key[(m["name"], p)]["score"] for m in manifest]))
        for p in policies
    ]
    orow = f"OVERALL OOD MEAN (12)    | {'ALL':14s} | {'':18s} | " + " | ".join(
        f"{v:12.5f}" for v in all_means
    )
    if len(policies) >= 2:
        dp = 100.0 * (all_means[-1] - all_means[0]) / max(1e-9, all_means[0])
        orow += f" | {dp:+7.2f}%"
    print(orow)
    print("=" * 124)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase P0 Multi-Plant OOD Suite")
    parser.add_argument("--generate", action="store_true", help="Generate the 12 OOD scenarios")
    parser.add_argument("--force", action="store_true", help="Regenerate even if scenarios exist")
    parser.add_argument("--eval", action="store_true", help="Benchmark policies on the OOD suite")
    parser.add_argument(
        "--policies",
        type=str,
        default="exact_v13,ml_v6_strict_dominance",
        help="Comma-separated list of policies to benchmark",
    )
    parser.add_argument("--steps", type=int, default=864, help="Steps per scenario (default 864=3d)")
    parser.add_argument("--jobs", type=int, default=6, help="Parallel worker processes")
    args = parser.parse_args()

    if not args.generate and not args.eval:
        parser.error("Specify at least one of --generate or --eval")

    if args.generate:
        generate_ood_suite(force=args.force)

    if args.eval:
        pols = [p.strip() for p in args.policies.split(",") if p.strip()]
        run_benchmark(policies=pols, steps=args.steps, jobs=args.jobs)


if __name__ == "__main__":
    main()

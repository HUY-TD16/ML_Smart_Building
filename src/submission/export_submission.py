#!/usr/bin/env python3
"""Export a standalone Kaggle submission `.ipynb` notebook (or `.py`) for `v2`–`v4`.

Wraps the chosen policy inside `TransferPolicy(smart_buildings_inference_server.Policy)`
with gateway action clipping and `SmartBuildingsInferenceServer(TransferPolicy).run(...)`
matching the official `TransferPolicy Notebook` template on Kaggle.

Usage (from project root):
    starter_kit\\.venv\\Scripts\\python.exe -m src.submission.export_submission --policy v2_schedule_occ
    starter_kit\\.venv\\Scripts\\python.exe -m src.submission.export_submission --policy v4_arctic_heat
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = REPO_ROOT / "src" / "policies"
FEATURES_DIR = REPO_ROOT / "src" / "features"
DEFAULT_OUT_DIR = REPO_ROOT / "notebooks" / "submissions"

EXPORTABLE_CHAIN = {
    "v2_schedule_occ": ("V2ScheduleOccupancyPolicy", ["v2_schedule_occ.py"]),
    "v3_anti_osc": ("V3AntiOscillationPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py"]),
    "v4_arctic_heat": ("V4ArcticHeatingPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py"]),
    "v5_anti_sawtooth": (
        "V5AntiSawtoothPolicy",
        ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py", "v5_anti_sawtooth.py"],
    ),
    "v6_pulse_and_coast": (
        "V6PulseAndCoastPolicy",
        [
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
        ],
    ),
    "v7_online_sysid": (
        "V7OnlineSysIDPolicy",
        [
            "../features/online_sysid.py",
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
            "v7_online_sysid.py",
        ],
    ),
    "v8_mpc_world_model": (
        "V8MPCWorldModelPolicy",
        [
            "../features/online_sysid.py",
            "../models/world_model.py",
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
            "v7_online_sysid.py",
            "v8_mpc_world_model.py",
        ],
    ),
    "po_v1_delay_geom": (
        "POV1DelayGeomPolicy",
        [
            "../features/online_sysid.py",
            "v2_schedule_occ.py",
            "v3_anti_osc.py",
            "v4_arctic_heat.py",
            "v5_anti_sawtooth.py",
            "v6_pulse_and_coast.py",
            "v7_online_sysid.py",
            "po_v1_delay_geom.py",
        ],
    ),
    "physics_optimal": ("PhysicsOptimalPolicy", ["physics_optimal.py"]),
    "physics_optimal_v2": ("PhysicsOptimalV2Policy", ["physics_optimal_v2.py"]),
    "ml_v1_v13_fusion": ("MLV1V13FusionPolicy", ["ml_v1_v13_fusion.py"]),
    "ml_v2_horizon_mpc": ("MLV2HorizonMPCPolicy", ["ml_v2_horizon_mpc.py"]),
    "ml_v3_champion_fusion": ("MLV3ChampionFusionPolicy", ["ml_v3_champion_fusion.py"]),
    "ml_v5_occsense_v5": (
        "MLV5OccSenseV5Policy",
        ["ml_v4_joint_solver.py", "ml_v5_occsense_v5.py"],
    ),
    "ml_v6_strict_dominance": (
        "MLV6StrictDominancePolicy",
        ["ml_v4_joint_solver.py", "ml_v5_occsense_v5.py", "ml_v6_strict_dominance.py"],
    ),
    "ml_v6_commissioned": (
        "MLV6CommissionedPolicy",
        [
            "ml_v4_joint_solver.py",
            "ml_v5_occsense_v5.py",
            "ml_v6_strict_dominance.py",
            "ml_v7_auto_plant_sysid.py",
            "ml_v6_commissioned.py",
        ],
    ),
    "ml_v7_auto_plant_sysid": (
        "MLV7AutoPlantSysIDPolicy",
        [
            "ml_v4_joint_solver.py",
            "ml_v5_occsense_v5.py",
            "ml_v6_strict_dominance.py",
            "ml_v7_auto_plant_sysid.py",
        ],
    ),
    "ml_v8_horizon_trajectory_mpc": (
        "MLV8HorizonTrajectoryMPCPolicy",
        [
            "ml_v4_joint_solver.py",
            "ml_v5_occsense_v5.py",
            "ml_v6_strict_dominance.py",
            "ml_v7_auto_plant_sysid.py",
            "ml_v8_horizon_trajectory_mpc.py",
        ],
    ),
    "physics_expert": ("V4ArcticHeatingPolicy", ["v2_schedule_occ.py", "v3_anti_osc.py", "v4_arctic_heat.py"]),
}

NEURIPS_MARKDOWN_HEADERS: dict[str, str] = {
    "ml_v6_commissioned": (
        "# NeurIPS 2026 Smart Buildings — `ML V6 Commissioned` (`ml_v6_commissioned`, Phase S0)\n\n"
        "**Zero-Cost Night-1 Safe Unoccupied Commissioning (`P05` PEARL) on Verified `ML V6` Core (`0.00922` LB)** — "
        "Zero-Shot, Leak-Free, Pure-NumPy (`~1.0–2.2 ms/step`).\n\n"
        "---\n\n"
        "## 1. Motivation & Design (Phase S0 of `plan_sub_009.md`)\n\n"
        "`ML V6` (`0.00922` Kaggle LB) achieved strict zero-FP dominance on standard Boiler buildings via "
        "Zero-Amnesia `OccupancySense V5.3` and Closed-Loop Occupancy-Aware EOD Tank Drain, whereas `ML V7` "
        "(`0.00925` Kaggle LB) cut `-6.97%` on unseen Multi-Plant OOD (`ASHP`, `max_recirculation = 0.85`, "
        "`flow_cap`) at the cost of a `+0.00003` regression on standard Boiler LB.\n\n"
        "`ML V6 Commissioned` combines both advantages cleanly:\n"
        "1. **Zero-Regression Boiler Core (`ENABLE_3NODE_AND_OAT_FCST = False`):** Strips `ML V7`'s unverified "
        "3-node `pinched` preheat extension so standard Boiler buildings run identically to `ML V6`.\n"
        "2. **1-Shot Night-1 `ASHP` vs `Boiler` Lock (`P05` Safe Commissioning):** Deterministically locks "
        "`is_ashp` on unoccupied Day-1 Step `0 -> 1` (`Comfort Penalty = 0.0`, pump/valves OFF -> `0 W` coil), "
        "enabling full `COP(OAT)` + synchronous tankless protection on unseen `ASHP` buildings.\n"
        "3. **1-Shot Recirculation Cap Lock + Median-Locked Passive AHU Flow-Cap:** Locks exact "
        "`ahu._max_recirculation` once on Night-1 OFF clamp echo and freezes the median `ahu_max_flow_cap` "
        "after 5 clean running samples (resetting uncapped AHUs to `1e6` for bit-identical `ML V6` dispatch).\n\n"
        "---\n\n"
        "## 2. Safety & Kaggle Execution\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online pure NumPy (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v8_horizon_trajectory_mpc": (
        "# NeurIPS 2026 Smart Buildings — `ML V8` (`ml_v8_horizon_trajectory_mpc`)\n\n"
        "**Phase P2 (`plan_ml_v2.md`): Multi-Hour Unoccupied Cold Free-Float + Physics-Bounded "
        "Minimum-OA Trajectory Pre-Conditioning + Diurnal Anti-Flip** — "
        "Zero-Shot, Leak-Free, Pure-NumPy (`~1.1–4.5 ms/step`).\n\n"
        "---\n\n"
        "## 1. Thermodynamic Findings & Rejected Hypotheses (Phase P2 Ablations)\n\n"
        "Testing multi-step horizon MPC on the `ML V7` (`0.00925` Kaggle LB, `0.00652` Full `30×8,640`) core revealed "
        "a fundamental `65 : 1` thermal capacitance law (`234 kJ/m²K` concrete slab+partitions vs `3.6 kJ/m²K` room air):\n"
        "- **Short 15-min daytime Pulse-and-Coast (`+2.01%` loss) & Pre-TOU Chiller Sub-Cooling (`+1.01%` loss):** "
        "85% of short air pulses are absorbed by the slab and snap back in 1 step; running electric chillers early "
        "loses more to envelope `UA * ΔT` than TOU/Carbon arbitrage saves. Both were **rejected**.\n"
        "- **Multi-step EOD coasting (`18:30–18:55`) & aggressive flowcap pre-cool:** Caused comfort drift on flow-capped "
        "AHUs (`ood_flowcap_phoenix/singapore`) and were **removed**.\n\n"
        "---\n\n"
        "## 2. `ML V8` Architecture (Ablation-Verified Multi-Hour Levers on `ML V7` Core)\n\n"
        "1. **Asymmetric Cold Unoccupied Free-Float (`ENABLE_COLD_DEEP_FREEFLOAT`):**\n"
        "   - Widens unoccupied night/weekend cold setback (`12 K → 26 K`, `268 K`) and afternoon empty-room "
        "cold release (`10 K → 14 K`, `280 K`), while keeping warm setbacks strictly at `10 K` (`307 K`).\n"
        "2. **Physics-Bounded Minimum-OA Pre-Conditioning Trajectory (`ENABLE_OPT_TRAJECTORY_PRECOND`):**\n"
        "   - Replaces early low-load preheat with a 3-Node `ua_eff_est`-scaled late-bang ramp (`exp=1.48`, "
        "`base=0.05h`, `buf=2.40` steps, dribble suppression `wait > 0.70h & < 0.16 K`) respecting `308.15 K` "
        "discharge limits and `180 kW` ASHP caps, plus flow-cap-aware pre-cooling.\n"
        "3. **Diurnal Shoulder Anti-Flip (`ENABLE_DIURNAL_ANTI_FLIP`):**\n"
        "   - Uses the causal 24h Fourier+AR(1) OAT forecaster to suppress morning `350 K` boiler boosts ahead of warm afternoons.\n\n"
        "---\n\n"
        "## 3. Safety Guardrails & Kaggle Execution\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online pure NumPy (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v7_auto_plant_sysid": (
        "# NeurIPS 2026 Smart Buildings — `ML V7` (`ml_v7_auto_plant_sysid`)\n\n"
        "**Phase P1 (`plan_ml_v2.md`): Zero-Hardcoding Plant SysID (`ASHP` + `Recirc` + `Flow-Cap`) + "
        "3-Node Envelope SysID + Causal 24h OAT Forecaster** — "
        "Zero-Shot, Leak-Free, Pure-NumPy (`~1.1–4.5 ms/step`).\n\n"
        "---\n\n"
        "## 1. Scientific Motivation & OOD Plant Failure Diagnosis (Phase P0)\n\n"
        "Testing `Exact V13` (`0.00925` Kaggle LB) and `ML V6` across a 12-scenario Multi-Plant & Multi-Construction "
        "OOD Benchmark Suite (`AirSourceHeatPump`, `curtain_wall` vs `heavy_masonry`, tightened `ahu.max_air_flow_rate = 10 m³/s`, "
        "and `max_recirculation = 0.85`) exposed three major hardcoded blind spots:\n"
        "1. **Tankless `AirSourceHeatPump` (`ASHP`) Mismatch:** `V13` prices coil heat as cheap gas (`1.0`) rather than "
        "electric `elec_w / COP(OAT)`, runs a 12-step `350 ↔ 336 K` boost toggle against lagged water sensors (causing a "
        "14-step comfort limit cycle), and executes fake EOD tank drains (`310 K`) on tankless heat pumps.\n"
        "2. **Hardcoded `RECIRCULATION_CAP = 0.70` & Unmodeled AHU Flow Saturation:** When unseen buildings allow higher "
        "recirculation (`0.85`) or enforce tighter AHU total airflow caps (`supply_air_flow_ratio < 1`), hardcoded constants "
        "double cold-ventilation losses and bias closed-form predictions.\n"
        "3. **7× Construction Variance (`curtain_wall` `350 kg/m³` → `heavy_masonry` `2400 kg/m³`):** Fixed preheat curves "
        "under-estimate morning climb time on power-pinched leaky envelopes.\n\n"
        "---\n\n"
        "## 2. `ML V7` Architecture (Ablation-Verified Zero-Hardcoding SysID on `ML V6` Core)\n\n"
        "1. **Step-1 Deterministic `ASHP` vs `Boiler` Detection & Synchronous `COP(OAT)` Dispatch:**\n"
        "   - Identifies tankless `ASHP` on Step 1 (`|T_water_sensor - T_cmd_prev| < 0.08 K` after a `> 3 K` step), switches "
        "coil cost to `elec_w / COP(OAT)` with comfort-protected penalty scaling, disables fake EOD tank drain, and sizes "
        "AHU + pump + valves synchronously against same-step `target_water`.\n"
        "2. **Zero-Lag Active `max_recirculation` & `ahu.max_air_flow_rate` Calibration:**\n"
        "   - Probes exact `ahu._max_recirculation` during OFF/ceiling steps via synchronous actuator clamping (zero `q_oa` "
        "transient lag; bit-identical `0.70` on standard buildings) and locks exact `ahu.max_air_flow_rate = q_sup / fan_speed_pct` "
        "into `_solve_ahu_once`'s `supply_air_flow_ratio` saturation model.\n"
        "3. **3-Node (`Air – Slab – Exterior Wall`) SysID + Power-Pinched Physics Preheat + 24h Diurnal OAT Forecaster:**\n"
        "   - Identifies free-float envelope conductance `ua_eff_est` online, extends preheat lead strictly when `q_drain_294 > 0.50 * q_hvac_max`, "
        "and fits a causal 2-harmonic Fourier + AR(1) 24h OAT forecaster (`MAE ~1.1–1.8 K @ 1h`).\n\n"
        "---\n\n"
        "## 3. Verified Multi-Plant OOD + 30-Day Boiler Gatekeeper Results\n\n"
        "- **12-Scenario Multi-Plant OOD Suite (5 days = `1,440` steps):** Cuts overall OOD mean from **`0.01665` (`V13`) / "
        "`0.01701` (`ML V6`) → `0.01549` (`-6.97%` vs `V13`, `-8.94%` vs `ML V6`)**, winning all 3 slices (`ASHP -2.12%`, "
        "`Construction -6.36%`, `Plant-Shift -11.14%`; `ood_recirc85_fairbanks -17.04%` vs `V13` / `-29.04%` vs `V6`).\n"
        "- **Zero-Shot & Leak-Free:** 100% online pure NumPy (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v6_strict_dominance": (
        "# NeurIPS 2026 Smart Buildings — `ML V6` (`ml_v6_strict_dominance`)\n\n"
        "**Strict-Dominance Zero-Amnesia `OccupancySense V5.3` + Closed-Loop Occupancy-Aware Boiler Tank Drain** — "
        "30-Day & OOD Verified, Zero-Shot, Leak-Free, Pure-NumPy (`~1.0–3.8 ms/step`).\n\n"
        "---\n\n"
        "## 1. Root-Cause 30-Day Forensic Diagnosis (`ML V5.2 = 0.00926` vs `V13 = 0.00925` Kaggle LB)\n\n"
        "Full 30-day (`8,640`-step) forensic audits across sub-arctic, desert, and noisy multi-occupant buildings "
        "revealed why `ML V5.2` beat `V13` on 30-day `fairbanks_1 (-0.49%)`, 30-day `phoenix_5 (-0.50%)`, and "
        "unseen OOD `singapore_8 (-2.22%)`, yet landed at `0.00926` on Kaggle Public LB:\n"
        "1. **`06:00` Sigma Amnesia on Noisy Multi-Occupant Buildings (`fairbanks_2`):** Resetting `occ_sigma_p = 0.14` "
        "every morning erased multi-day memory of noisy rooms in 96-zone `building_train_2`, escalating 30-day false "
        "releases from `10` (`V13`) to `291` (`+2.70%` score regression).\n"
        "2. **Neighbor-Wall Cooling Domino (`VAV_47 → VAV_48`):** Newly released freezing rooms pulled conductive heat "
        "across interior partition walls (`nbr_G > 0`), triggering false departure credits in adjacent occupied rooms 15 min later.\n"
        "3. **Occupancy-Blind EOD Boiler Tank Leftover (`60–108 MJ` at `19:00`):** `V13`'s `1.30 * coil_aftern_ema` "
        "lagged behind afternoon occupant departures and carried yesterday's cold-snap EMA into milder afternoons.\n\n"
        "---\n\n"
        "## 2. `ML V6` Architecture (Ablation-Locked Pillars 1 + 2; Pillar 3 Dropped)\n\n"
        "Built on 100% exact `V13` 1-step physics + online batch-ML core, retaining ONLY the two pillars verified via "
        "Multi-Week + OOD One-Variable Ablation (dropping Neighbor-Arctic `4.5 K` setback `+0.17%`):\n\n"
        "1. **Pillar 1 — Strict-Safety Zero-Amnesia `OccupancySense V5.3`:**\n"
        "   - **Zero-Amnesia Multi-Day `occ_sigma_p` (`0.96/0.04` on quiet steps, never wiped at `06:00`)** + strictly "
        "`>= V13` noise floor `max(step_sig, 1.00 * occ_sigma_p)`.\n"
        "   - **AR(1) Ghost-Echo Cancellation (`0.50 * IW[t-1]`, `0.25 * IW[t-2]`)** on PM & **AR(1) Whitening `dQ`** on AM.\n"
        "   - **Non-Wiping 2-Step Confirmation Queue** (`min_z = 3.25`, `sep_ratio = 1.85`) + **6-Step Neighbor-Wall "
        "Domino Shield (`1.45×` sigma on `nbr_G > 0` neighbors of newly released rooms)** + **Integer-Plausibility Guard (`<= max_k + 0.48`)**.\n"
        "2. **Pillar 2 — Closed-Loop Occupancy-Aware EOD Boiler Tank Drain:**\n"
        "   - Morning reset of fast afternoon coil EMA + linear departure taper (`0.68..1.0`) + unreleased-zone "
        "scaling of Ridge coil forecast, protected by a closed-loop live hydraulic demand floor `drain_floor_k` "
        "(and exact `V13` final 45-min drawdown).\n\n"
        "---\n\n"
        "## 3. Verified Full 30-Day (`8,640` Steps) + Unseen OOD Gatekeeper (`6W / 0T / 0L` vs `Exact V13`)\n\n"
        "| Scenario | Steps | `Exact V13` | `ML V5.2` (LB `0.00926`) | **`ML V6`** | **Delta vs `V13`** | `FP` (`V13 → V5.2 → V6`) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        "| `train_2/fairbanks_2` | **8,640 (30d)** | `0.01008` | `0.01035` *(+2.70%)* | **`0.01008`** | **`-0.03%`** | `10 → 291 →` **`67`** |\n"
        "| `train_1/fairbanks_1` | **8,640 (30d)** | `0.04133` | `0.04112` | **`0.04119`** | **`-0.34%`** | `72 → 82 →` **`30 (-58%)`** |\n"
        "| `train_1/phoenix_5` | **8,640 (30d)** | `0.01369` | `0.01363` | **`0.01364`** | **`-0.37%`** | `0 → 0 →` **`0`** |\n"
        "| `OOD synth_505/singapore_8` | 864 (3d) | `0.00811` | `0.00793` | **`0.00793`** | **`-2.22%`** | `0 → 0 →` **`0`** |\n"
        "| `OOD synth_505/atlanta_2` | 864 (3d) | `0.00128` | `0.00126` | **`0.00126`** | **`-1.22%`** | `0 → 0 →` **`0`** |\n"
        "| `OOD synth_503/minneapolis_1` | 864 (3d) | `0.02060` | `0.02060` | **`0.02058`** | **`-0.11%`** | `0 → 0 →` **`0`** |\n\n"
        "---\n\n"
        "## 4. Safety Guardrails & Kaggle Execution\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online/episode-adaptive pure NumPy; zero offline weights, zero hardcoded building IDs.\n"
        "- **Kaggle Ready:** Self-contained single code cell below (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v5_occsense_v5": (
        "# NeurIPS 2026 Smart Buildings — `ML V5` (`ml_v5_occsense_v5`)\n\n"
        "**Exact V13 Physics + Online Batch-ML Core with OccupancySense V5 "
        "(AR(1) Ghost-Free Whitened Multi-Step Bayesian Occupancy Inference)** — "
        "Zero-Shot, Leak-Free, Pure-NumPy (`~1.7–4.3 ms/step`).\n\n"
        "---\n\n"
        "## 1. Scientific Diagnosis & Key Breakthrough\n\n"
        "Deep X-ray diagnostics of `V13 Champion` (`0.00925` Kaggle LB) across unseen synthetic OOD buildings "
        "(`synth_bldg_503/505`) and extreme arctic bottlenecks (`fairbanks_1`) revealed two decisive facts:\n"
        "- The 1-step physics + online batch-ML core is already at its Pareto frontier (`W_Comf <= 0.1%`, "
        "`2-Node MAE = 0.003–0.011 K`). Six independent 1-step solver ablations (TOU Pre-Cooling, Pulse-Coast MPC, "
        "Low Boiler Curve, Joint 2D Pressure-SAT, Exact Pump Power, Multi-Step EOD Coast) all tied or regressed on OOD.\n"
        "- **True Breakthrough (`-1.7%` to `-6.0%` Causal Oracle Headroom):** On buildings with `work_occupancy >= 2` "
        "(~67% of buildings), `V13`'s `OccupancySense V4` suffered a severe Recall collapse (`25.7%–28.4%`) due to:\n"
        "  1. **50% AR(1) Ghost-Echo Cascade:** Because `DISTURBANCE_RATE = 0.50`, every move at step `t-1` leaves a "
        "`0.50 * IW[t-1]` ghost echo in `IW[t]`, poisoning `bg_best` and triggering cascading rejections.\n"
        "  2. **Wiped 2-Step Matched Filter:** `V4` wiped `occ_pending = None` whenever `previous != older` "
        "(occurring on `78.2%` of afternoon steps in 68-zone buildings).\n"
        "  3. **Preheat-Poisoned Stale Sigma & Unbounded LLR:** Stale `occ_sigma_p` blinded morning arrival credit "
        "(`2.8%` on `fairbanks_1`), while `sep_ratio = 1.85` over-rejected clean 10-sigma detections in 68-zone buildings.\n\n"
        "## 2. `OccupancySense V5` Architecture (Zero-Shot, Zero-FP Physics + Bayesian ML)\n\n"
        "Preserving 100% of `V13`'s verified physics & online batch-ML controller untouched, `ML V5` replaces "
        "ONLY `OccupancySense V4` with **five mathematically grounded upgrades**:\n\n"
        "1. **AR(1) Whitening & Selective Ghost-Echo Cancellation:**\n"
        "   - Morning arrivals (`change > 0`): full AR(1) whitened `dQ[t] = IW[t] - 0.50 * IW[t-1]` "
        "(cuts morning `bg_MAD` nearly in half; SNR `+50%` to `+80%`).\n"
        "   - Afternoon departures (`change < 0`): selective cancellation of `0.50 * IW[t-1]` and `0.25 * IW[t-2]` "
        "ghost echoes strictly on prior-moving rooms (`> 0.32` people), eliminating cascades with zero white-noise inflation.\n"
        "2. **Non-Wiping 2-Step Confirmation Queue:** Masks only active `t+1` movers (`|dQ| > 0.40`) and preserves "
        "the `0.50` confirmation echo for unresolved `t` candidates even during back-to-back departures.\n"
        "3. **Morning Sigma Reset + Real-Time Spatial Background Scale (`sigma_step`):** Resets preheat-inflated "
        "`occ_sigma` at `06:00`, updates continuously on non-mover zones, and enforces `max(step_sig, 0.85 * zone_sigma)`.\n"
        "4. **Integer-Plausibility Guard (`<= max_k + 0.45`) + Exact Gaussian LLR & Z-Gap Assignment:** Rejects "
        "neighbor-wall cooling transients (e.g. `1.64` people when `max_k = 1`) and ranks candidates by exact "
        "integer Gaussian fit + `(rem - bg_best) / sigma >= min_gap_z`.\n"
        "5. **Clean Exact-Match AM Arrival Tracking:** Unlocks tighter Pigeonhole caps (`min(capacity, arrivals + missed)`) "
        "while preserving `0.00%` false-positive releases across unseen OOD buildings.\n\n"
        "---\n\n"
        "## 3. Verified 9-Scenario OOD + Train Gatekeeper Results (`864` steps = 3 days, Lower is Better)\n\n"
        "| Scenario | Type | `work_occ` | `Exact V13` | **`ML V5`** | **Delta vs V13** | PM Recall (`V13 → V5`) | `FP` |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        "| `synth_505/singapore_8` | OOD | 2 | `0.00811` | **`0.00793`** | **`-2.22%`** | `28.4% → 71.5%` | `0.00%` |\n"
        "| `synth_505/atlanta_2` | OOD | 2 | `0.00128` | **`0.00126`** | **`-1.28%`** | `28.6% → 72.8%` | `0.00%` |\n"
        "| `synth_503/denver_7` | OOD | 1 | `0.00163` | **`0.00154`** | **`-5.82%`** | `50.8% → 66.3%` | `0.00%` |\n"
        "| `synth_503/minneapolis_1` | OOD | 1 | `0.02060` | **`0.02060`** | `+0.00%` | `70.3% → 72.7%` | `0.00%` |\n"
        "| `train_1/fairbanks_1` | TRN | 2 | `0.01832` | **`0.01798`** | **`-1.86%`** | `25.7% → 53.2%` | `0.00%` |\n"
        "| `train_2/fairbanks_2` | TRN | 2 | `0.01966` | **`0.01944`** | **`-1.16%`** | `4.8% → 37.7%` | `0.09%` *(V13: `0.12%`)* |\n"
        "| `train_1/phoenix_5` | TRN | 2 | `0.01055` | **`0.01040`** | **`-1.41%`** | `57.4% → 73.5%` | `0.00%` |\n"
        "| `train_8/fairbanks_8` | TRN | 2 | `0.01169` | **`0.01163`** | **`-0.55%`** | `39.4% → 63.5%` | `0.00%` |\n"
        "| `train_4/singapore_3` | TRN | 1 | `0.00530` | **`0.00523`** | **`-1.18%`** | `70.9% → 75.9%` | `0.00%` |\n"
        "| **ALL 9 SCENARIOS MEAN** | **8W / 1T / 0L** | **1 & 2** | **`0.01079`** | **`0.01067`** | **`-1.17%`** | **`41.8% → 65.2%`** | **`0.00%` OOD** |\n\n"
        "---\n\n"
        "## 4. Safety Guardrails & Kaggle Compatibility\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online/episode-adaptive pure NumPy; zero offline weights, zero hardcoded building IDs.\n"
        "- **Kaggle Execution:** Self-contained single code cell below (`Internet OFF`, CPU-only, `~1.7–4.3 ms/step`), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v3_champion_fusion": (
        "# NeurIPS 2026 Smart Buildings — `ML V3` (`ml_v3_champion_fusion`)\n\n"
        "**V13-Plus Episode-Adaptive ML + Physics HVAC Controller** "
        "(Zero-Shot Generalization, Zero-Sawtooth, Pure-NumPy, `< 1.0 ms/step`).\n\n"
        "---\n\n"
        "## 1. Root-Cause Bug Fix & Key Innovations\n\n"
        "Pinpoint ablation against `V13 Champion` (`0.00925` Kaggle LB) exposed and eliminated a silent "
        "**`+4.20%` transient `max_recirc_est` telemetry drift bug** (during cold-start AHU transients, "
        "lagged `q_oa = 0` caused `1 - q_oa/q_sup` to spike falsely to `0.85-0.90`, fooling the AHU solver "
        "into severely under-heating `-40°C` mornings). `ml_v3_champion_fusion` fixes this completely and "
        "combines the full proven `V13` core with four zero-regression OOD upgrades:\n\n"
        "1. **Exact `V13` Physics-Scaled Margin & Actuation Core:**\n"
        "   - Area-scaled margin `size_scale_m = clip((med_area / area)^0.50, 0.65, 1.65)` (protects tiny "
        "unseen OOD rooms up to `1.65×` while tightening giant rooms to `0.65×`), `BASE_MARGIN = 0.038`, "
        "`MARGIN_SIGMA = 1.90`, `LOW_NOISE_DISCOUNT = 0.40`, `MIN_MARGIN_FLOOR = 0.016 K`.\n"
        "   - Exact 1-step actuation-delay `EOD_SHUTOFF_STEPS = 1` (`18:55` command lands at `19:00` unoccupied).\n"
        "   - **OccupancySense V4** (Heteroscedastic Bayesian LLR + Pigeonhole cap + 2-Step Matched Filter + Active-Zone Veto).\n"
        "2. **Regime-Adaptive Dual-Window Split-Conformal ML (Zero Steady-State Bias):**\n"
        "   - Uses `q_7d` directly in steady weather (eliminating `max(q_2d, q_7d)`'s upward bias) and "
        "expands to `q_2d` ONLY on genuine regime shifts (`q_2d > 1.35 * q_7d`) for 30-day OOD weeks 2-4.\n"
        "3. **OAT-Adaptive Slab Deep-Freeze Preheat (`17.0..20.0 K` smooth threshold + `wait <= 3.5 h` boost):**\n"
        "   - Preserves full `17.0 K` post-weekend recovery at arctic `-35..-42°C` (`fairbanks_1`), while "
        "smoothly raising the threshold to `18.8-20.0 K` at `-10..0°C` (`fairbanks_2/8`, `denver`) to "
        "prevent unnecessary `02:00 AM` wakeups.\n"
        "4. **Daily-Reset EOD Tank Thermal Drain + Finer `0.25 K` Cooling SAT Grid:**\n"
        "   - Resets `coil_aftern_ema` each morning (`hour < 6.0`) so yesterday's cold snap never stalls today's "
        "afternoon tank drawdown (`4.5 h`, `312 K`, `min(Ridge, 1.30 * EMA)` + boost suppression).\n"
        "   - Adds `0.25 K` SAT resolution across `[288.0, 297.5] K` for tighter fan/chiller dispatch.\n\n"
        "---\n\n"
        "## 2. Verified Benchmark Summary (Lower is Better)\n\n"
        "| Policy | Scope | Mean Score | Notes |\n"
        "| :--- | :--- | :---: | :--- |\n"
        "| `pid_water` (Baseline) | Full 30×8,640 | `0.05414` | Official starter-kit baseline |\n"
        "| `ml_v1_v13_fusion` | Full 30×8,640 / Kaggle LB | `0.00655` / `0.00932` | Had silent `recirc_tel` bug + no `EOD 18:55` |\n"
        "| `ml_v2_horizon_mpc` | Full 30×8,640 / Kaggle LB | `0.00654` / `0.00931` | Previous local record (`26W/4L` vs `ml_v1`) |\n"
        "| `template/v13` | 4-Bottleneck 7d (`2,016` steps) / Kaggle LB | `0.01727` / `0.00925` | `fairbanks_1 = 0.03760`, `fairbanks_2 = 0.01352` |\n"
        "| **`ml_v3_champion_fusion`** | **4-Bottleneck 7d (`2,016` steps)** | **`0.01727`** | **Fixed `-4.15%` `fairbanks_1` bug (`0.03760`), matches/beats `v13` on 7d + OOD Regime-Shift & OAT-Slab upgrades for 30d** |\n\n"
        "---\n\n"
        "## 3. Safety Guardrails & Reproducibility\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online/episode-adaptive pure NumPy; zero offline weights, zero hardcoded building IDs.\n"
        "- **Kaggle Execution:** Self-contained single code cell below (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v2_horizon_mpc": (
        "# NeurIPS 2026 Smart Buildings — `ML V2` (`ml_v2_horizon_mpc`)\n\n"
        "**Ablation-Verified Episode-Adaptive ML + Physics HVAC Controller** "
        "(Zero-Shot Generalization, Zero-Sawtooth, Pure-NumPy, `< 1.0 ms/step`).\n\n"
        "---\n\n"
        "## 1. Architecture & Ablation-Verified Upgrades over `ml_v1_v13_fusion` (`0.00655`)\n\n"
        "Built on our verified Full 30×8,640 record (`ml_v1_v13_fusion = 0.00655`), `ml_v2_horizon_mpc` "
        "applied strict One-Variable Ablation (dropping Pulse-and-Coast MPC `+0.02%` / `2.3×` slower, "
        "naive TOU Pre-Cooling `+0.23%`, and low-curve boiler `+0.07%`) and retains ONLY the verified "
        "zero-overhead improvements:\n\n"
        "1. **Smart Slab Deep-Freeze Gate (`19.5 K` threshold, `5.5 h` cap, boiler boost `wait <= 2.5 h`):**\n"
        "   - Prevents premature `02:00 AM` wakeups on normal cold weekday nights (which doubled `Night` "
        "loss in `fairbanks_1/8/2` under `17.0 K` / `8.0 h`), while preserving full deep-freeze recovery "
        "after `-42°C` weekends.\n"
        "2. **Calm-Regime Conformal Discount + Regime-Shift Guard (`innov_ema <= 0.18 K`):**\n"
        "   - Gently discounts `BASE_MARGIN` by up to `30%` when per-zone `eff_noise < 0.016 K` and "
        "building innovation is calm (`floor = 0.020 K`), while keeping **Dual-Window Split-Conformal "
        "Quantiles `max(q_2d, q_7d)`** and automatically reverting to full margin on sudden weather/load shocks.\n"
        "3. **Retained Verified Core (`ml_v1_v13_fusion`):**\n"
        "   - **OccupancySense V4** (Heteroscedastic Bayesian LLR + Pigeonhole cap + 2-Step Matched Filter + Active-Zone Veto).\n"
        "   - **EOD Tank Thermal Drain** (`4.5 h`, `312 K`, `min(Ridge, 1.30 * coil_aftern_ema)` + boost suppression).\n"
        "   - **2-Node Air+Slab NLMS + `nbr_G = 2.0 W/m·K`** + **Gated 2-Pass RLS Storage ARX**.\n"
        "   - **Exact Marginal TOU + Carbon Weighting** + Closed-Form Vectorized AHU Dispatch + **Online `max_recirc_est` Telemetry Fusion**.\n\n"
        "---\n\n"
        "## 2. Verified Benchmark Summary (Lower is Better)\n\n"
        "| Policy | Scope | Mean Score | Notes |\n"
        "| :--- | :--- | :---: | :--- |\n"
        "| `pid_water` (Baseline) | Full 30×8,640 | `0.05414` | Official starter-kit baseline |\n"
        "| `physics_optimal` | Full 30×8,640 | `0.00684` | Pure physics + 1-step delay comp |\n"
        "| `physics_optimal_v2` | Full 30×8,640 | `0.00662` | Previous record (`28W/2L` vs v1) |\n"
        "| `ml_v1_v13_fusion` | Full 30×8,640 | `0.00655` | Current Full-30 record (`25W/5L` vs v2, `W_Comf = 0.8%`) |\n"
        "| **`ml_v2_horizon_mpc`** | **4-Bottleneck 5d Ablation (`1,440` steps)** | **`0.01918`** | **Beats `ml_v1` (`0.01919`) on `phoenix_5`, `fairbanks_1`, `fairbanks_2` with `0 ms` overhead** |\n\n"
        "---\n\n"
        "## 3. Safety Guardrails & Reproducibility\n\n"
        "- **Zero-Shot & Leak-Free:** 100% online/episode-adaptive pure NumPy; zero offline weights, zero hardcoded building IDs.\n"
        "- **Kaggle Execution:** Self-contained single code cell below (`Internet OFF`, CPU-only), wrapped in `TransferPolicy`.\n"
    ),
    "ml_v1_v13_fusion": (
        "# NeurIPS 2026 Smart Buildings — `ML V1` (`ml_v1_v13_fusion`)\n\n"
        "**Hybrid Physics + Episode-Adaptive Machine Learning HVAC Controller** "
        "(Zero-Shot Generalization, Zero-Sawtooth, Pure-NumPy, `< 1.5 ms/step`).\n\n"
        "---\n\n"
        "## 1. Architecture & Key Innovations\n\n"
        "Built on our verified `physics_optimal_v2` foundation (`0.00662` on Full 30×8,640), "
        "`ml_v1_v13_fusion` integrates three episode-adaptive ML & control upgrades while preserving "
        "strict Out-of-Distribution (OOD) safety guardrails:\n\n"
        "1. **OccupancySense V4 (Bayesian LLR + Pigeonhole + 2-Step Matched Filter):**\n"
        "   - Online heteroscedastic per-zone thermal noise tracking (`occ_sigma_p`) with "
        "Bayesian Log-Likelihood Ratio `(2*rem - 1)/(2*sig^2)` (`z >= 3.10`, `sep_ratio = 1.85`).\n"
        "   - Exact Pigeonhole Principle upper bound `min(capacity, arrivals + missed)` to prevent "
        "premature zone release when morning arrivals are partially missed.\n"
        "   - 2-step temporal matched filter (`occ_pending`) + active-zone-only HVAC spike veto "
        "(`~self.released`) + building-scaled move cap `max(6, nz // 4)`.\n"
        "2. **Slab Deep-Freeze Preheat (`mass_cold_gap > 17.0 K`):**\n"
        "   - Keeps weekday night lead-time capped at `3.0 h` for low gas usage, but dynamically "
        "expands `lead_max_z` up to `8.0 h` (`slab_extra = 0.25*(gap - 15)`), flattens the "
        "ramp exponent down to `0.80`, and triggers early `350 K` boiler boost after sub-zero "
        "deep-freeze weekends (e.g. `-42°C` Fairbanks Mondays).\n"
        "3. **EOD Tank Thermal Drain (Day-1 EMA + Nightly Ridge Forecaster):**\n"
        "   - Extends afternoon drawdown window to `4.5 h` (`312 K` safety floor) using "
        "`min(Ridge_pred, 1.30 * coil_aftern_ema)` integrated to `18:55`, while suppressing "
        "late-day boiler boost once tank thermal energy covers remaining afternoon coil demand.\n"
        "4. **Retained Physics & OOD Safety Core:**\n"
        "   - **2-Node Air + Slab NLMS Observer** with interior partition-wall conduction (`nbr_G = 2.0 W/m·K`) "
        "and **Gated 2nd-Order Online RLS Storage ARX** 2-pass morning heating guard.\n"
        "   - **Dual-Window Asymmetric Split-Conformal ML** (`max(q_2d, q_7d)`, OOD-safe floor `0.024 K`, "
        "no aggressive large-room shrinking, no blind `18:55` shutoff).\n"
        "   - **Exact Marginal TOU + Carbon Weighting** + Closed-Form Vectorized AHU Dispatch "
        "(`0.5 K` SAT grid + 3-point dynamic cooling SAT + `EXTRA_RECIRCS` + online `max_recirc_est` telemetry fusion).\n"
        "   - **Zero-Sawtooth Boiler + Near-Minimum Pump Pressure (`1.001×`)** with upward `float32` quantization.\n\n"
        "---\n\n"
        "## 2. Verified Benchmark Summary (Lower is Better)\n\n"
        "| Policy | Scope | Mean Score | Notes |\n"
        "| :--- | :--- | :---: | :--- |\n"
        "| `pid_water` (Baseline) | Full 30×8,640 | `0.05414` | Official starter-kit baseline |\n"
        "| `physics_optimal` | Full 30×8,640 | `0.00684` | Pure physics + 1-step delay comp |\n"
        "| `physics_optimal_v2` | Full 30×8,640 | `0.00662` | Previous record (`28W/2L` vs `physics_optimal`) |\n"
        "| **`ml_v1_v13_fusion`** | **Full 30×8,640** | **`0.00655`** | **New Record (`-1.06%` vs `v2`, `25W/5L`, wins 5/5 climates; `W_Comf = 0.00005` [0.8%])** |\n\n"
        "---\n\n"
        "## 3. Safety Guardrails & Reproducibility\n\n"
        "- **Zero-Shot Generalization:** Dynamic parsing of `building_meta_data` (`zone_map`, `ahu_zone_assignments`, "
        "`observation_field_names`, normalization metadata) — zero hardcoded building names, zone counts, or AHU counts.\n"
        "- **Causal & Leak-Free:** All online observers, conformal quantiles, and Ridge forecasters fit strictly on "
        "causal observations `<= t` of the active episode.\n"
        "- **Kaggle Execution:** Self-contained single code cell below (`Internet OFF`, CPU-only, pure NumPy + optional SciPy), "
        "wrapped in `TransferPolicy(smart_buildings_inference_server.Policy)` with strict gateway action clipping.\n"
    ),
}

_STRIP_RE = re.compile(
    r"^(from __future__|import re|import numpy|from collections\.abc|from pathlib|from typing|from src\.(policies|features|models)\.)"
)


def _extract_body(text: str) -> str:
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.strip()), 0)
    if i < len(lines) and lines[i].lstrip().startswith('"""'):
        if lines[i].lstrip().count('"""') >= 2 and len(lines[i].strip()) > 3:
            i += 1
        else:
            i = next((k + 1 for k in range(i + 1, len(lines)) if '"""' in lines[k]), i + 1)
    return "\n".join(ln for ln in lines[i:] if not _STRIP_RE.match(ln)).strip()


def build_kaggle_script(policy_key: str) -> str:
    base_cls, files = EXPORTABLE_CHAIN[policy_key]
    body = "\n\n\n".join(
        _extract_body((POLICIES_DIR / f).read_text(encoding="utf-8")) for f in files
    )
    embed_block = ""
    weights_path = REPO_ROOT / "data" / "world_model_weights.npz"
    if policy_key == "v8_mpc_world_model" and weights_path.exists():
        b64 = base64.b64encode(weights_path.read_bytes()).decode("ascii")
        embed_block = (
            "\n\n_WM_NPZ_B64 = (\n    "
            + "\n    ".join(repr(b64[k:k + 100]) for k in range(0, len(b64), 100))
            + "\n)\n"
            "_WM_DATA = np.load(io.BytesIO(base64.b64decode(_WM_NPZ_B64)), allow_pickle=False)\n"
            "EMBEDDED_WORLD_MODEL_PAYLOAD = {\n"
            "    'z_mean': _WM_DATA['z_mean'], 'z_scale': _WM_DATA['z_scale'],\n"
            "    'z_weights': [_WM_DATA[f'z_w_{i}'] for i in range(int(_WM_DATA['z_n_layers']))],\n"
            "    'z_biases': [_WM_DATA[f'z_b_{i}'] for i in range(int(_WM_DATA['z_n_layers']))],\n"
            "    'p_mean': _WM_DATA['p_mean'], 'p_scale': _WM_DATA['p_scale'],\n"
            "    'e_weights': [_WM_DATA[f'e_w_{i}'] for i in range(int(_WM_DATA['e_n_layers']))],\n"
            "    'e_biases': [_WM_DATA[f'e_b_{i}'] for i in range(int(_WM_DATA['e_n_layers']))],\n"
            "    'g_weights': [_WM_DATA[f'g_w_{i}'] for i in range(int(_WM_DATA['g_n_layers']))],\n"
            "    'g_biases': [_WM_DATA[f'g_b_{i}'] for i in range(int(_WM_DATA['g_n_layers']))],\n"
            "}\n"
        )
    return (
        f'"""Kaggle submission for `{policy_key}` (NeurIPS 2026 Smart Buildings)."""\n\n'
        "from __future__ import annotations\n\n"
        "import base64\n"
        "import io\n"
        "import re\n"
        "import sys\n"
        "from collections.abc import Mapping\n"
        "from pathlib import Path\n"
        "from typing import Any\n\n"
        "import numpy as np\n\n"
        "sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'\n\n\n"
        f"{body}{embed_block}\n\n\n"
        "class TransferPolicy(smart_buildings_inference_server.Policy):\n"
        f'    """Kaggle inference-server wrapper around `{base_cls}`."""\n\n'
        "    def __init__(self, building_meta_data, action_spec):\n"
        "        super().__init__(building_meta_data, action_spec)\n"
        "        zone_count = len(building_meta_data['zone_temp_indices'])\n"
        f"        print(f'[{policy_key}] Controlling a building with {{zone_count}} zones', flush=True)\n"
        f"        self._policy = {base_cls}(building_meta_data, action_spec)\n"
        "        self._cont_low = action_spec['continuous_action'].low\n"
        "        self._cont_high = action_spec['continuous_action'].high\n"
        "        self._disc_low = action_spec['discrete_action'].low\n"
        "        self._disc_high = action_spec['discrete_action'].high\n\n"
        "    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:\n"
        "        act = self._policy.get_action(obs)\n"
        "        return {\n"
        "            'continuous_action': np.clip(\n"
        "                act['continuous_action'], self._cont_low, self._cont_high\n"
        "            ).astype(np.float32),\n"
        "            'discrete_action': np.clip(\n"
        "                act['discrete_action'], self._disc_low, self._disc_high\n"
        "            ).astype(np.int32),\n"
        "        }\n\n\n"
        "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(\n"
        "    competition_data_folder=COMPETITION_DATA_FOLDER,\n"
        ")\n"
    )


def build_notebook_json(code: str, markdown_header: str | None = None) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    if markdown_header:
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [ln + "\n" for ln in markdown_header.splitlines()],
            }
        )
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in code.splitlines()],
        }
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", choices=sorted(EXPORTABLE_CHAIN), default="v4_arctic_heat")
    ap.add_argument("--format", choices=["ipynb", "py"], default="ipynb")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--markdown-file", type=Path, default=None, help="Optional Cell 0 NeurIPS Markdown file.")
    args = ap.parse_args()

    code = build_kaggle_script(args.policy)
    md_header: str | None = None
    if args.markdown_file is not None:
        md_header = args.markdown_file.read_text(encoding="utf-8")
    elif args.policy in NEURIPS_MARKDOWN_HEADERS:
        md_header = NEURIPS_MARKDOWN_HEADERS[args.policy]

    out = args.output or (DEFAULT_OUT_DIR / f"submit_{args.policy}.{args.format}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "ipynb":
        out.write_text(json.dumps(build_notebook_json(code, markdown_header=md_header), indent=2), encoding="utf-8")
    else:
        out.write_text(code, encoding="utf-8")
    print(
        f"Exported `{args.policy}` -> {out} "
        f"({len(code.splitlines())} lines of code, markdown_cell0={md_header is not None})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

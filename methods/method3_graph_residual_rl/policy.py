"""Method 3: Topology-Agnostic Heterogeneous GNN Residual RL Policy.

Inspired by:
  - HVAC-GRACE (Berkes, Vakalis, Rolnick, Bengio): Heterogeneous Graph Neural
    Network Policies for Zero-Shot Transfer across arbitrary building layouts.
  - Residual Reinforcement Learning for Safe Building HVAC Control:
    Learns bounded neural residual corrections on top of a physics base
    controller (Method 1 PhysicsG36), initialized at zero residual so step 0
    is already safe and competitive.

Architecture (384 parameters, strictly permutation- & size-invariant):
  1. Zone Encoder (V x 9 -> V x 8): shared across all zones, uses local thermal
     error, temperature velocity dT/dt, OAT delta, floor-plan perimeter exposure,
     occupancy, and cyclical time / pre-conditioning signals.
  2. Bottom-Up Message Passing (Zones -> Parent AHU): Mean + Max pooling over
     each AHU's assigned zones (preserving worst-zone outlier signal).
  3. AHU Encoder (K x 22 -> K x 8) -> Plant Global Pooling (1 x 8).
  4. Top-Down Broadcast + Residual Heads:
     - AHU head (16 -> 4): delta_sat, delta_sp, delta_recirc, delta_precond_h
     - Zone head (16 -> 2): delta_damper, delta_reheat
     - Plant head (8 -> 2): delta_water_temp, delta_water_dp
  5. Comfort Safety Shield: prevents negative residuals from weakening recovery
     when any occupied zone exceeds 3.5 K outside its band.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from methods.common_features import BuildingContext
from methods.method1_physics_g36.policy import PhysicsG36Policy

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.npz"

# Weight shapes defining the flat parameter vector (total = 384 params)
PARAM_SHAPES: list[tuple[str, tuple[int, ...]]] = [
    ("W_z1", (9, 8)),
    ("b_z1", (8,)),
    ("W_a1", (22, 8)),
    ("b_a1", (8,)),
    ("W_ahu", (16, 4)),
    ("b_ahu", (4,)),
    ("W_zone", (16, 2)),
    ("b_zone", (2,)),
    ("W_plant", (8, 2)),
    ("b_plant", (2,)),
]
TOTAL_PARAMS = sum(int(np.prod(s)) for _, s in PARAM_SHAPES)


def unpack_params(theta: np.ndarray) -> dict[str, np.ndarray]:
    params: dict[str, np.ndarray] = {}
    offset = 0
    for name, shape in PARAM_SHAPES:
        size = int(np.prod(shape))
        params[name] = theta[offset : offset + size].reshape(shape)
        offset += size
    return params


def init_zero_residual_params(seed: int = 42) -> np.ndarray:
    """Xavier-init hidden layers, zero-init output heads so step 0 == base policy."""
    rng = np.random.default_rng(seed)
    chunks = []
    for name, shape in PARAM_SHAPES:
        if name in ("W_z1", "W_a1"):
            fan_in, fan_out = shape
            scale = np.sqrt(2.0 / (fan_in + fan_out)) * 0.5
            chunks.append(rng.normal(0.0, scale, size=shape).ravel())
        else:
            chunks.append(np.zeros(shape, dtype=np.float64).ravel())
    return np.concatenate(chunks).astype(np.float64)


class GraphResidualRLPolicy:
    """Topology-Agnostic 3-Tier Heterogeneous GNN Residual Policy (Zero-Shot)."""

    name = "method3_graph_residual_rl"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        theta: np.ndarray | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        self.ctx = BuildingContext(building_meta_data, action_spec)
        self.base_policy = PhysicsG36Policy(building_meta_data, action_spec)

        if theta is not None:
            self.theta = np.asarray(theta, dtype=np.float64)
        else:
            wpath = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
            if wpath.exists():
                data = np.load(wpath)
                self.theta = np.asarray(data["theta"], dtype=np.float64)
            else:
                self.theta = init_zero_residual_params()

        self.params = unpack_params(self.theta)
        self._prev_temps: np.ndarray | None = None

        # Precompute zone -> parent AHU index array for fast vectorized message passing
        self._zone_parent_ahu = np.array(
            [z["ahu_pos"] for z in self.ctx.all_zones], dtype=np.int64
        )

    def _forward_gnn(
        self,
        zone_temps: np.ndarray,
        lo_band: np.ndarray,
        hi_band: np.ndarray,
        oat_k: float,
        hour: float,
        day: int,
        occ: float,
        hrs_to_start: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run 3-tier heterogeneous graph forward pass.

        Returns:
            ahu_res:   (K, 4) -> [d_sat, d_sp, d_recirc, d_precond_h]
            zone_res:  (V, 2) -> [d_damper, d_reheat]
            plant_res: (2,)   -> [d_water_temp, d_water_dp]
        """
        ctx = self.ctx
        p = self.params
        V = ctx.num_zones
        K = ctx.num_ahus

        if self._prev_temps is None:
            dT = np.zeros(V, dtype=np.float64)
        else:
            dT = np.clip(zone_temps - self._prev_temps, -3.0, 3.0)
        self._prev_temps = zone_temps.copy()

        heat_err = np.clip((lo_band - zone_temps) / 5.0, -2.0, 4.0)
        cool_err = np.clip((zone_temps - hi_band) / 5.0, -2.0, 4.0)
        oat_diff = np.clip((oat_k - zone_temps) / 25.0, -3.0, 3.0)
        is_occ = 1.0 if occ > 1e-6 else 0.0
        hod_rad = 2.0 * np.pi * (hour / 24.0)
        sin_h = np.sin(hod_rad)
        cos_h = np.cos(hod_rad)
        hrs_norm = min(hrs_to_start, 6.0) / 3.0

        # 1) Zone node features (V, 9)
        X_z = np.empty((V, 9), dtype=np.float64)
        X_z[:, 0] = heat_err
        X_z[:, 1] = cool_err
        X_z[:, 2] = dT
        X_z[:, 3] = oat_diff
        X_z[:, 4] = ctx.z_perim_frac
        X_z[:, 5] = is_occ
        X_z[:, 6] = sin_h
        X_z[:, 7] = cos_h
        X_z[:, 8] = hrs_norm

        h_z = np.tanh(X_z @ p["W_z1"] + p["b_z1"])  # (V, 8)

        # 2) Bottom-up message passing: Zone -> AHU (mean + max pooling)
        elec_price_c, carbon_kg = ctx.get_tou_price_and_carbon(hour, day)
        oat_norm = np.clip((oat_k - 293.15) / 25.0, -3.0, 3.0)
        price_norm = (elec_price_c - 18.0) / 4.0
        carbon_norm = (carbon_kg - 95.0) / 10.0

        X_a = np.zeros((K, 22), dtype=np.float64)
        for ahu in ctx.ahus:
            k = ahu["ahu_pos"]
            z_ids = ahu["zone_indices"]
            if z_ids:
                hz_sub = h_z[z_ids]
                X_a[k, :8] = np.mean(hz_sub, axis=0)
                X_a[k, 8:16] = np.max(hz_sub, axis=0)
                X_a[k, 16] = float(np.max(np.maximum(0.0, heat_err[z_ids])))
                X_a[k, 17] = float(np.max(np.maximum(0.0, cool_err[z_ids])))
            X_a[k, 18] = oat_norm
            X_a[k, 19] = price_norm
            X_a[k, 20] = carbon_norm
            X_a[k, 21] = hrs_norm

        h_a = np.tanh(X_a @ p["W_a1"] + p["b_a1"])  # (K, 8)

        # 3) Global plant aggregation (mean over AHUs)
        h_g = np.mean(h_a, axis=0)  # (8,)

        # 4) Top-down broadcast + bounded residual heads
        hg_broad_a = np.broadcast_to(h_g, (K, 8))
        ahu_in = np.concatenate([h_a, hg_broad_a], axis=1)  # (K, 16)
        ahu_raw = np.tanh(ahu_in @ p["W_ahu"] + p["b_ahu"])  # (K, 4)

        ha_parent = h_a[self._zone_parent_ahu]  # (V, 8)
        zone_in = np.concatenate([h_z, ha_parent], axis=1)  # (V, 16)
        zone_raw = np.tanh(zone_in @ p["W_zone"] + p["b_zone"])  # (V, 2)

        plant_raw = np.tanh(h_g @ p["W_plant"] + p["b_plant"])  # (2,)

        return ahu_raw, zone_raw, plant_raw

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        ctx = self.ctx
        hour, day = ctx.get_hour_and_day(obs)
        occ = ctx.get_occupancy(obs)
        oat_k = ctx.get_oat_k(obs)
        zone_temps = ctx.get_zone_temps_k(obs)

        is_weekday = day < 5
        in_work = is_weekday and (ctx.morning_start_hour <= hour < ctx.evening_start_hour)
        hrs_to_start = ctx.time_until_next_work_start_hours(hour, day)
        fb_lo, fb_hi = (ctx.comfort_low, ctx.comfort_high) if in_work else (ctx.eco_low, ctx.eco_high)
        lo_band, hi_band = ctx.get_zone_bands_k(obs, fb_lo, fb_hi)

        # Always run GNN forward to keep dT velocity state updated
        ahu_raw, zone_raw, plant_raw = self._forward_gnn(
            zone_temps, lo_band, hi_band, oat_k, hour, day, occ, hrs_to_start
        )

        # Allow GNN to modulate base policy's pre-conditioning lead time via ahu_raw[:, 3]
        # (mean across AHUs adjusts precond sensitivity dynamically by climate/building)
        precond_scale = float(np.clip(1.0 + 0.6 * np.mean(ahu_raw[:, 3]), 0.35, 1.85))
        self.base_policy.precond_heat_rate = 0.20 * precond_scale
        self.base_policy.precond_cool_rate = 0.16 * precond_scale

        action = self.base_policy.get_action(obs)
        cont = action["continuous_action"].copy()
        disc = action["discrete_action"].copy()

        # If completely shut off (unoccupied idle), keep exact zero-cost shutoff!
        if not np.any(disc):
            return {"continuous_action": cont, "discrete_action": disc}

        # Apply bounded GNN residual corrections to active AHUs, zones, and HWP
        is_occ = occ > 1e-6
        for ahu in ctx.ahus:
            k = ahu["ahu_pos"]
            if disc[ahu["discrete_idx"]] == 0:
                continue

            z_ids = ahu["zone_indices"]
            zt = zone_temps[z_ids]
            worst_dev = float(np.max(np.maximum(0.0, np.maximum(lo_band[z_ids] - zt, zt - hi_band[z_ids]))))
            # Safety Shield: attenuate residual smoothly if any occupied zone > 3.5K out of band
            safety_scale = 0.25 if (is_occ and worst_dev > 3.5) else 1.0

            # Residual on supply air temperature (±0.50 norm)
            d_sat = 0.50 * safety_scale * float(ahu_raw[k, 0])
            cont[ahu["temp_act_idx"]] = np.float32(np.clip(cont[ahu["temp_act_idx"]] + d_sat, -1.0, 1.0))

            # Residual on static pressure (±0.45 norm)
            if ahu["pressure_act_idx"] is not None:
                d_sp = 0.45 * safety_scale * float(ahu_raw[k, 1])
                cont[ahu["pressure_act_idx"]] = np.float32(np.clip(cont[ahu["pressure_act_idx"]] + d_sp, -1.0, 1.0))

            # Residual on recirculation (±0.35 norm)
            if ahu["recirc_act_idx"] is not None:
                d_rec = 0.35 * safety_scale * float(ahu_raw[k, 2])
                cont[ahu["recirc_act_idx"]] = np.float32(np.clip(cont[ahu["recirc_act_idx"]] + d_rec, -1.0, 1.0))

            # Per-zone damper & reheat residuals (±0.35 norm)
            for z in ahu["zones"]:
                zi = z["global_z_idx"]
                if z["damper_act_idx"] is not None:
                    d_dm = 0.35 * safety_scale * float(zone_raw[zi, 0])
                    cont[z["damper_act_idx"]] = np.float32(np.clip(cont[z["damper_act_idx"]] + d_dm, -1.0, 1.0))
                if z["reheat_act_idx"] is not None:
                    # Only apply reheat residual if HWP is actually running
                    if 0 <= ctx.water_discrete_idx < ctx.n_discrete and disc[ctx.water_discrete_idx] == 1:
                        d_rh = 0.35 * safety_scale * float(zone_raw[zi, 1])
                        cont[z["reheat_act_idx"]] = np.float32(np.clip(cont[z["reheat_act_idx"]] + d_rh, -1.0, 1.0))

        # Global HWP residuals (only when HWP is ON)
        if 0 <= ctx.water_discrete_idx < ctx.n_discrete and disc[ctx.water_discrete_idx] == 1:
            if ctx.water_temp_idx is not None:
                cont[ctx.water_temp_idx] = np.float32(
                    np.clip(cont[ctx.water_temp_idx] + 0.40 * float(plant_raw[0]), -1.0, 1.0)
                )
            if ctx.water_dp_idx is not None:
                cont[ctx.water_dp_idx] = np.float32(
                    np.clip(cont[ctx.water_dp_idx] + 0.40 * float(plant_raw[1]), -1.0, 1.0)
                )

        return {"continuous_action": cont, "discrete_action": disc}

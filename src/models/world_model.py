"""Hybrid Grey-Box + Neural Residual Graph Thermal World Model (pure-NumPy inference).

Architecture (building-invariant / zero-shot across arbitrary zone counts V and AHU counts K):
1. Zone Thermal Model:
   - Grey-Box base: 5-param Backward-Euler EKF (`OnlineZoneSysID`) predicts linear physics `dT_phys`.
   - Zone Residual MLP: shared weights across all zones, taking 16 building-invariant features
     (including `T_z - T_ahu_mean` inter-zone coupling, `ema_4h - T_z` slab thermal lag,
     log RLS params, and actuation) to predict non-linear residual `dT_res`.
2. Building Power Model:
   - Aggregates AHU/Plant flow, fan power proxies, cooling load, and reheat load to predict
     Electricity [W] and Natural Gas [W] for exact TOU + Carbon cost evaluation in MPC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.features.online_sysid import COIL_WATER_TO_AIR_RATIO, VAV_MAX_DISCHARGE_K


def _mlp_forward_batch(
    x: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
) -> np.ndarray:
    """Vectorized pure-NumPy MLP forward pass with tanh hidden activations.

    Args:
        x: (..., F) float32/float64 input features.
    Returns:
        (..., out_dim) float64 predictions.
    """
    h = (x - mean) / np.maximum(scale, 1e-6)
    for idx, (w, b) in enumerate(zip(weights, biases)):
        h = h @ w + b
        if idx < len(weights) - 1:
            h = np.tanh(h)
    return h


class GraphThermalWorldModel:
    """Pure-NumPy inference wrapper for Zone Residual + Electricity + Gas MLPs."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.z_mean: np.ndarray = np.asarray(payload["z_mean"], dtype=np.float64)
        self.z_scale: np.ndarray = np.asarray(payload["z_scale"], dtype=np.float64)
        self.z_weights: list[np.ndarray] = [np.asarray(w, dtype=np.float64) for w in payload["z_weights"]]
        self.z_biases: list[np.ndarray] = [np.asarray(b, dtype=np.float64) for b in payload["z_biases"]]

        self.p_mean: np.ndarray = np.asarray(payload["p_mean"], dtype=np.float64)
        self.p_scale: np.ndarray = np.asarray(payload["p_scale"], dtype=np.float64)
        self.e_weights: list[np.ndarray] = [np.asarray(w, dtype=np.float64) for w in payload["e_weights"]]
        self.e_biases: list[np.ndarray] = [np.asarray(b, dtype=np.float64) for b in payload["e_biases"]]
        self.g_weights: list[np.ndarray] = [np.asarray(w, dtype=np.float64) for w in payload["g_weights"]]
        self.g_biases: list[np.ndarray] = [np.asarray(b, dtype=np.float64) for b in payload["g_biases"]]

    @classmethod
    def from_npz(cls, path: str | Path) -> GraphThermalWorldModel:
        data = np.load(path, allow_pickle=False)
        n_z_layers = int(data["z_n_layers"])
        n_e_layers = int(data["e_n_layers"])
        n_g_layers = int(data["g_n_layers"])
        payload = {
            "z_mean": data["z_mean"],
            "z_scale": data["z_scale"],
            "z_weights": [data[f"z_w_{i}"] for i in range(n_z_layers)],
            "z_biases": [data[f"z_b_{i}"] for i in range(n_z_layers)],
            "p_mean": data["p_mean"],
            "p_scale": data["p_scale"],
            "e_weights": [data[f"e_w_{i}"] for i in range(n_e_layers)],
            "e_biases": [data[f"e_b_{i}"] for i in range(n_e_layers)],
            "g_weights": [data[f"g_w_{i}"] for i in range(n_g_layers)],
            "g_biases": [data[f"g_b_{i}"] for i in range(n_g_layers)],
        }
        return cls(payload)

    def save_npz(self, path: str | Path) -> None:
        arrays: dict[str, Any] = {
            "z_mean": self.z_mean,
            "z_scale": self.z_scale,
            "z_n_layers": np.array(len(self.z_weights), dtype=np.int32),
            "p_mean": self.p_mean,
            "p_scale": self.p_scale,
            "e_n_layers": np.array(len(self.e_weights), dtype=np.int32),
            "g_n_layers": np.array(len(self.g_weights), dtype=np.int32),
        }
        for i, (w, b) in enumerate(zip(self.z_weights, self.z_biases)):
            arrays[f"z_w_{i}"] = w
            arrays[f"z_b_{i}"] = b
        for i, (w, b) in enumerate(zip(self.e_weights, self.e_biases)):
            arrays[f"e_w_{i}"] = w
            arrays[f"e_b_{i}"] = b
        for i, (w, b) in enumerate(zip(self.g_weights, self.g_biases)):
            arrays[f"g_w_{i}"] = w
            arrays[f"g_b_{i}"] = b
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)

    def predict_zone_step_batch(
        self,
        temps_k: np.ndarray,
        oat_k: np.ndarray,
        sa_k: np.ndarray,
        d_temps_prev: np.ndarray,
        ema_4h_k: np.ndarray,
        theta: np.ndarray,
        fr: np.ndarray,
        reh: np.ndarray,
        water_k: np.ndarray,
        running: np.ndarray,
        comfort_now: np.ndarray,
    ) -> np.ndarray:
        """Predict next-step zone temperatures for `(B, V)` candidates in parallel.

        Args:
            temps_k: (B, V) current zone temperatures [K].
            oat_k: (B, 1) outdoor air temperature [K].
            sa_k: (B, 1) supply air temperature [K].
            d_temps_prev: (B, V) previous 5-min temperature change [K].
            ema_4h_k: (B, V) 4h EMA slab temperature proxy [K].
            theta: (V, 5) OnlineZoneSysID parameters.
            fr: (B, V) normalized VAV flow ratios.
            reh: (B, V) reheat valve positions in [0, 1].
            water_k: (B, 1) hot water supply temperature [K].
            running: (B, 1) binary float (0.0 or 1.0) AHU running flag.
            comfort_now: (B, 1) binary float (0.0 or 1.0) comfort schedule flag.

        Returns:
            next_temps_k: (B, V) predicted temperatures at t+1 [K].
        """
        B, V = temps_k.shape
        run_f = running
        c_f = comfort_now

        raw_reh = COIL_WATER_TO_AIR_RATIO * np.clip(reh, 0.0, 1.0) * np.maximum(0.0, water_k - sa_k)
        cap_reh = fr * np.maximum(0.0, VAV_MAX_DISCHARGE_K - sa_k)
        phi_1 = np.minimum(raw_reh, cap_reh) * run_f
        phi_2 = oat_k - temps_k

        th0 = theta[None, :, 0]
        th1 = theta[None, :, 1]
        th2 = theta[None, :, 2]
        th3 = theta[None, :, 3]
        th4 = theta[None, :, 4]

        fr_act = fr * run_f
        imp_denom = 1.0 + th0 * fr_act
        pred_dz_phys = (
            th0 * fr_act * (sa_k - temps_k)
            + th1 * phi_1
            + th2 * phi_2
            + th3 * (1.0 - c_f)
            + th4 * c_f
        ) / imp_denom

        t_ahu_mean = np.mean(temps_k, axis=1, keepdims=True)
        feats = np.empty((B, V, 16), dtype=np.float64)
        feats[:, :, 0] = temps_k - 295.0
        feats[:, :, 1] = temps_k - oat_k
        feats[:, :, 2] = (temps_k - sa_k) * run_f
        feats[:, :, 3] = temps_k - t_ahu_mean
        feats[:, :, 4] = np.clip(d_temps_prev, -3.0, 3.0)
        feats[:, :, 5] = ema_4h_k - temps_k
        feats[:, :, 6] = np.log(np.clip(th0, 0.05, 10.0))
        feats[:, :, 7] = np.log(np.clip(th1, 0.05, 10.0))
        feats[:, :, 8] = np.log(np.clip(th2, 1e-4, 0.2))
        feats[:, :, 9] = th3
        feats[:, :, 10] = th4
        feats[:, :, 11] = fr_act
        feats[:, :, 12] = reh * run_f
        feats[:, :, 13] = phi_1
        feats[:, :, 14] = run_f
        feats[:, :, 15] = c_f

        res_dz = _mlp_forward_batch(
            feats.reshape(B * V, 16), self.z_mean, self.z_scale, self.z_weights, self.z_biases
        ).reshape(B, V)
        res_dz = np.clip(res_dz, -0.60, 0.60)
        return temps_k + np.clip(pred_dz_phys + res_dz, -4.0, 4.0)

    def predict_power_batch(self, power_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict Electricity [W] and Natural Gas [W] for `(B, 12)` power features."""
        elec_w = _mlp_forward_batch(
            power_feats, self.p_mean, self.p_scale, self.e_weights, self.e_biases
        ).ravel()
        gas_w = _mlp_forward_batch(
            power_feats, self.p_mean, self.p_scale, self.g_weights, self.g_biases
        ).ravel()
        return np.maximum(0.0, elec_w), np.maximum(0.0, gas_w)

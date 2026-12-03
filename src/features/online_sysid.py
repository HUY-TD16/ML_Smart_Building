"""Online System Identification (RLS) for zero-shot per-zone thermal dynamics.

Matches the exact implicit/explicit discretization of `SimulatorFlexibleGeometries`:
  1. Air stream is solved implicitly (Backward Euler) against end-of-step `T_{z,t+1}`:
         q_air ~ flow_ratio * (T_sa - T_{z,t+1})
  2. Reheat coil is applied explicitly in `input_q` with the 308.15 K discharge cap:
         q_reh ~ min(COIL_RATIO * reheat * (T_w - T_sa), flow_ratio * (308.15 - T_sa))
  3. Envelope loss + bimodal internal gains (`comfort_mode_now` 20% standby vs 100% day):
         q_env + q_int ~ theta_3 * (T_oat - T_{z,t}) + theta_4 * (1 - c_mode) + theta_5 * c_mode

Uses convex prior-precision leakage `P <- (1 - beta) * P_post + beta * P_0`, which
mathematically guarantees `beta * P_0 <= P_t <= P_0` (strictly SPD, zero covariance
windup on unexcited axes such as `reheat=0` in tropical climates) for infinite horizons.
"""

from __future__ import annotations

import numpy as np

VAV_MAX_DISCHARGE_K: float = 308.15     # 35 C VAV reheat coil discharge cap in `vav.py`
COIL_WATER_TO_AIR_RATIO: float = 0.233  # Nominal C_water_max / C_air_max (561.6 / 2412 W/K)
MEAS_NOISE_VAR: float = 0.0025          # (0.05 K)^2 5-min zone spatial discretization variance


class OnlineZoneSysID:
    """Vectorized 5-parameter SPD Extended Kalman Filter for `n_zones` rooms."""

    def __init__(
        self,
        n_zones: int,
        leakage_active: float = 0.0015,
        leakage_idle: float = 0.0005,
    ) -> None:
        self.n_zones = int(n_zones)
        self.beta_active = float(leakage_active)
        self.beta_idle = float(leakage_idle)

        # Parameters per zone (n_zones, 5):
        #   theta_0: air-side gain G_air_max * dt / C_z  (~0.6 large room .. ~6.0 tiny 20m^2 room)
        #   theta_1: reheat coil gain                    (~0.6 large room .. ~6.0 tiny 20m^2 room)
        #   theta_2: envelope loss UA_z * dt / C_z       [1/step]
        #   theta_3: standby/night bias (c_mode == 0)    [K/step]
        #   theta_4: occupied/day internal gain bias     [K/step]
        self.theta_prior = np.array([1.10, 1.10, 0.004, 0.01, 0.08], dtype=np.float64)
        self.theta = np.tile(self.theta_prior, (self.n_zones, 1))  # (n_zones, 5)

        p0_diag = np.array([2.5, 2.5, 0.005, 0.08, 0.08], dtype=np.float64)
        self.P0 = np.diag(p0_diag)                                 # (5, 5) SPD prior covariance
        self.P = np.tile(self.P0, (self.n_zones, 1, 1))            # (n_zones, 5, 5)

        self.n_updates = np.zeros(self.n_zones, dtype=np.int32)
        self.n_active_updates = np.zeros(self.n_zones, dtype=np.int32)

    def reset(self) -> None:
        self.theta[:] = self.theta_prior
        self.P[:] = self.P0
        self.n_updates.fill(0)
        self.n_active_updates.fill(0)

    def update(
        self,
        prev_temps_k: np.ndarray,
        curr_temps_k: np.ndarray,
        prev_flow_ratios: np.ndarray,
        prev_reheats: np.ndarray,
        prev_sa_k: float,
        prev_water_k: float,
        prev_oat_k: float | None,
        prev_running: bool,
        prev_comfort_mode: bool,
    ) -> None:
        """Update per-zone 5-parameter model from transition `t-1 -> t`."""
        if self.n_zones == 0:
            return

        dz = curr_temps_k - prev_temps_k
        if not np.all(np.isfinite(dz)) or np.any(np.abs(dz) > 12.0):
            return

        c_flag = 1.0 if prev_comfort_mode else 0.0
        phi_2 = (
            (prev_oat_k - prev_temps_k)
            if (prev_oat_k is not None and np.isfinite(prev_oat_k))
            else np.zeros(self.n_zones, dtype=np.float64)
        )
        phi_3 = np.full(self.n_zones, 1.0 - c_flag, dtype=np.float64)
        phi_4 = np.full(self.n_zones, c_flag, dtype=np.float64)

        if prev_running:
            fr = np.clip(prev_flow_ratios, 0.0, 2.5)
            raw_reh = COIL_WATER_TO_AIR_RATIO * np.clip(prev_reheats, 0.0, 1.0) * max(0.0, prev_water_k - prev_sa_k)
            cap_reh = fr * max(0.0, VAV_MAX_DISCHARGE_K - prev_sa_k)
            phi_1 = np.minimum(raw_reh, cap_reh)
            imp_denom = 1.0 + self.theta[:, 0] * fr
            num = (
                self.theta[:, 0] * fr * (prev_sa_k - prev_temps_k)
                + self.theta[:, 1] * phi_1
                + self.theta[:, 2] * phi_2
                + self.theta[:, 3] * phi_3
                + self.theta[:, 4] * phi_4
            )
            pred_dz = num / imp_denom
            # Exact noise-free analytical Jacobian H = d(pred_dz)/d(theta) of Backward-Euler PDE!
            h_0 = fr * (prev_sa_k - prev_temps_k - pred_dz) / imp_denom
            H = np.stack([h_0, phi_1 / imp_denom, phi_2 / imp_denom, phi_3 / imp_denom, phi_4 / imp_denom], axis=1)
            beta = self.beta_active
        else:
            H = np.stack([
                np.zeros(self.n_zones, dtype=np.float64),
                np.zeros(self.n_zones, dtype=np.float64),
                phi_2,
                phi_3,
                phi_4,
            ], axis=1)
            pred_dz = np.einsum("zi,zi->z", H, self.theta)
            beta = self.beta_idle

        # EKF / RLS measurement update (Sherman-Morrison guarantees 0 < P_post <= P)
        P_h = np.einsum("zij,zj->zi", self.P, H)
        denom = MEAS_NOISE_VAR + np.einsum("zi,zi->z", H, P_h)
        K = P_h / denom[:, None]
        self.theta += K * (dz - pred_dz)[:, None]

        # Convex covariance leakage + variance-weighted Bayesian prior anchor:
        # Excited axes have P_post << P0 (zero bias); unexcited/collinear axes stay anchored to theta_prior!
        # Convex covariance leakage (strictly preserves beta * P0 <= P_t <= P0, zero windup).
        # Only pull truly unexcited axes (unexcited_ratio > 0.85, e.g. reheat=0 all summer) toward learned air gain!
        P_post = self.P - np.einsum("zi,zj->zij", K, P_h)
        diag_idx = np.arange(5)
        unexcited_ratio = np.clip(P_post[:, diag_idx, diag_idx] / np.diag(self.P0)[None, :], 0.0, 1.0)
        copy_0_to_1 = (unexcited_ratio[:, 1] > 0.85) & (unexcited_ratio[:, 0] < 0.25)
        copy_1_to_0 = (unexcited_ratio[:, 0] > 0.85) & (unexcited_ratio[:, 1] < 0.25)
        self.theta[copy_0_to_1, 1] += 0.02 * (self.theta[copy_0_to_1, 0] - self.theta[copy_0_to_1, 1])
        self.theta[copy_1_to_0, 0] += 0.02 * (self.theta[copy_1_to_0, 1] - self.theta[copy_1_to_0, 0])

        self.P = (1.0 - beta) * P_post + beta * self.P0
        self.P = 0.5 * (self.P + np.swapaxes(self.P, 1, 2))

        # Project parameters onto physically valid domain
        # Wide [0.05, 10.0] range covers both 300 m^2 halls (~0.4) and 15 m^2 closets (~7.5)
        self.theta[:, 0] = np.clip(self.theta[:, 0], 0.05, 10.0)
        self.theta[:, 1] = np.clip(self.theta[:, 1], 0.05, 10.0)
        self.theta[:, 2] = np.clip(self.theta[:, 2], 0.0, 0.06)
        self.theta[:, 3] = np.clip(self.theta[:, 3], -0.40, 0.50)
        self.theta[:, 4] = np.clip(self.theta[:, 4], -0.20, 0.80)

        self.n_updates += 1
        if prev_running:
            self.n_active_updates += 1

    def predict_free_drift(
        self, temps_k: np.ndarray, oat_k: float | None, comfort_mode: bool
    ) -> np.ndarray:
        """Predicted 1-step free-float temperature drift [K/step] when AHU is OFF."""
        bias = self.theta[:, 4] if comfort_mode else self.theta[:, 3]
        if oat_k is not None and np.isfinite(oat_k):
            return self.theta[:, 2] * (oat_k - temps_k) + bias
        return bias.copy()

    def confidence_weights(self, min_active: int = 6, full_active: int = 20) -> np.ndarray:
        """Smooth [0, 1] confidence weight per zone based on active RLS updates."""
        span = float(max(1, full_active - min_active))
        return np.clip((self.n_active_updates.astype(np.float64) - min_active) / span, 0.0, 1.0)

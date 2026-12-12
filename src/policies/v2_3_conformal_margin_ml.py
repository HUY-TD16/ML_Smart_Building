"""Plan V2 — Stage 2.3: Nightly Batch ML #1 — Asymmetric Split-Conformal Margin.

Upgrades ``V2_2FinishLockEODShutoffPolicy`` with episode-adaptive Asymmetric
Split-Conformal Quantile calibration:
- Collects signed 1-step occupied residuals (``reading - pred``) in a 7-day
  rolling buffer (``ML_BUFFER_MAX = 2016``).
- Every midnight (``ML_WARMUP_STEPS = 288``, ``ML_REFIT_EVERY = 288``), fits
  separate empirical upper/lower quantiles (``CONFORMAL_QUANTILE = 0.94``,
  ``CONFORMAL_SCALE = 1.15``) and blends them with ``v10_margin``
  (``CONFORMAL_BLEND = 0.60``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v2_2_finish_lock_eod_shutoff import V2_2FinishLockEODShutoffPolicy


class V2_3ConformalMarginMLPolicy(V2_2FinishLockEODShutoffPolicy):
    """Stage 2.3: V10 Foundation + Nightly Asymmetric Split-Conformal Quantile ML."""

    name: str = "v2_3_conformal_margin_ml"

    ML_WARMUP_STEPS: int = 288
    ML_REFIT_EVERY: int = 288
    ML_BUFFER_MAX: int = 2016
    CONFORMAL_QUANTILE: float = 0.94
    CONFORMAL_BLEND: float = 0.60
    CONFORMAL_MIN_SAMPLES: int = 96
    CONFORMAL_SCALE: float = 1.15

    def reset(self) -> None:
        super().reset()
        self.ml_next_fit_step = self.ML_WARMUP_STEPS
        self.buf_occ_err: list[np.ndarray] = []
        self.conf_lo_margin: np.ndarray | None = None
        self.conf_hi_margin: np.ndarray | None = None

    def _fit_batch_ml_models(self) -> None:
        """Nightly Batch-ML refit: Asymmetric Split-Conformal Quantiles."""
        if len(self.buf_occ_err) >= self.CONFORMAL_MIN_SAMPLES:
            errs = np.asarray(self.buf_occ_err, dtype=float)
            q_cold = np.quantile(np.maximum(-errs, 0.0), self.CONFORMAL_QUANTILE, axis=0) * self.CONFORMAL_SCALE
            q_hot = np.quantile(np.maximum(errs, 0.0), self.CONFORMAL_QUANTILE, axis=0) * self.CONFORMAL_SCALE
            self.conf_lo_margin = np.clip(q_cold, self.MIN_MARGIN_FLOOR, self.MAX_MARGIN)
            self.conf_hi_margin = np.clip(q_hot, self.MIN_MARGIN_FLOOR, self.MAX_MARGIN)

    def _observe(self, reading: np.ndarray) -> None:
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)

        old_seen = self.seen
        curr_delta = np.zeros(self.nz) if old_seen is None else (reading - old_seen)

        if old_seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(old_seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]

            # Collect signed occupied prediction residuals for Split-Conformal ML
            if record[3] and not changed:
                self.buf_occ_err.append(error.copy())
                if len(self.buf_occ_err) > self.ML_BUFFER_MAX:
                    del self.buf_occ_err[0]

            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness

            nbr_q = self._nbr_heat(old_seen)
            drive = (
                record[2]
                + record[0] * (record[1] - predicted)
                + self.coupling * (record[4] - predicted)
                + total
                + nbr_q
            )
            self.gain = np.clip(
                self.gain
                + self.GAIN_RATE
                * error
                * (1.0 + self.gain * (record[0] + self.coupling))
                * drive
                / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )

            prev_rec = self.applied[-3] if len(self.applied) >= 3 else None
            prev_p = (
                prev_rec[0] * (prev_rec[1] - old_seen) + prev_rec[2]
                if prev_rec is not None else np.zeros(self.nz)
            )
            out_z = record[5]
            before = np.column_stack((
                np.ones(self.nz),
                np.clip((out_z - old_seen) / 20.0, -5.0, 5.0),
                np.clip(self.arx_prev_delta, -8.0, 8.0),
                np.clip(prev_p / 1000.0, -100.0, 100.0),
                np.full(self.nz, float(record[3])),
            ))
            th = self.arx_theta
            mult = 1.0 + th[:, 1] / 20.0
            g_a = th[:, 5] / 1000.0
            drift_a = np.einsum("ij,ij->i", th[:, :5], before) + self.arx_res
            pred_a = (mult * old_seen + drift_a + g_a * (record[0] * record[1] + record[2])) / (mult + g_a * record[0])
            err_a = np.where(np.isfinite(reading - pred_a), np.minimum(np.abs(reading - pred_a), 2.0), 2.0)
            self.arx_err = 0.94 * self.arx_err + 0.06 * err_a

            end_feat = np.column_stack((
                np.ones(self.nz),
                np.clip((out_z - reading) / 20.0, -5.0, 5.0),
                np.clip(self.arx_prev_delta, -8.0, 8.0),
                np.clip(prev_p / 1000.0, -100.0, 100.0),
                np.full(self.nz, float(record[3])),
                (record[0] * (record[1] - reading) + record[2]) / 1000.0,
            ))
            valid = np.isfinite(end_feat).all(axis=1) & np.isfinite(curr_delta) & (np.abs(curr_delta) <= 8.0)
            if np.any(valid):
                cov = self.arx_cov[valid]
                mag = np.max(np.sum(np.abs(cov), axis=2), axis=1)
                cov *= np.minimum(1.0, 10.0 / np.maximum(mag, 1e-12))[:, None, None]
                px = np.einsum("nij,nj->ni", cov, end_feat[valid])
                den = 0.997 + np.einsum("ni,ni->n", end_feat[valid], px)
                kg = px / np.maximum(den[:, None], 1e-9)
                inn = np.clip(curr_delta[valid] - self.arx_res[valid] - np.einsum("ij,ij->i", th[valid], end_feat[valid]), -2.0, 2.0)
                prop = th[valid] + kg * inn[:, None]
                lo_b = np.zeros_like(prop)
                hi_b = np.ones_like(prop) * np.array([2.0, 10.0, 0.99, 0.0, 2.0, 1.0])
                lo_b[:, 0] = -2.0
                lo_b[:, 3] = -4.0
                lo_b[:, 5] = 0.25 * self.arx_prior[valid]
                hi_b[:, 5] = 4.0 * self.arx_prior[valid]
                prop = np.clip(prop, lo_b, hi_b)
                prop[:, 3] = np.maximum(prop[:, 3], -0.99 * prop[:, 5])
                self.arx_theta[valid] = prop
                upd = (cov - np.einsum("ni,nj->nij", kg, px)) / 0.997
                self.arx_cov[valid] = 0.5 * (upd + upd.transpose(0, 2, 1))
            rem = np.clip(curr_delta - np.einsum("ij,ij->i", self.arx_theta, end_feat), -5.0, 5.0)
            rem = np.where(np.isfinite(rem), rem, self.arx_res)
            self.arx_res = np.clip(0.65 * self.arx_res + 0.35 * rem, -5.0, 5.0)

            raw_resp = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
            self.arx_gate = (
                (self.k >= self.ARX_MIN_STEPS)
                & np.isfinite(raw_resp) & (raw_resp > 0.01)
                & np.isfinite(self.arx_err)
                & (self.arx_err < self.ARX_ERROR_RATIO * np.maximum(self.noise, 0.005))
                & (self.arx_err < self.ARX_MAX_PRIOR_ERR_K)
            )

        self.arx_prev_delta = curr_delta.copy()
        self.arx_curr_delta = curr_delta.copy()
        self.seen = reading.copy()

        if self.k >= self.ml_next_fit_step:
            self._fit_batch_ml_models()
            self.ml_next_fit_step = self.k + self.ML_REFIT_EVERY

    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        eff_noise = np.minimum(self.noise, self.arx_err)

        quiet_factor = np.clip((self.LOW_NOISE_THR - eff_noise) / max(self.LOW_NOISE_THR, 1e-6), 0.0, 1.0)
        adj_base = self.BASE_MARGIN * (1.0 - self.LOW_NOISE_DISCOUNT * quiet_factor) * self.size_scale_m
        v10_margin = np.clip(
            adj_base + self.MARGIN_SIGMA * eff_noise * np.sqrt(self.size_scale_m),
            self.MIN_MARGIN_FLOOR,
            self.MAX_MARGIN,
        )

        # V11 Asymmetric Split-Conformal Margin Blend
        if self.conf_lo_margin is not None and self.conf_hi_margin is not None:
            cb = self.CONFORMAL_BLEND
            margin_lo = (1.0 - cb) * v10_margin + cb * self.conf_lo_margin
            margin_hi = (1.0 - cb) * v10_margin + cb * self.conf_hi_margin
        else:
            margin_lo = v10_margin
            margin_hi = v10_margin

        comfort_low = self.comfort[0] + margin_lo
        comfort_high = self.comfort[1] - margin_hi
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True

            hours_left = max(0.0, self.day_end - hour)
            if self.EOD_SHUTOFF_STEPS > 0 and hours_left <= (self.EOD_SHUTOFF_STEPS / 12.0 + 0.005):
                return idle_low, idle_high, now, False

            n_est = max(float(self.nz), float(self.peak))
            k_req = math.ceil(math.log(self.BAYESIAN_EMPTY_P) / (n_est * math.log(35.0 / 36.0)))
            confirm_h = float(np.clip(k_req / 12.0, 0.25, self.EMPTY_CONFIRM_MAX_H))
            if np.isfinite(count) and count == 0.0 and elapsed >= confirm_h:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
            return low, high, now, True

        wait = self._hours_to_start(hour, day)
        gap_z = np.maximum(0.0, np.maximum(comfort_low - estimate, estimate - comfort_high))
        lead_z = np.clip(
            (self.PREHEAT_ZONE_BASE_H + self.PREHEAT_ZONE_H_PER_K * gap_z) * self.lead_scale,
            self.PREHEAT_MIN_IDLE_WAKE_H,
            self.LEAD_MAX_HOURS,
        )
        active_z = (wait <= lead_z) | (wait <= self.PREHEAT_MIN_IDLE_WAKE_H)
        if np.any(active_z):
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.LEAD_EARLY_BUFFER_STEPS)
            if wait <= self.PREHEAT_FINISH_LOCK_H or self.PREHEAT_POWER_EXP == 1.0:
                frac = min(1.0, 1.0 / steps_left)
            else:
                frac = min(1.0, (1.0 / steps_left) ** self.PREHEAT_POWER_EXP)
            lo_ramp = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low)
            hi_ramp = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high)
            low = np.where(active_z, np.minimum(lo_ramp, comfort_low), idle_low)
            high = np.where(active_z, np.maximum(hi_ramp, comfort_high), idle_high)
            return low, high, now, True
        return idle_low, idle_high, now, False


__all__ = ["V2_3ConformalMarginMLPolicy"]

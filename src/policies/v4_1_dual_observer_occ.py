"""Plan V4 — Stage 4.1 (V14 Milestone): Dual-Observer ARX OccupancySense V5.

Upgrades ``V4MatchedFilterOccSlabEODPolicy`` with:
- Pre-update 2nd-order RLS ARX residual & 70 W sensitivity extraction
  (``_compute_arx_occ_residuals`` called at the top of ``_observe``).
- Masked global & per-AHU median centering (``_v5_center``) and
  inverse-variance fusion (``_v5_fuse``) combining 1-node and ARX observers
  with Consistency Guard and Neighbor Shock Guard inside ``_sense``.
- Retains V4 linear LLR and no-op V6 domino shield hooks (activated in 4.2 & 4.3).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v4_matched_filter_occ_slab_eod import V4MatchedFilterOccSlabEODPolicy


class V4_1DualObserverOccPolicy(V4MatchedFilterOccSlabEODPolicy):
    """Stage 4.1 (V14 Milestone): V4 + Dual-Observer ARX OccupancySense V5."""

    name: str = "v4_1_dual_observer_occ"

    def reset(self) -> None:
        super().reset()
        n = self.nz
        self.arx_innovation: np.ndarray | None = None
        self.arx_sensitivity: np.ndarray | None = None
        self.occ_sigma_1: np.ndarray | None = None
        self.occ_sigma_2: np.ndarray | None = None
        self.samples_arx: list[float] = []
        self.occ_rel_step = np.full(n, -10 ** 6, dtype=np.int64)
        self._nbr_adj = (self.nbr_G > 0.0) if self.nbr_G is not None else np.zeros((n, n), dtype=bool)

    def _compute_arx_occ_residuals(self, reading: np.ndarray) -> None:
        """Compute 1-step ARX residual & person heat sensitivity BEFORE _observe mutates ARX state."""
        self.arx_innovation = None
        self.arx_sensitivity = None
        if self.seen is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            prev_rec = self.applied[-3] if len(self.applied) >= 3 else None
            prev_p = (
                prev_rec[0] * (prev_rec[1] - self.seen) + prev_rec[2]
                if prev_rec is not None else np.zeros(self.nz)
            )
            out_z = rec[5]
            before = np.column_stack((
                np.ones(self.nz),
                np.clip((out_z - self.seen) / 20.0, -5.0, 5.0),
                np.clip(self.arx_prev_delta, -8.0, 8.0),
                np.clip(prev_p / 1000.0, -100.0, 100.0),
                np.full(self.nz, float(rec[3])),
            ))
            th = self.arx_theta
            mult = 1.0 + th[:, 1] / 20.0
            g_a = th[:, 5] / 1000.0
            drift_a = np.einsum("ij,ij->i", th[:, :5], before) + self.arx_res
            pred_a = (mult * self.seen + drift_a + g_a * (rec[0] * rec[1] + rec[2])) / (mult + g_a * rec[0])
            self.arx_innovation = np.clip(reading - pred_a, -3.0, 3.0)
            self.arx_sensitivity = g_a / np.maximum(mult + g_a * rec[0], 1e-9)

    def _observe(self, reading: np.ndarray) -> None:
        self._compute_arx_occ_residuals(reading)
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

    def _v5_center(self, raw: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        """Subtract global and per-AHU medians, ignoring invalid zones if a mask is supplied."""
        if valid is None:
            surprise = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    surprise[group] = raw[group] - np.median(raw[group])
            return surprise
        if not np.any(valid):
            return np.zeros(self.nz, dtype=float)
        surprise = raw - np.median(raw[valid])
        for group in self.members:
            gm = group[valid[group]]
            if gm.size >= 4:
                surprise[group] = raw[group] - np.median(raw[gm])
        return np.where(valid, surprise, 0.0)

    def _v5_fuse(
        self, p1: np.ndarray, p2: np.ndarray, arx_ok: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse-variance fusion of 1-node observer and 2nd-order RLS ARX observer."""
        mad1 = 1.4826 * float(np.median(np.abs(p1)))
        std1 = np.maximum(self.occ_sigma_1, max(mad1, 0.06))
        w1 = 1.0 / (std1 * std1)
        if np.any(arx_ok):
            mad2 = 1.4826 * float(np.median(np.abs(p2[arx_ok])))
            std2 = np.maximum(self.occ_sigma_2, max(mad2, 0.04))
            w2 = np.where(arx_ok, 1.0 / (std2 * std2), 0.0)
        else:
            w2 = np.zeros(self.nz, dtype=float)
        w_sum = np.maximum(w1 + w2, 1e-12)
        people = (w1 * p1 + w2 * p2) / w_sum
        sigma_fused = np.maximum(self.occ_sigma_p, 1.0 / np.sqrt(w_sum))
        return people, np.clip(sigma_fused, 0.08, 1.20)

    def _v6_mark_released(self, room_cap: np.ndarray) -> None:
        self.released |= (self.departures >= room_cap)

    def _v6_nbr_shield_mult(self) -> np.ndarray:
        return np.ones(self.nz, dtype=float)

    def _v3s_partial_credit(
        self,
        people: np.ndarray,
        sigma_p: np.ndarray,
        slots_left: np.ndarray,
        max_credits: int,
        min_score: float,
        min_z: float,
        sep_ratio: float,
        min_gap_z: float = 0.0,
        max_overshoot: float = 0.48,
    ) -> np.ndarray:
        return super()._v3s_partial_credit(
            people, sigma_p, slots_left, max_credits, min_score, min_z, sep_ratio,
        )

    def _sense(self, obs: np.ndarray) -> None:
        """OccupancySense V5: Dual-Observer (1-node + 2nd-order RLS ARX) Bayesian LLR + Consistency & Neighbor Guards."""
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            self.occ_pending = None
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.arrivals[:] = 0
            self.arrivals_credited = 0
            self.departures[:] = 0
            self.released[:] = False
            self.occ_rel_step[:] = -10 ** 6
            self.leaving = False
            self.day_off = False
            self.occ_pending = None
            return
        self.peak = max(self.peak, count)
        if older is None:
            return

        if self.innovation is not None and self.sensitivity is not None:
            sens1 = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
            if (
                self.k >= 36
                and self.arx_innovation is not None
                and self.arx_sensitivity is not None
            ):
                arx_ok = (
                    np.isfinite(self.arx_innovation)
                    & np.isfinite(self.arx_sensitivity)
                    & (self.arx_sensitivity > 1e-7)
                    & (self.arx_err < 0.15)
                )
            else:
                arx_ok = np.zeros(self.nz, dtype=bool)

            if self.occ_sigma_1 is None:
                self.occ_sigma_1 = np.clip(np.maximum(0.12, self.noise / sens1), 0.06, 1.20)
            if self.occ_sigma_2 is None:
                if np.any(arx_ok):
                    sens2_safe = np.maximum(self.PERSON_W * np.where(arx_ok, self.arx_sensitivity, 1e-3), 1e-9)
                    s2_init = np.clip(np.maximum(0.08, self.arx_err / sens2_safe), 0.04, 1.20)
                    self.occ_sigma_2 = np.where(arx_ok, s2_init, 0.15)
                else:
                    self.occ_sigma_2 = np.full(self.nz, 0.15, dtype=float)
            if self.occ_sigma_p is None:
                self.occ_sigma_p = self.occ_sigma_1.copy()

            sig1 = float(np.median(self.samples)) if len(self.samples) >= 3 else float(
                np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
            )
            sig2 = float(np.median(self.samples_arx)) if len(self.samples_arx) >= 3 else float(
                np.median(self.samples_arx + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
            )
            now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

            if previous == older and now_flag and count > 0.0:
                s1_q = self._v5_center(self.innovation / sens1)
                p1_q = s1_q / max(sig1, 0.25)
                self.occ_sigma_1 = np.clip(0.96 * self.occ_sigma_1 + 0.04 * np.minimum(np.abs(p1_q), 1.5), 0.06, 1.20)
                if np.any(arx_ok):
                    sens2 = np.maximum(self.PERSON_W * self.arx_sensitivity, 1e-9)
                    raw2_q = np.where(arx_ok, self.arx_innovation / sens2, 0.0)
                    s2_q = self._v5_center(raw2_q, arx_ok)
                    p2_q = s2_q / max(sig2, 0.25)
                    sig2_upd = np.clip(0.96 * self.occ_sigma_2 + 0.04 * np.minimum(np.abs(p2_q), 1.5), 0.04, 1.20)
                    self.occ_sigma_2 = np.where(arx_ok, sig2_upd, self.occ_sigma_2)
                else:
                    p2_q = np.zeros(self.nz, dtype=float)
                p_q, _ = self._v5_fuse(p1_q, p2_q, arx_ok)
                self.occ_sigma_p = np.clip(0.96 * self.occ_sigma_p + 0.04 * np.minimum(np.abs(p_q), 1.5), 0.06, 1.20)

            if previous != older:
                self.occ_pending = None
            elif self.occ_pending is not None and not self.day_off and count > 0.0 and not (float(np.mean(arx_ok)) > 0.5):
                p_sign, p_uncred, p_ppl, p_sig = self.occ_pending
                self.occ_pending = None
                ppl_next = self._v3s_surprise(p_sign, p_sig)
                mad_next = 1.4826 * float(np.median(np.abs(ppl_next)))
                if p_sign < 0.0 and np.any(~self.released):
                    check_next = ppl_next[~self.released]
                else:
                    check_next = ppl_next
                if mad_next <= self.OCC_MAX_SPREAD and float(np.max(check_next)) <= float(p_uncred) + 1.5:
                    aligned = (p_ppl >= 0.40) & (ppl_next >= 0.18)
                    mf_bg = np.minimum(0.55, np.maximum(0.0, (p_ppl + 0.50 * ppl_next) / 1.25))
                    ppl_mf = np.where(
                        aligned,
                        (p_ppl + 0.50 * np.minimum(ppl_next, 0.75 * p_ppl)) / 1.25,
                        mf_bg,
                    )
                    sigma_mf = np.maximum(self.occ_sigma_1, 0.08) / math.sqrt(1.25)
                    capacity = self._capacity()
                    if p_sign > 0.0 and not self.leaving:
                        slots = np.maximum(0, capacity - self.arrivals)
                        cr2 = self._v3s_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V3_MF_MIN_SCORE, max(self.OCC_V3_MIN_Z, 3.1), self.OCC_V3_SEP_RATIO,
                            min_gap_z=2.50,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.arrivals += cr2
                            self.arrivals_credited += m2
                    elif p_sign < 0.0:
                        room_cap = self._v3s_room_cap(capacity)
                        slots = np.maximum(0, room_cap - self.departures)
                        cr2 = self._v3s_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V3_MF_MIN_SCORE, max(self.OCC_V3_MIN_Z, 3.1), self.OCC_V3_SEP_RATIO,
                            min_gap_z=2.70,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.departures += cr2
                            self._v6_mark_released(room_cap)

        if previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
            self.occ_pending = None
        if change < 0.0:
            self.leaving = True
        if self.innovation is None or self.sensitivity is None:
            return

        moved = int(round(abs(change)))
        sign = math.copysign(1.0, change)
        sens1 = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
        s1_c = self._v5_center(sign * self.innovation / sens1)
        if (
            self.k >= 36
            and self.arx_innovation is not None
            and self.arx_sensitivity is not None
        ):
            arx_ok = (
                np.isfinite(self.arx_innovation)
                & np.isfinite(self.arx_sensitivity)
                & (self.arx_sensitivity > 1e-7)
                & (self.arx_err < 0.15)
            )
        else:
            arx_ok = np.zeros(self.nz, dtype=bool)
        if np.any(arx_ok):
            sens2 = np.maximum(self.PERSON_W * self.arx_sensitivity, 1e-9)
            raw2 = np.where(arx_ok, sign * self.arx_innovation / sens2, 0.0)
            s2_c = self._v5_center(raw2, arx_ok)
        else:
            s2_c = np.zeros(self.nz, dtype=float)

        if moved == 1 and self.nz >= 3:
            order = np.argsort(s1_c)
            best, second = float(s1_c[order[-1]]), float(s1_c[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(s1_c)))
            low_s, high_s = self.OCC_SIGNATURE_RANGE
            if low_s < best < high_s and best > 8.0 * max(spread, 1e-4) and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
            if float(np.mean(arx_ok)) > 0.8:
                o2 = np.argsort(s2_c)
                b2, sec2 = float(s2_c[o2[-1]]), float(s2_c[o2[-2]])
                sp2 = 1.4826 * float(np.median(np.abs(s2_c[arx_ok])))
                if low_s < b2 < high_s and b2 > 8.0 * max(sp2, 1e-4) and b2 > 3.0 * max(sec2, 0.0):
                    self.samples_arx.append(b2)
                    if len(self.samples_arx) > 400:
                        del self.samples_arx[0]

        max_moved = max(self.OCC_V3_MAX_MOVED, self.nz // 4)
        if self.day_off or moved > max_moved:
            return

        sig1 = float(np.median(self.samples)) if len(self.samples) >= 3 else float(
            np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
        )
        sig2 = float(np.median(self.samples_arx)) if len(self.samples_arx) >= 3 else float(
            np.median(self.samples_arx + [1.0] * self.OCC_V2_PRIOR_WEIGHT)
        )
        p1 = s1_c / max(sig1, 0.25)
        p2 = s2_c / max(sig2, 0.25)
        if self.occ_sigma_1 is None:
            self.occ_sigma_1 = np.clip(np.maximum(0.12, self.noise / sens1), 0.06, 1.20)
        if self.occ_sigma_2 is None:
            self.occ_sigma_2 = np.full(self.nz, 0.15, dtype=float)
        if self.occ_sigma_p is None:
            self.occ_sigma_p = self.occ_sigma_1.copy()

        people, sigma_fused = self._v5_fuse(p1, p2, arx_ok)
        if change < 0.0 and np.any(~self.released):
            check_ppl = people[~self.released]
        else:
            check_ppl = people
        if float(np.max(check_ppl)) > float(moved) + 1.5:
            return
        mad_z = 1.4826 * float(np.median(np.abs(people / np.maximum(sigma_fused, 0.08))))
        if mad_z > self.OCC_V3_MAX_MAD_Z and float(np.max(people / np.maximum(sigma_fused, 0.08))) < 4.5:
            return

        people_cred = np.where(arx_ok & ((p2 < 0.40) | (p1 < 0.0)), np.minimum(people, 0.35), people)
        if self.nbr_G is not None and np.any(self.nbr_G > 0.0):
            nbr_jump = np.maximum(0.0, sign * self.arx_curr_delta) + 0.5 * np.maximum(0.0, sign * self.arx_prev_delta)
            adj_mask = self.nbr_G > 0.0
            max_nbr_jump = np.max(np.where(adj_mask, nbr_jump[None, :], 0.0), axis=1)
            nbr_shock = np.maximum(0.0, max_nbr_jump - 0.30)
            sigma_fused = np.clip(np.sqrt(sigma_fused * sigma_fused + (0.65 * nbr_shock) ** 2), 0.08, 1.50)
            people_cred = np.where(max_nbr_jump > 0.45, np.minimum(people_cred, 0.35), people_cred)

        nbr_mult = self._v6_nbr_shield_mult() if change < 0.0 else None
        if nbr_mult is not None:
            sigma_fused = np.clip(sigma_fused * nbr_mult, 0.08, 1.80)

        capacity = self._capacity()
        if change > 0.0:
            slots = np.maximum(0, capacity - self.arrivals)
            credit = self._v3s_partial_credit(
                people_cred, sigma_fused, slots, moved,
                0.64, 3.40, 1.95,
                min_gap_z=2.50,
            )
            cred_n = int(credit.sum())
            if cred_n > 0:
                self.arrivals += credit
                self.arrivals_credited += cred_n
            if cred_n < moved and not (float(np.mean(arx_ok)) > 0.5):
                rem_ppl1 = np.where(credit > 0, 0.0, p1)
                self.occ_pending = (1.0, moved - cred_n, rem_ppl1, sig1)
            return

        room_cap = self._v3s_room_cap(capacity)
        mad_f = 1.4826 * float(np.median(np.abs(people)))
        if mad_f <= 0.25:
            exact_ok = True
            credit_exact = np.zeros(self.nz, dtype=int)
            occ_lo, occ_hi = self.OCC_ONE
            for zone in range(self.nz):
                if self.released[zone]:
                    continue
                value = float(people_cred[zone])
                if value >= occ_lo:
                    if nbr_mult is not None and nbr_mult[zone] > 1.01 and value < 0.80:
                        exact_ok = False
                        break
                    if value <= occ_hi:
                        credit_exact[zone] = 1
                    elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                        credit_exact[zone] = int(round(value))
                    else:
                        exact_ok = False
                        break
                elif value > self.OCC_GRAY:
                    exact_ok = False
                    break
            if exact_ok and int(credit_exact.sum()) == moved and not np.any(self.departures + credit_exact > room_cap):
                self.departures += credit_exact
                self._v6_mark_released(room_cap)
                return

        slots = np.maximum(0, room_cap - self.departures)
        credit = self._v3s_partial_credit(
            people_cred, sigma_fused, slots, moved,
            0.60, 3.20, 1.85,
            min_gap_z=2.70,
        )
        cred_n = int(credit.sum())
        if cred_n > 0:
            self.departures += credit
            self._v6_mark_released(room_cap)
        if cred_n < moved and not (float(np.mean(arx_ok)) > 0.5):
            rem_ppl1 = np.where(credit > 0, 0.0, p1)
            self.occ_pending = (-1.0, moved - cred_n, rem_ppl1, sig1)


__all__ = ["V4_1DualObserverOccPolicy"]

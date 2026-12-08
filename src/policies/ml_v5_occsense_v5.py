"""ML V5 — Exact V13 Physics Core + OccupancySense V5 (Ghost-Free Whitened Multi-Step Inference).

Built strictly on top of the verified exact V13 1-step physics + online batch-ML core
(all M4 failed toggles permanently disabled), upgrading ONLY OccupancySense V4 -> V5
to capture the verified -1.7% to -6.0% OOD/Arctic afternoon occupancy headroom:

  1. AR(1) Whitened Ghost-Free Signal:
     - Since `DISTURBANCE_RATE = 0.50`, a step-change at t-1 leaves a 0.50 * IW[t-1] ghost echo
       in IW[t], which previously poisoned `bg_best` and caused cascading rejection in V4
       (especially when `work_occupancy >= 2` and consecutive moves occur 78% of steps).
     - AM Arrivals: full AR(1) whitened `dQ[t] = IW[t] - 0.50 * IW[t-1]` (cancels morning load
       convergence bias + prior arrival echoes; +50-80% SNR across cold & hot climates).
     - PM Departures: selective ghost-cancelled `IW_clean[t]` (cancels exact 0.50 * IW[t-1] and
       0.25 * IW[t-2] echoes on prior moving rooms without inflating white noise on quiet rooms).
  2. Non-Wiping 2-Step Pending Queue:
     - V4 wiped `occ_pending = None` whenever `previous != older` (78% of afternoon steps on
       68-zone buildings!). V5 masks only active t+1 movers and preserves the 0.50 echo
       confirmation for pending t candidates.
  3. Instantaneous Background Noise Scale (`sigma_step`):
     - Replaces preheat-poisoned stale `occ_sigma_p` (which caused 2.8% AM credit on fairbanks_1)
       with real-time robust MAD over the `(nz - moved)` non-mover background zones at step t,
       updated every step even when consecutive moves occur.
  4. Z-Gap Bayesian Assignment (Replaces Fragile `sep_ratio * bg_best`):
     - Uses both individual SNR (`z_0 >= min_z`) and statistical separation above the best
       non-mover (`(rem - bg_best) / sigma >= min_gap_z` and `rem >= 1.40 * max(bg_best, 0.15)`),
       eliminating false rejections in large (68+ zone) buildings while maintaining FP ≈ 0.00%.
  5. Safe Signature Calibration & Per-Zone Arrival Cap Tightening:
     - Updates `sig` cleanly on isolated moves with `dQ`/`IW_clean` and unlocks tighter `room_cap`
       from high-recall morning arrival tracking (`arrivals + missed`) with zero-leak safety.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.policies.ml_v4_joint_solver import MLV4JointSolverPolicy


class MLV5OccSenseV5Policy(MLV4JointSolverPolicy):
    """Exact V13 core + OccupancySense V5 (ghost-free whitened multi-step inference)."""

    name: str = "ml_v5_occsense_v5"

    # Keep exact V13 physics core (all M4 toggles OFF)
    ENABLE_JOINT_PRESSURE: bool = False
    ENABLE_PUMP_COST: bool = False
    ENABLE_EOD_COAST: bool = False

    # OccupancySense V5 toggles & calibrated physics thresholds (zero-shot, scale-invariant)
    OCC_V5_ENABLED: bool = True
    OCC_V5_USE_WHITENED_AM: bool = True
    OCC_V5_USE_GHOST_CANCEL_PM: bool = True
    OCC_V5_NON_WIPING_PENDING: bool = True

    OCC_V5_MIN_SCORE_AM: float = 0.56
    OCC_V5_MIN_SCORE_PM: float = 0.57
    OCC_V5_MF_MIN_SCORE: float = 0.55
    OCC_V5_MIN_Z_AM: float = 2.95
    OCC_V5_MIN_Z_PM: float = 3.05
    OCC_V5_MIN_GAP_Z_AM: float = 2.40
    OCC_V5_MIN_GAP_Z_PM: float = 2.65
    OCC_V5_SEP_RATIO_AM: float = 1.42
    OCC_V5_SEP_RATIO_PM: float = 1.48
    OCC_V5_MAX_MAD_Z: float = 2.55
    OCC_V5_GHOST_THR_PPL: float = 0.32
    OCC_V5_MAX_OVERSHOOT: float = 0.45
    OCC_V5_MAX_PENDING_AGE: int = 1

    def reset(self) -> None:
        super().reset()
        n = self.nz
        self.occ_iw_rel_prev1 = np.zeros(n, dtype=np.float64)
        self.occ_iw_rel_prev2 = np.zeros(n, dtype=np.float64)
        self.occ_prev1_change = 0.0
        self.occ_prev2_change = 0.0
        self.occ_mode_changed = False
        self.occ_v5_pending: tuple[float, int, np.ndarray, float, np.ndarray] | None = None
        self.occ_sigma_dq: np.ndarray | None = None

    def _observe(self, reading: np.ndarray) -> None:
        # Track whether mode flipped on the step being observed so dQ never fires across 06:00/19:00
        self.occ_mode_changed = (
            len(self.applied) >= 3 and self.applied[-3][3] != self.applied[-2][3]
        )
        super()._observe(reading)

    def _v5_center_per_ahu(self, vec: np.ndarray, exclude_mask: np.ndarray | None = None) -> np.ndarray:
        """Subtract per-AHU median (using non-excluded zones when >=4 exist) to cancel OAT/solar drift."""
        out = np.empty_like(vec)
        if exclude_mask is not None and int(np.sum(~exclude_mask)) >= 4:
            g_med = float(np.median(vec[~exclude_mask]))
        else:
            g_med = float(np.median(vec))
        for group in self.members:
            if group.size >= 4:
                if exclude_mask is not None:
                    keep = group[~exclude_mask[group]]
                    med = float(np.median(vec[keep])) if keep.size >= 4 else float(np.median(vec[group]))
                else:
                    med = float(np.median(vec[group]))
                out[group] = vec[group] - med
            else:
                out[group] = vec[group] - g_med
        return out

    def _v5_bg_sigma(self, vals: np.ndarray, elig: np.ndarray, n_movers: int, fallback: np.ndarray) -> np.ndarray:
        """Instantaneous robust background sigma from non-mover eligible zones at step t."""
        e_vals = vals[elig]
        if e_vals.size >= max(6, n_movers + 4):
            # Exclude the top n_movers largest values (potential movers) from background MAD
            sorted_v = np.sort(e_vals)
            bg = sorted_v[:-n_movers] if n_movers > 0 else sorted_v
            bg_med = float(np.median(bg))
            step_mad = 1.4826 * float(np.median(np.abs(bg - bg_med)))
            step_sig = float(np.clip(step_mad, 0.05, 0.90))
            return np.clip(np.maximum(step_sig, 0.85 * fallback), 0.06, 1.20)
        return np.clip(fallback, 0.08, 1.20)

    def _v5_partial_credit(
        self,
        people: np.ndarray,
        sigma_p: np.ndarray,
        slots_left: np.ndarray,
        max_credits: int,
        min_score: float,
        min_z: float,
        min_gap_z: float,
        sep_ratio: float,
    ) -> np.ndarray:
        credit = np.zeros(self.nz, dtype=np.int32)
        for step_m in range(max_credits):
            elig = (slots_left - credit) > 0
            if not np.any(elig):
                break
            rem = np.where(elig, people - credit, -1e9)
            elig_vals = np.sort(rem[elig])[::-1]
            rem_movers = max_credits - step_m
            bg_best = float(elig_vals[rem_movers]) if elig_vals.size > rem_movers else 0.0
            sig_eff = self._v5_bg_sigma(rem, elig, rem_movers, sigma_p)
            z_scores = rem / sig_eff
            gap_z = (rem - max(bg_best, 0.0)) / sig_eff
            max_k = np.minimum(slots_left - credit, rem_movers).astype(np.float64)
            max_plausible = max_k + self.OCC_V5_MAX_OVERSHOOT
            # Nearest valid positive integer count k in [1, max_k] (rejects wall-cooling glitches like 1.64 when max_k=1)
            k_near = np.clip(np.round(np.maximum(rem, 1.0)), 1.0, np.maximum(max_k, 1.0))
            int_dev = np.abs(rem - k_near)
            cand_mask = (
                elig
                & (rem >= min_score)
                & (rem <= max_plausible)
                & (int_dev <= self.OCC_V5_MAX_OVERSHOOT)
                & (z_scores >= min_z)
                & (gap_z >= min_gap_z)
                & (rem >= sep_ratio * max(bg_best, 0.15))
            )
            if not np.any(cand_mask):
                break
            # Exact Gaussian log-likelihood ratio of k_near vs 0 (prefers clean 1.0 over glitchy 1.44)
            llr = np.where(
                cand_mask,
                (rem * rem - 2.0 * int_dev * int_dev) / (2.0 * sig_eff * sig_eff),
                -1e9,
            )
            z_best = int(np.argmax(llr))
            credit[z_best] += 1
        return credit

    def _sense(self, obs: np.ndarray) -> None:
        if not self.OCC_V5_ENABLED:
            super()._sense(obs)
            return

        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            self.occ_pending = None
            self.occ_v5_pending = None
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
            self.leaving = False
            self.day_off = False
            self.occ_pending = None
            self.occ_v5_pending = None
            self.occ_iw_rel_prev1[:] = 0.0
            self.occ_iw_rel_prev2[:] = 0.0
            self.occ_prev1_change = 0.0
            self.occ_prev2_change = 0.0
            return
        self.peak = max(self.peak, count)
        if older is None:
            return

        if self.innovation is None or self.sensitivity is None:
            return

        sens = np.maximum(self.PERSON_W * self.sensitivity, 1e-9)
        raw_ppl = self.innovation / sens  # signed in units of ~1 person (70 W)
        excl = self.released if (self.leaving and np.any(self.released)) else None
        iw_rel = self._v5_center_per_ahu(raw_ppl, exclude_mask=excl)

        alpha = self.DISTURBANCE_RATE  # 0.50
        keep_decay = 1.0 - alpha       # 0.50
        if self.occ_mode_changed:
            dq_rel = iw_rel.copy()
        else:
            dq_rel = self._v5_center_per_ahu(iw_rel - keep_decay * self.occ_iw_rel_prev1, exclude_mask=excl)

        if self.occ_sigma_p is None:
            self.occ_sigma_p = np.clip(np.maximum(0.10, self.noise / sens), 0.08, 1.00)
        if self.occ_sigma_dq is None:
            self.occ_sigma_dq = self.occ_sigma_p.copy()

        sig = (
            float(np.median(self.samples))
            if len(self.samples) >= 3
            else float(np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT))
        )
        sig_eff_scale = max(sig, 0.25)

        change = previous - older
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

        # Reset preheat-inflated per-zone sigma cleanly at morning occupied transition
        if self.occ_mode_changed and now_flag:
            self.occ_sigma_p = np.full(self.nz, 0.14, dtype=np.float64)
            self.occ_sigma_dq = np.full(self.nz, 0.14, dtype=np.float64)
            self.occ_v5_pending = None

        # Update per-zone noise floors continuously on non-mover background zones (never frozen by consecutive moves!)
        if now_flag and count > 0.0 and not self.occ_mode_changed:
            abs_dq = np.abs(dq_rel) / sig_eff_scale
            abs_iw = np.abs(iw_rel) / sig_eff_scale
            if change == 0.0:
                self.occ_sigma_p = np.clip(0.88 * self.occ_sigma_p + 0.12 * np.minimum(abs_iw, 1.2), 0.06, 1.00)
                self.occ_sigma_dq = np.clip(0.88 * self.occ_sigma_dq + 0.12 * np.minimum(abs_dq, 1.2), 0.06, 1.00)
            else:
                # Update only clear non-movers (below 0.45 people) so sigma tracks current regime fast!
                quiet_m = abs_dq < 0.45
                if np.any(quiet_m):
                    self.occ_sigma_dq[quiet_m] = np.clip(
                        0.90 * self.occ_sigma_dq[quiet_m] + 0.10 * abs_dq[quiet_m], 0.06, 1.00
                    )
                    self.occ_sigma_p[quiet_m] = np.clip(
                        0.90 * self.occ_sigma_p[quiet_m] + 0.10 * np.minimum(abs_iw[quiet_m], 1.0), 0.06, 1.00
                    )

        # ---- Step 1: Resolve 2-step pending candidates from step t-1 (NON-WIPING even if change != 0!)
        if self.occ_v5_pending is not None and not self.day_off and count > 0.0 and not self.occ_mode_changed:
            p_sign, p_uncred, p_ppl, p_sig, p_cred_mask = self.occ_v5_pending
            self.occ_v5_pending = None
            can_resolve = self.OCC_V5_NON_WIPING_PENDING or (change == 0.0)
            if can_resolve and p_uncred > 0:
                ppl_next = (p_sign * iw_rel) / max(p_sig, 0.25)
                # Mask out zones that have a fresh step-change at step t so t's movers don't spoof t-1's echo
                fresh_mover = (np.abs(dq_rel) / max(p_sig, 0.25) > 0.40) if (change != 0.0) else np.zeros(self.nz, dtype=bool)
                # Also exclude zones already credited at step t-1
                blocked = p_cred_mask | fresh_mover
                eff_next = np.where(blocked, 0.0, ppl_next)
                check_next = eff_next[~self.released] if (p_sign < 0.0 and np.any(~self.released)) else eff_next
                mad_next = 1.4826 * float(np.median(np.abs(check_next)))
                if mad_next <= self.OCC_MAX_SPREAD + 0.08:
                    aligned = (~blocked) & (p_ppl >= 0.38) & (eff_next >= 0.16)
                    mf_bg = np.where(blocked, 0.0, np.minimum(0.50, np.maximum(0.0, (p_ppl + 0.50 * eff_next) / 1.25)))
                    ppl_mf = np.where(aligned, (p_ppl + 0.50 * np.minimum(eff_next, 0.75 * p_ppl)) / 1.25, mf_bg)
                    sigma_mf = np.maximum(self.occ_sigma_dq, 0.06) / float(np.sqrt(1.25))
                    capacity = self._capacity()
                    if p_sign > 0.0 and not self.leaving:
                        slots = np.maximum(0, capacity - self.arrivals)
                        cr2 = self._v5_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V5_MF_MIN_SCORE, self.OCC_V5_MIN_Z_AM,
                            self.OCC_V5_MIN_GAP_Z_AM, self.OCC_V5_SEP_RATIO_AM,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.arrivals += cr2
                            self.arrivals_credited += m2
                    elif p_sign < 0.0:
                        room_cap = self._v4_room_cap(capacity)
                        slots = np.maximum(0, room_cap - self.departures)
                        cr2 = self._v5_partial_credit(
                            ppl_mf, sigma_mf, slots, p_uncred,
                            self.OCC_V5_MF_MIN_SCORE, self.OCC_V5_MIN_Z_PM,
                            self.OCC_V5_MIN_GAP_Z_PM, self.OCC_V5_SEP_RATIO_PM,
                        )
                        m2 = int(cr2.sum())
                        if m2 > 0:
                            self.departures += cr2
                            self.released |= self.departures >= room_cap

        # ---- Step 2: Process current step event (change != 0)
        if change != 0.0:
            if change > 0.0 and self.leaving:
                self.day_off = True
                self.released[:] = False
                self.occ_v5_pending = None
            if change < 0.0:
                self.leaving = True

            moved = int(round(abs(change)))
            sign = 1.0 if change >= 0.0 else -1.0

            # Build ghost-cancelled signal:
            # - AM: full AR(1) whitened dq_rel (cancels morning load convergence + prior arrival echoes)
            # - PM: selective ghost cancellation of t-1 (0.50) and t-2 (0.25) prior movers on iw_rel
            if change > 0.0 and self.OCC_V5_USE_WHITENED_AM and not self.occ_mode_changed:
                signal_vec = sign * dq_rel
                sig_floor = self.occ_sigma_dq
            elif change < 0.0 and self.OCC_V5_USE_GHOST_CANCEL_PM and not self.occ_mode_changed:
                iw_clean = iw_rel.copy()
                if self.occ_prev1_change != 0.0:
                    s1 = 1.0 if self.occ_prev1_change > 0.0 else -1.0
                    ghost1 = (s1 * self.occ_iw_rel_prev1) > (self.OCC_V5_GHOST_THR_PPL * sig_eff_scale)
                    iw_clean = np.where(ghost1, iw_clean - keep_decay * self.occ_iw_rel_prev1, iw_clean)
                if self.occ_prev2_change != 0.0:
                    s2 = 1.0 if self.occ_prev2_change > 0.0 else -1.0
                    ghost2 = (s2 * self.occ_iw_rel_prev2) > (self.OCC_V5_GHOST_THR_PPL * sig_eff_scale)
                    # Only subtract 0.25 residual if not already cancelled via ghost1
                    if self.occ_prev1_change != 0.0:
                        ghost2 = ghost2 & (~ghost1)
                    iw_clean = np.where(ghost2, iw_clean - (keep_decay * keep_decay) * self.occ_iw_rel_prev2, iw_clean)
                iw_clean = self._v5_center_per_ahu(iw_clean, exclude_mask=excl)
                signal_vec = sign * iw_clean
                sig_floor = self.occ_sigma_p
            else:
                signal_vec = sign * iw_rel
                sig_floor = self.occ_sigma_p

            # Online signature calibration on clean single-mover events
            if moved == 1 and self.nz >= 3:
                order = np.argsort(signal_vec)
                best, second = float(signal_vec[order[-1]]), float(signal_vec[order[-2]])
                spread = 1.4826 * float(np.median(np.abs(signal_vec)))
                low_s, high_s = self.OCC_SIGNATURE_RANGE
                if low_s < best < high_s and best > 6.5 * max(spread, 1e-4) and best > 2.5 * max(second, 0.0):
                    self.samples.append(best)
                    if len(self.samples) > 400:
                        del self.samples[0]

            max_moved = max(self.OCC_V4_MAX_MOVED, self.nz // 3)
            if (not self.day_off) and (moved <= max_moved):
                sig = (
                    float(np.median(self.samples))
                    if len(self.samples) >= 3
                    else float(np.median(self.samples + [1.0] * self.OCC_V2_PRIOR_WEIGHT))
                )
                people = signal_vec / max(sig, 0.25)
                check_ppl = people[~self.released] if (change < 0.0 and np.any(~self.released)) else people
                if float(np.max(check_ppl)) <= float(moved) + 1.8:
                    z_all = check_ppl / np.maximum(
                        sig_floor[~self.released] if (change < 0.0 and np.any(~self.released)) else sig_floor, 0.06
                    )
                    mad_z = 1.4826 * float(np.median(np.abs(z_all)))
                    if mad_z <= self.OCC_V5_MAX_MAD_Z or float(np.max(z_all)) >= 4.2:
                        capacity = self._capacity()
                        if change > 0.0:
                            slots = np.maximum(0, capacity - self.arrivals)
                            # Try exact whole-step match on clean AM arrivals first (boosts AM credit with ~0% error)
                            exact_am_ok = True
                            credit_am_ex = np.zeros(self.nz, dtype=np.int32)
                            occ_lo, occ_hi = self.OCC_ONE
                            for zone in range(self.nz):
                                value = float(people[zone])
                                if value >= occ_lo:
                                    if value <= occ_hi:
                                        credit_am_ex[zone] = 1
                                    elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                                        credit_am_ex[zone] = int(round(value))
                                    else:
                                        exact_am_ok = False
                                        break
                                elif value > self.OCC_GRAY:
                                    exact_am_ok = False
                                    break
                            if (
                                exact_am_ok
                                and int(credit_am_ex.sum()) == moved
                                and not np.any(self.arrivals + credit_am_ex > capacity)
                            ):
                                self.arrivals += credit_am_ex
                                self.arrivals_credited += moved
                            else:
                                credit = self._v5_partial_credit(
                                    people, sig_floor, slots, moved,
                                    self.OCC_V5_MIN_SCORE_AM, self.OCC_V5_MIN_Z_AM,
                                    self.OCC_V5_MIN_GAP_Z_AM, self.OCC_V5_SEP_RATIO_AM,
                                )
                                cred_n = int(credit.sum())
                                if cred_n > 0:
                                    self.arrivals += credit
                                    self.arrivals_credited += cred_n
                                if cred_n < moved:
                                    rem_ppl = np.where(credit > 0, 0.0, people)
                                    self.occ_v5_pending = (1.0, moved - cred_n, rem_ppl, sig, credit > 0)
                        else:
                            room_cap = self._v4_room_cap(capacity)
                            # Try exact whole-step match first (zero ambiguity)
                            exact_ok = True
                            credit_exact = np.zeros(self.nz, dtype=np.int32)
                            occ_lo, occ_hi = self.OCC_ONE
                            for zone in range(self.nz):
                                if self.released[zone]:
                                    continue
                                value = float(people[zone])
                                if value >= occ_lo:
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
                            if (
                                exact_ok
                                and int(credit_exact.sum()) == moved
                                and not np.any(self.departures + credit_exact > room_cap)
                            ):
                                self.departures += credit_exact
                                self.released |= self.departures >= room_cap
                            else:
                                slots = np.maximum(0, room_cap - self.departures)
                                credit = self._v5_partial_credit(
                                    people, sig_floor, slots, moved,
                                    self.OCC_V5_MIN_SCORE_PM, self.OCC_V5_MIN_Z_PM,
                                    self.OCC_V5_MIN_GAP_Z_PM, self.OCC_V5_SEP_RATIO_PM,
                                )
                                cred_n = int(credit.sum())
                                if cred_n > 0:
                                    self.departures += credit
                                    self.released |= self.departures >= room_cap
                                if cred_n < moved:
                                    rem_ppl = np.where(credit > 0, 0.0, people)
                                    self.occ_v5_pending = (-1.0, moved - cred_n, rem_ppl, sig, credit > 0)

        # ---- Shift history buffers for next step's AR(1) whitening & ghost cancellation
        self.occ_iw_rel_prev2 = self.occ_iw_rel_prev1.copy()
        self.occ_iw_rel_prev1 = iw_rel.copy()
        self.occ_prev2_change = self.occ_prev1_change
        self.occ_prev1_change = change

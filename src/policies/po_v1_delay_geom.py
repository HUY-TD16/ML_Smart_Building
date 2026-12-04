"""PO_v1 Policy: POV1DelayGeomPolicy (Phase P1 of `plan_physical.md`).

Combines the best physical foundations from `template/v1..v4` onto `v7_online_sysid`:
1. One-Step Sensor Delay Compensation: updates EKF using `history[-2]` (the action
   that actually produced `prev_reading -> reading`), then replays `history[-1]`
   (in-flight action) onto `reading` to estimate current temperature `t_est` before
   any control decision.
2. `zone_map` Geometry Extraction: extracts per-zone floor area [m^2] and exterior
   wall UA proxy from `building_meta_data["zone_map"]` (with pure-NumPy BFS fallback)
   to initialize physics-grounded EKF priors (`theta_0, theta_1, theta_2`) at t=0.
3. Size-Scaled Margin & Causal Error Reserve: scales comfort/wake margins by
   `size_scale = clip((median(area) / area)^0.5, 0.5, 2.0)` plus EMA prediction-error
   reserve, protecting small sensitive rooms without wasting energy on large halls.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.features.online_sysid import COIL_WATER_TO_AIR_RATIO, VAV_MAX_DISCHARGE_K
from src.policies.v3_anti_osc import MIN_RUNNING_STATIC_PA
from src.policies.v7_online_sysid import V7OnlineSysIDPolicy

_ZONE_J_PER_M2K: float = 3620.0   # 3 m ceiling * 1207.2 J/(m^3*K)
_AIR_WK: float = 1207.2           # rho_air * cp_air [W/K per m^3/s]


def _connected_room_stats(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(pixel_counts, exterior_edges)` for 1-indexed interior rooms in row-major order."""
    if grid.ndim != 2 or grid.size == 0 or grid.size > 6_000_000:
        return None
    interior = grid == 0
    rows, cols = grid.shape
    try:
        from scipy.ndimage import label as nd_label
        labels, n_comp = nd_label(interior)
    except Exception:
        labels = np.zeros(grid.shape, dtype=np.int32)
        n_comp = 0
        for start in np.flatnonzero(interior.ravel()):
            r0, c0 = divmod(int(start), cols)
            if labels[r0, c0] != 0:
                continue
            n_comp += 1
            labels[r0, c0] = n_comp
            stack = [(r0, c0)]
            while stack:
                rr, cc = stack.pop()
                for nr, nc in ((rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and interior[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = n_comp
                        stack.append((nr, nc))
    if n_comp <= 0:
        return None
    counts = np.bincount(labels.ravel(), minlength=n_comp + 1)[1:]
    edges = np.zeros(n_comp + 1, dtype=np.float64)
    for axis in (0, 1):
        for shift in (-1, 1):
            adj = np.roll(grid, shift, axis=axis)
            beyond = np.roll(grid, shift * 2, axis=axis)
            exposed = ((adj == 2) | ((adj == 1) & (beyond == 2))) & (labels > 0)
            edges += np.bincount(labels[exposed], minlength=n_comp + 1)
    return counts.astype(np.float64), edges[1:]


class POV1DelayGeomPolicy(V7OnlineSysIDPolicy):
    """Phase P1: 1-step delay compensation + `zone_map` physics priors + size-scaled margins."""

    name: str = "po_v1_delay_geom"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None, **kwargs: Any) -> None:
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)
        self._init_geometry_priors(building_meta_data)
        self._apply_geometry_priors()

    def _init_geometry_priors(self, meta: Mapping[str, Any]) -> None:
        zone_map = meta.get("zone_map")
        stats = _connected_room_stats(np.asarray(zone_map)) if zone_map is not None else None

        all_areas: list[float] = []
        self._ahu_geom: dict[int, dict[str, np.ndarray]] = {}
        ahu_ids = sorted(
            self.ahu_zone_assignments.keys(),
            key=lambda s: int(m.group(1)) if (m := re.search(r"(\d+)", s)) else 0,
        )

        for i, ctrl in enumerate(self.ahu_controllers):
            n_z = len(ctrl["zone_temp_idxs"])
            areas = np.full(n_z, 55.0, dtype=np.float64)
            uas = np.full(n_z, 18.0, dtype=np.float64)
            ahu_id = ahu_ids[i] if i < len(ahu_ids) else ctrl["ahu_id"]
            rooms = [r for r in self.ahu_zone_assignments.get(ahu_id, []) if f"{r.replace('room_', 'VAV_')}_zone_air_temperature_sensor" in {n: k for k, n in enumerate(self.field_names)} or True]

            if stats is not None:
                counts, edges = stats
                # Match connected components by room/VAV trailing number (1-indexed)
                idx_j = 0
                for room in self.ahu_zone_assignments.get(ahu_id, []):
                    if idx_j >= n_z:
                        break
                    m = re.search(r"(\d+)$", str(room))
                    comp_idx = (int(m.group(1)) - 1) if m else idx_j
                    if 0 <= comp_idx < counts.size:
                        areas[idx_j] = max(4.0, 0.04 * float(counts[comp_idx]))
                        uas[idx_j] = max(0.5, float(edges[comp_idx]) * 0.6 * 1.3)
                    idx_j += 1

            self._ahu_geom[i] = {"area": areas, "ua": uas}
            all_areas.extend(areas.tolist())

        med_area = float(np.median(all_areas)) if all_areas else 55.0
        for i, geom in self._ahu_geom.items():
            areas = geom["area"]
            uas = geom["ua"]
            geom["size_scale"] = np.clip(np.sqrt(med_area / np.maximum(areas, 4.0)), 0.55, 1.85)
            c_z = _ZONE_J_PER_M2K * areas
            g_air = _AIR_WK * 2.0  # nominal 2.0 m^3/s VAV
            th0_p = np.clip(g_air * 300.0 / c_z, 0.15, 8.0)
            th2_p = np.clip(uas * 300.0 / c_z, 0.0005, 0.05)
            geom["th0_prior"] = th0_p
            geom["th2_prior"] = th2_p

    def _apply_geometry_priors(self) -> None:
        if not hasattr(self, "_ahu_geom"):
            return
        for i, sysid in self.sysid_models.items():
            geom = self._ahu_geom.get(i)
            if geom is None or sysid.n_zones == 0:
                continue
            sysid.theta[:, 0] = geom["th0_prior"]
            sysid.theta[:, 1] = geom["th0_prior"]
            sysid.theta[:, 2] = geom["th2_prior"]

    def reset(self) -> None:
        super().reset()
        self._apply_geometry_priors()
        self._prev_reading: dict[int, np.ndarray] = {}
        self._action_history: dict[int, list[dict[str, Any]]] = {i: [] for i in range(self.n_ahu)}
        self._zone_err_ema: dict[int, np.ndarray] = {}

    @staticmethod
    def _predict_step_temp(
        theta: np.ndarray,
        t_start: np.ndarray,
        fr: np.ndarray,
        reheats: np.ndarray,
        sa_k: float,
        water_k: float,
        oat_k: float | None,
        running: bool,
        comfort_mode: bool,
    ) -> np.ndarray:
        c_flag = 1.0 if comfort_mode else 0.0
        phi_2 = (oat_k - t_start) if (oat_k is not None and np.isfinite(oat_k)) else np.zeros_like(t_start)
        drift_part = theta[:, 2] * phi_2 + theta[:, 3] * (1.0 - c_flag) + theta[:, 4] * c_flag
        if not running:
            return t_start + drift_part
        fr_c = np.clip(fr, 0.0, 2.5)
        raw_reh = COIL_WATER_TO_AIR_RATIO * np.clip(reheats, 0.0, 1.0) * max(0.0, water_k - sa_k)
        cap_reh = fr_c * max(0.0, VAV_MAX_DISCHARGE_K - sa_k)
        phi_1 = np.minimum(raw_reh, cap_reh)
        denom = 1.0 + theta[:, 0] * fr_c
        dz = (theta[:, 0] * fr_c * (sa_k - t_start) + theta[:, 1] * phi_1 + drift_part) / denom
        return t_start + dz

    def _step_ahu(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, i: int, ctrl: Mapping[str, Any],
        z_temps: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
        oat_k: float | None, wake_db: float, is_occupied: bool,
    ) -> tuple[bool, float, float | None]:
        reading = z_temps
        n_z = reading.size
        sysid = self.sysid_models[i]
        vav_scales = self._vav_flow_scales(obs, i, n_z)
        comfort_now = float(obs[self.comfort_now_idx]) > 0.5 if self.comfort_now_idx is not None else is_occupied
        comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else False

        if i not in self._zone_err_ema or self._zone_err_ema[i].shape != reading.shape:
            self._zone_err_ema[i] = np.full(n_z, 0.08, dtype=np.float64)

        # 1. One-step sensor delay compensation:
        #    `prev_reading -> reading` was caused by `history[-2]`.
        hist = self._action_history[i]
        prev_reading = self._prev_reading.get(i)
        if prev_reading is not None and len(hist) >= 2:
            h_upd = hist[-2]
            fr_u, sa_u = self._reconstruct_prev_step_telemetry(
                obs, i, prev_reading, h_upd["d_cmds"], h_upd["vav_scales"], h_upd["static_pa"],
                h_upd["sa_sp_k"], h_upd["recirc_cmd"], h_upd["oat_k"], h_upd["running"],
            )
            pred_reading = self._predict_step_temp(
                sysid.theta, prev_reading, fr_u, h_upd["r_cmds"], sa_u,
                h_upd["water_k"], h_upd["oat_k"], h_upd["running"], h_upd["comfort_now"],
            )
            step_err = np.minimum(np.abs(reading - pred_reading), 2.0)
            self._zone_err_ema[i] = 0.94 * self._zone_err_ema[i] + 0.06 * np.where(np.isfinite(step_err), step_err, 0.2)
            sysid.update(
                prev_reading, reading, fr_u, h_upd["r_cmds"], sa_u,
                h_upd["water_k"], h_upd["oat_k"], h_upd["running"], h_upd["comfort_now"],
            )

        # Replay the in-flight action `history[-1]` onto `reading` to get current estimate `t_est`.
        if len(hist) >= 1:
            h_fly = hist[-1]
            fr_f, sa_f = self._reconstruct_prev_step_telemetry(
                obs, i, reading, h_fly["d_cmds"], h_fly["vav_scales"], h_fly["static_pa"],
                h_fly["sa_sp_k"], h_fly["recirc_cmd"], h_fly["oat_k"], h_fly["running"],
            )
            t_est = self._predict_step_temp(
                sysid.theta, reading, fr_f, h_fly["r_cmds"], sa_f,
                h_fly["water_k"], h_fly["oat_k"], h_fly["running"], h_fly["comfort_now"],
            )
            t_est = np.clip(t_est, reading - 6.0, reading + 6.0)
        else:
            t_est = reading.copy()

        if self._shortfall_step != self._step_idx:
            self._zone_shortfalls = []
            self._shortfall_step = self._step_idx

        # 2. Size-scaled + causal-error-reserved targets & Pulse-and-Coast hysteresis
        geom = self._ahu_geom.get(i)
        size_scale = geom["size_scale"] if geom is not None else np.ones(n_z, dtype=np.float64)
        err_ema = self._zone_err_ema[i]
        err_reserve = np.clip(0.50 * (err_ema - 0.08), 0.0, 0.22)

        conf = sysid.confidence_weights(self.SYSID_MIN_ACTIVE, self.SYSID_FULL_ACTIVE)
        drift = np.clip(sysid.predict_free_drift(t_est, oat_k, comfort_now), -0.80, 0.80)
        z_free_next = t_est + conf * drift

        avg_temp, avg_lo, avg_hi = float(np.mean(t_est)), float(np.mean(lo_arr)), float(np.mean(hi_arr))
        is_cold_ambient = oat_k is not None and oat_k < avg_lo
        is_winter_cold = oat_k is not None and oat_k < 278.15
        is_peak_tou = 12 <= self._current_hour(obs) < 19

        band_width = np.maximum(0.0, hi_arr - lo_arr)
        if is_occupied and float(np.min(band_width)) >= 2.0:
            heat_cushion = conf * np.clip((-drift - 0.12) * 0.70, 0.0, 0.26)
            wake_heat = np.clip(self.OCC_WAKE_HEAT_K * (0.65 + 0.35 * size_scale), 0.08, 0.24) + err_reserve
            coast_heat = np.clip(0.30 * (0.65 + 0.35 * size_scale), 0.22, 0.45) + err_reserve + heat_cushion
            wake_lo = lo_arr + wake_heat
            coast_lo = lo_arr + coast_heat
            lo_tgt = coast_lo + 0.07
            if is_winter_cold:
                wake_hi, coast_hi = hi_arr + 0.10, hi_arr - 0.15
                hi_tgt = np.maximum(lo_tgt + 0.50, coast_hi - 0.08)
            else:
                base_coast_cool = 0.52 if is_cold_ambient else (0.38 if is_peak_tou else 0.46)
                cool_cushion = conf * np.clip((drift - 0.12) * 0.55, 0.0, 0.22)
                wake_cool = np.clip(self.OCC_WAKE_COOL_K * (0.65 + 0.35 * size_scale), 0.14, 0.35) + err_reserve
                wake_hi = hi_arr - wake_cool
                coast_hi = hi_arr - np.maximum(base_coast_cool, wake_cool + 0.16) - cool_cushion
                hi_tgt = np.maximum(lo_tgt + 0.50, coast_hi - 0.08)
        elif comfort_soon:
            extra_precool = 0.35 if (oat_k is not None and oat_k > avg_hi - 2.0) else 0.0
            wake_lo = lo_arr - 0.12 + 0.06 * np.maximum(0.0, size_scale - 1.0)
            coast_lo = lo_arr + 0.08 + 0.06 * np.maximum(0.0, size_scale - 1.0)
            lo_tgt = coast_lo + 0.06
            base_hi = hi_arr - extra_precool
            wake_hi, coast_hi = base_hi + 0.12, base_hi - 0.08
            hi_tgt = np.maximum(lo_tgt + 0.40, coast_hi - 0.06)
        else:
            wake_lo, coast_lo = lo_arr - wake_db, lo_arr + 0.45
            lo_tgt = coast_lo + 0.10
            wake_hi, coast_hi = hi_arr + wake_db, hi_arr - 0.35
            hi_tgt = np.maximum(lo_tgt + 0.50, coast_hi - 0.10)

        cool_excess = np.maximum(0.0, t_est - hi_tgt)
        heat_shortfall = np.maximum(0.0, lo_tgt - t_est)
        self._zone_shortfalls.extend(np.maximum(0.0, lo_arr - t_est).tolist())

        max_cool_err, max_heat_err = float(np.max(cool_excess)), float(np.max(heat_shortfall))
        curr_max_t, curr_min_t = float(np.max(t_est)), float(np.min(t_est))

        state = self.ahu_state[i]
        prev_z: np.ndarray | None = state.get("prev_zone_temps")
        dz = (t_est - prev_z) if (prev_z is not None and prev_z.shape == t_est.shape) else np.zeros_like(t_est)

        z_c_int: np.ndarray | None = state.get("z_cool_int")
        z_h_int: np.ndarray | None = state.get("z_heat_int")
        if z_c_int is None or z_c_int.shape != t_est.shape:
            z_c_int = np.zeros_like(t_est)
            z_h_int = np.zeros_like(t_est)
        assert z_h_int is not None

        if state["running"]:
            needs_cooling = bool(np.any(t_est > coast_hi))
            needs_heating = bool(np.any(t_est < coast_lo))
        else:
            needs_cooling = bool(np.any(t_est > wake_hi) or (is_occupied and np.any(z_free_next > hi_arr - 0.06)))
            needs_heating = bool(np.any(t_est < wake_lo) or (is_occupied and np.any(z_free_next < lo_arr + 0.06)))

        if not needs_cooling and needs_heating and oat_k is not None and oat_k > float(np.min(hi_arr)):
            if not is_occupied or float(np.max(lo_arr - t_est)) < 0.25:
                needs_heating = False

        if not needs_heating and needs_cooling and is_winter_cold:
            raw_over_hi = float(np.max(t_est - hi_arr))
            passive_tol = 1.2 if (oat_k is not None and oat_k < 273.15) else 0.7
            if (not is_occupied and raw_over_hi < 2.0) or raw_over_hi < passive_tol:
                needs_cooling = False

        if needs_cooling and needs_heating:
            if is_cold_ambient and float(np.sum(heat_shortfall)) >= 0.45 * float(np.sum(cool_excess)):
                ahu_cooling = False
            else:
                ahu_cooling = True
        else:
            ahu_cooling = needs_cooling

        # 3. Baseline PI-D zone commands on delay-compensated `t_est`
        d_cmds = np.full(n_z, 0.10, dtype=np.float64)
        r_cmds = np.zeros(n_z, dtype=np.float64)
        active_int = is_occupied or comfort_soon

        for j in range(n_z):
            c_err, h_err, dz_j = float(cool_excess[j]), float(heat_shortfall[j]), float(dz[j])
            if c_err > 0.0:
                z_h_int[j] = 0.0
                if active_int and not is_winter_cold:
                    z_c_int[j] = min(self.ZONE_INT_MAX, z_c_int[j] + c_err)
                if is_cold_ambient:
                    c_ctrl = max(0.0, c_err + self.ZONE_COOL_KI * z_c_int[j] - self.COLD_COOL_ZONE_KD * max(0.0, -dz_j))
                    if ahu_cooling:
                        d_cmds[j] = min(1.0, 0.10 + 0.90 * (c_ctrl / self.COLD_COOL_DAMPER_FULL_K))
                    else:
                        d_cmds[j] = min(0.30, 0.10 + 0.20 * (c_ctrl / 2.5)) if (needs_cooling or needs_heating) else 0.10
                else:
                    c_ctrl = max(0.0, c_err + self.ZONE_COOL_KI * z_c_int[j] - self.WARM_COOL_ZONE_KD * max(0.0, -dz_j))
                    d_cmds[j] = min(1.0, 0.10 + 0.90 * (c_ctrl / self.COOL_DAMPER_FULL_K))
            elif h_err > 0.0:
                z_c_int[j] = 0.0
                if dz_j > 0.30:
                    z_h_int[j] = 0.0
                elif active_int and float(lo_arr[j] - t_est[j]) > 0.0 and dz_j <= 0.15:
                    z_h_int[j] = min(self.ZONE_INT_MAX, z_h_int[j] + float(lo_arr[j] - t_est[j]))
                allow_reh = (
                    oat_k is None or oat_k < float(lo_arr[j]) + 2.0
                    or (ahu_cooling and is_occupied and float(lo_arr[j] - t_est[j]) > 0.05)
                )
                h_ctrl = max(0.0, h_err + self.ZONE_HEAT_KI * z_h_int[j] - self.HEAT_ZONE_KD * max(0.0, dz_j))
                r_cmds[j] = min(1.0, h_ctrl / self.REHEAT_FULL_K) if allow_reh else 0.0
                if not ahu_cooling and allow_reh and h_ctrl > self.HEAT_DAMPER_DEADBAND_K:
                    d_cmds[j] = min(1.0, 0.10 + 0.90 * ((h_ctrl - self.HEAT_DAMPER_DEADBAND_K) / self.HEAT_DAMPER_SPAN_K))
            else:
                z_c_int[j] *= 0.85
                z_h_int[j] *= 0.80

        state["prev_zone_temps"] = t_est.copy()
        state["z_cool_int"] = z_c_int
        state["z_heat_int"] = z_h_int

        if not needs_cooling and not needs_heating:
            state["cool_integral"] *= 0.85
            state["heat_integral"] *= 0.85
            state["prev_max_temp"], state["prev_min_temp"], state["running"] = curr_max_t, curr_min_t, False
            for j in range(n_z):
                if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                    cont[d_idx] = np.float32(-1.0)
                if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                    cont[r_idx] = np.float32(-1.0)
            self._prev_reading[i] = reading.copy()
            hist.append({
                "d_cmds": d_cmds, "r_cmds": np.zeros_like(r_cmds), "vav_scales": vav_scales,
                "static_pa": 0.0, "sa_sp_k": avg_temp, "recirc_cmd": 0.70,
                "water_k": self._curr_water_k, "oat_k": oat_k, "running": False, "comfort_now": comfort_now,
            })
            if len(hist) > 3:
                hist.pop(0)
            return False, 0.0, None

        # 4. AHU Supply-Air & Static-Pressure Computation
        state["running"] = True
        disc[ctrl["run_discrete_idx"]] = np.int32(1)
        h_eff_out: float | None = None
        max_recirc_est = float(self._ahu_extra[i]["max_recirc_est"])
        pa_denom = max(self.static_pa_max, 500.0)

        if ahu_cooling:
            state["heat_integral"] = 0.0
            if (oat_k is not None and oat_k < 285.15) or (is_cold_ambient and avg_temp <= avg_hi):
                state["cool_integral"] *= 0.7
                sa_floor_k = max(self.sa_temp_min_k, avg_lo - 1.5)
                anchor_k = float(np.min(hi_tgt)) - 0.3
                target_sa_k = float(np.clip(anchor_k - 1.5 * max_cool_err, sa_floor_k, anchor_k))
                static_pa = MIN_RUNNING_STATIC_PA
            else:
                state["cool_integral"] = float(np.clip(state["cool_integral"] + max_cool_err, 0.0, self.COOL_INTEGRAL_MAX))
                d_hot = max(0.0, curr_max_t - state["prev_max_temp"]) if state["prev_max_temp"] is not None else 0.0
                anchor_k = float(np.min(hi_tgt)) - 0.3
                target_sa_k = float(np.clip(
                    anchor_k - (self.COOL_KP_SA * max_cool_err + self.COOL_KI_SA * state["cool_integral"] + self.COOL_KD_SA * d_hot),
                    self.sa_temp_min_k, anchor_k,
                ))
                if float(np.max(d_cmds)) < 0.88 or (max_cool_err < 0.85 and state["cool_integral"] < 8.0):
                    static_pa = MIN_RUNNING_STATIC_PA
                else:
                    fan_frac = float(np.clip((max_cool_err - 0.75) / 3.5 + 0.12 * (state["cool_integral"] / self.COOL_INTEGRAL_MAX), 0.0, 0.85))
                    static_pa = MIN_RUNNING_STATIC_PA + fan_frac * (self.static_pa_max - MIN_RUNNING_STATIC_PA)

            recirc_norm = self._economizer_for_target(oat_k, avg_temp, target_sa_k, static_pa)
            recirc_cmd = (recirc_norm + 1.0) * 0.5
            sa_sp_k = target_sa_k
        else:
            state["cool_integral"] = 0.0
            _, p_cmd_base, h_eff_out = self._compute_heating_ahu(ctrl, state, max_heat_err, curr_min_t)
            static_pa = max(MIN_RUNNING_STATIC_PA, (p_cmd_base + 1.0) * 0.5 * self.static_pa_max)
            recirc_norm, recirc_cmd = 1.0, 1.0
            sa_sp_k = self.sa_temp_max_k

        recirc_act = min(max_recirc_est, max(0.0, recirc_cmd))
        w_ret = np.maximum(1e-4, d_cmds * vav_scales)
        t_ret_est = float(np.sum(w_ret * t_est) / np.sum(w_ret))
        mixed_k = recirc_act * t_ret_est + (1.0 - recirc_act) * oat_k if (oat_k is not None and np.isfinite(oat_k)) else t_ret_est
        eff_sa_k = min(mixed_k, sa_sp_k)

        # 5. Exact Backward-Euler Deadbeat Actuator Blending on `t_est`
        if float(np.max(conf)) > 0.0:
            sqrt_p = float(np.sqrt(max(static_pa, MIN_RUNNING_STATIC_PA) / pa_denom))
            water_k = self._curr_water_k

            for j in range(n_z):
                alpha = self.SYSID_BLEND_MAX * float(conf[j])
                if alpha <= 0.0:
                    continue
                th0, th1 = float(sysid.theta[j, 0]), float(sysid.theta[j, 1])
                sc_j = float(vav_scales[j])

                if t_est[j] < lo_tgt[j] and r_cmds[j] > 0.0:
                    des_rise = min(self.SYSID_MAX_STEP_K, float(lo_tgt[j] - t_est[j]))
                    t_end = float(t_est[j]) + des_rise
                    req_hvac = max(0.0, des_rise - float(drift[j]))

                    net_cap_gain = th1 * max(0.0, VAV_MAX_DISCHARGE_K - eff_sa_k) + th0 * (eff_sa_k - t_end)
                    if (
                        not ahu_cooling
                        and r_cmds[j] >= 0.78
                        and net_cap_gain > 0.5
                        and req_hvac > (d_cmds[j] * sc_j * sqrt_p) * net_cap_gain
                    ):
                        need_d = float(np.clip(req_hvac / (sc_j * sqrt_p * net_cap_gain), 0.10, 1.0))
                        if need_d > d_cmds[j]:
                            d_cmds[j] = (1.0 - alpha) * d_cmds[j] + alpha * need_d

                    air_contrib = th0 * (d_cmds[j] * sc_j * sqrt_p) * (eff_sa_k - t_end)
                    coil_req = max(0.0, req_hvac - air_contrib)
                    water_gap = max(5.0, water_k - eff_sa_k)
                    sysid_reh = float(np.clip(coil_req / (COIL_WATER_TO_AIR_RATIO * th1 * water_gap), 0.0, 1.0))
                    r_cmds[j] = (1.0 - alpha) * r_cmds[j] + alpha * sysid_reh

                elif t_est[j] > hi_tgt[j] and d_cmds[j] > 0.1001 and eff_sa_k < float(hi_tgt[j]) - 0.6:
                    des_drop = min(self.SYSID_MAX_STEP_K, float(t_est[j] - hi_tgt[j]))
                    t_end = max(eff_sa_k + 0.8, float(t_est[j]) - des_drop)
                    ach_drop = max(0.0, float(t_est[j]) - t_end)
                    req_cool = max(0.0, ach_drop + float(drift[j]))
                    denom = th0 * sc_j * sqrt_p * max(0.8, t_end - eff_sa_k)
                    d_cap = 0.30 if not ahu_cooling else 1.0
                    sysid_d = float(np.clip(req_cool / max(1e-4, denom), 0.10, d_cap))
                    d_cmds[j] = (1.0 - alpha) * d_cmds[j] + alpha * sysid_d

        # 6. Post-SysID Dynamic Heating Knee Trim
        if not ahu_cooling:
            sat_mask = (t_est < lo_arr) & (r_cmds >= 0.88) & (d_cmds >= 0.85)
            if np.any(sat_mask):
                flow_knee = float(np.clip(
                    COIL_WATER_TO_AIR_RATIO * max(5.0, self._curr_water_k - eff_sa_k) / max(4.0, VAV_MAX_DISCHARGE_K - eff_sa_k),
                    0.32, 0.62,
                ))
                p_knee = float(np.clip(pa_denom * (flow_knee ** 2), 250.0, 680.0))
                sat_short = float(np.max((lo_tgt - t_est)[sat_mask]))
                knee_frac = float(np.clip(sat_short / 1.8, 0.25, 1.0))
                static_pa = max(static_pa, MIN_RUNNING_STATIC_PA + knee_frac * (p_knee - MIN_RUNNING_STATIC_PA))
                h_eff_out = max(h_eff_out or 0.0, knee_frac)
            elif float(np.max(d_cmds)) < 0.85 and max_heat_err <= 2.2:
                static_pa = MIN_RUNNING_STATIC_PA

        elif float(np.max(d_cmds)) < 0.88 and static_pa > MIN_RUNNING_STATIC_PA:
            static_pa = MIN_RUNNING_STATIC_PA
            recirc_norm = self._economizer_for_target(oat_k, avg_temp, sa_sp_k, static_pa)
            recirc_cmd = (recirc_norm + 1.0) * 0.5

        cont[ctrl["temp_idx"]] = np.float32(
            self._to_norm(sa_sp_k, self.sa_temp_min_k, self.sa_temp_max_k) if ahu_cooling else 1.0
        )
        if ctrl["pressure_idx"] is not None:
            p_cmd = -1.0 if static_pa <= MIN_RUNNING_STATIC_PA + 1.0 else self._to_norm(static_pa, self.static_pa_min, self.static_pa_max)
            cont[ctrl["pressure_idx"]] = np.float32(p_cmd)
        if ctrl["recirc_idx"] is not None:
            cont[ctrl["recirc_idx"]] = np.float32(recirc_norm)

        any_reheat, max_short = False, 0.0
        for j in range(n_z):
            if (d_idx := ctrl["damper_act_idxs"][j]) is not None:
                cont[d_idx] = np.float32(-1.0 if d_cmds[j] <= 0.1001 else (2.0 * d_cmds[j] - 1.0))
            if (r_idx := ctrl["reheat_act_idxs"][j]) is not None:
                cont[r_idx] = np.float32(2.0 * r_cmds[j] - 1.0)
                if r_cmds[j] > 0.0:
                    any_reheat = True
                    max_short = max(max_short, float(lo_tgt[j] - t_est[j]))

        state["prev_max_temp"], state["prev_min_temp"] = curr_max_t, curr_min_t
        self._prev_reading[i] = reading.copy()
        hist.append({
            "d_cmds": d_cmds, "r_cmds": r_cmds, "vav_scales": vav_scales,
            "static_pa": static_pa, "sa_sp_k": sa_sp_k, "recirc_cmd": recirc_cmd,
            "water_k": self._curr_water_k, "oat_k": oat_k, "running": True, "comfort_now": comfort_now,
        })
        if len(hist) > 3:
            hist.pop(0)
        return any_reheat, max_short, h_eff_out

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


@dataclass(frozen=True)
class ArmIkConfig:
    twist_weights: Tuple[float, ...] = (1.0, 1.0, 2.5, 1.0, 3.0, 1.5, 1.5)
    pos_tol_m: float = 0.003
    rot_tol_rad: float = 0.08
    max_iters: int = 120
    damping_base: float = 0.12
    max_step_rad: float = 0.06
    nullspace_gain: float = 0.02
    collision_penalty_weight: float = 200.0
    twist_cost_weight: float = 0.02
    posture_weight: float = 0.01


@dataclass(frozen=True)
class GripperSizingConfig:
    max_opening_m: float = 0.08194
    jaw_thickness_m: float = 0.029
    jaw_outer_offset_m: float = 0.0302
    wall_clearance_m: float = 0.001
    squeeze_margin_m: float = 0.042
    min_close_opening_m: float = 0.002
    max_slide_q_m: float = 0.041


@dataclass(frozen=True)
class GripperTargets:
    pre_open_m: float
    close_open_m: float
    q_pre_open: float
    q_close: float
    limit_reason: str


def compute_case_gripper_targets(
    case_size_xy_m: Tuple[float, float],
    angle_mors_deg: float,
    case_max_opening_m: float,
    object_diam_m: float,
    cfg: GripperSizingConfig = GripperSizingConfig(),
) -> GripperTargets:
    half_x: float = 0.5 * float(case_size_xy_m[0])
    half_y: float = 0.5 * float(case_size_xy_m[1])
    half_sizes: Tuple[float, float] = (half_x, half_y)

    angle_rad: float = math.radians(float(angle_mors_deg))
    u_vec: Tuple[float, float] = (math.sin(angle_rad), math.cos(angle_rad))
    b_vec: Tuple[float, float] = (-u_vec[1], u_vec[0])
    half_thick: float = 0.5 * cfg.jaw_thickness_m

    demi: float = math.inf
    limit_reason: str = "pince"
    for axis in range(2):
        rem: float = half_sizes[axis] - cfg.wall_clearance_m - half_thick * abs(b_vec[axis])
        if rem < 0.0:
            demi = 0.0
            limit_reason = "epaisseur"
            break
        if abs(u_vec[axis]) > 1e-9:
            cand: float = rem / abs(u_vec[axis])
            if cand < demi:
                demi = cand

    if limit_reason == "epaisseur":
        avail_m: float = 0.0
    else:
        raw_ouv: float = 2.0 * demi - cfg.jaw_outer_offset_m
        cap_m: float = min(cfg.max_opening_m, max(0.0, float(case_max_opening_m)))
        if raw_ouv >= cap_m:
            avail_m = cap_m
            limit_reason = "pince"
        else:
            avail_m = max(0.0, raw_ouv)
            limit_reason = "case"

    pre_open_m: float = max(avail_m, min(float(object_diam_m) + 0.026, cfg.max_opening_m))
    close_open_m: float = max(
        cfg.min_close_opening_m,
        min(pre_open_m, float(object_diam_m) - cfg.squeeze_margin_m),
    )
    q_pre_open: float = float(np.clip(0.5 * pre_open_m, 0.0, cfg.max_slide_q_m))
    q_close: float = float(np.clip(0.5 * close_open_m, 0.0, cfg.max_slide_q_m))
    return GripperTargets(
        pre_open_m=float(pre_open_m),
        close_open_m=float(close_open_m),
        q_pre_open=q_pre_open,
        q_close=q_close,
        limit_reason=limit_reason,
    )


def _rotation_log(r_err: np.ndarray) -> np.ndarray:
    trace_val: float = float(np.trace(r_err))
    cos_a: float = max(-1.0, min(1.0, 0.5 * (trace_val - 1.0)))
    angle: float = math.acos(cos_a)
    skew: np.ndarray = 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=float,
    )
    if angle < 1e-4:
        return skew
    sin_a: float = math.sin(angle)
    if abs(sin_a) < 1e-6:
        eigvals, eigvecs = np.linalg.eig(r_err)
        idx: int = int(np.argmin(np.abs(eigvals - 1.0)))
        axis: np.ndarray = np.real(eigvecs[:, idx])
        norm: float = float(np.linalg.norm(axis))
        if norm < 1e-9:
            return np.zeros(3, dtype=float)
        return (angle / norm) * axis
    return (angle / sin_a) * skew


def _build_target_rotation(
    fwd_des: np.ndarray,
    side: str,
    angle_mors_deg: float,
) -> np.ndarray:
    x_ax: np.ndarray = np.asarray(fwd_des, dtype=float)
    x_norm: float = float(np.linalg.norm(x_ax))
    if x_norm < 1e-9:
        x_ax = np.array([0.25, 0.0, -0.96], dtype=float)
        x_norm = float(np.linalg.norm(x_ax))
    x_ax = x_ax / x_norm

    theta: float = math.radians(float(angle_mors_deg))
    sign_y: float = 1.0 if side == "right" else -1.0
    jaw_hint: np.ndarray = np.array(
        [math.sin(theta), sign_y * math.cos(theta), 0.0],
        dtype=float,
    )
    z_ax: np.ndarray = np.cross(x_ax, jaw_hint)
    if float(np.linalg.norm(z_ax)) < 1e-5:
        z_ax = np.cross(x_ax, np.array([0.0, 1.0, 0.0], dtype=float))
    z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-9)
    y_ax: np.ndarray = np.cross(z_ax, x_ax)
    y_ax = y_ax / max(float(np.linalg.norm(y_ax)), 1e-9)
    return np.column_stack((x_ax, y_ax, z_ax))


def _arm_penetration_depth(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
) -> float:
    arm_prefix: str = f"{side}_"
    total_pen: float = 0.0
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        if con.dist >= -0.0005:
            continue
        b1_id: int = int(model.geom_bodyid[int(con.geom1)])
        b2_id: int = int(model.geom_bodyid[int(con.geom2)])
        b1_name: Optional[str] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1_id)
        b2_name: Optional[str] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2_id)
        n1: str = b1_name or ""
        n2: str = b2_name or ""
        is_arm_1: bool = arm_prefix in n1
        is_arm_2: bool = arm_prefix in n2
        if is_arm_1 == is_arm_2:
            continue
        other: str = n2 if is_arm_1 else n1
        if (
            "sangle" in other
            or "torso" in other
            or "head" in other
            or "left_" in other
            or "right_" in other
            or "plateau" in other
            or "paroi" in other
        ):
            total_pen += max(0.0, -float(con.dist))
    return total_pen


def _solve_single_pass(
    model: mujoco.MjModel,
    dk: mujoco.MjData,
    site_id: int,
    q_idx: Tuple[int, ...],
    d_idx: Tuple[int, ...],
    lo: np.ndarray,
    hi: np.ndarray,
    target_world: np.ndarray,
    r_target: np.ndarray,
    q_init: np.ndarray,
    q_posture: np.ndarray,
    cfg: ArmIkConfig,
) -> Tuple[np.ndarray, float, float]:
    n_dof: int = len(q_idx)
    q: np.ndarray = np.clip(q_init.copy(), lo, hi)
    weights: np.ndarray = np.asarray(cfg.twist_weights[:n_dof], dtype=float)
    jacp: np.ndarray = np.zeros((3, model.nv), dtype=float)
    jacr: np.ndarray = np.zeros((3, model.nv), dtype=float)
    eye_6: np.ndarray = np.eye(6, dtype=float)
    eye_n: np.ndarray = np.eye(n_dof, dtype=float)

    ep_norm: float = 999.0
    er_norm: float = 999.0
    for _ in range(cfg.max_iters):
        for i, qi in enumerate(q_idx):
            dk.qpos[qi] = float(q[i])
        mujoco.mj_forward(model, dk)

        ep: np.ndarray = target_world - dk.site_xpos[site_id]
        r_curr: np.ndarray = dk.site_xmat[site_id].reshape(3, 3)
        er: np.ndarray = np.cross(r_curr[:, 0], r_target[:, 0])
        ep_norm = float(np.linalg.norm(ep))
        er_norm = float(np.linalg.norm(er))
        if ep_norm < cfg.pos_tol_m and er_norm < cfg.rot_tol_rad:
            break

        err: np.ndarray = np.concatenate((ep * 6.0, er * 1.4))
        mujoco.mj_jacSite(model, dk, jacp, jacr, site_id)
        jac: np.ndarray = np.vstack((jacp[:, d_idx] * 6.0, jacr[:, d_idx] * 1.4))

        lam: float = cfg.damping_base + 0.02 * min(ep_norm, 0.25)
        lhs: np.ndarray = jac @ jac.T + (lam * lam) * eye_6
        dq_task: np.ndarray = 0.45 * (jac.T @ np.linalg.solve(lhs, err))

        dq: np.ndarray = dq_task
        for i in range(n_dof):
            if (q[i] <= lo[i] + 1e-4 and dq[i] < 0.0) or (q[i] >= hi[i] - 1e-4 and dq[i] > 0.0):
                dq[i] = 0.0
        max_dq: float = float(np.max(np.abs(dq)))
        if max_dq > cfg.max_step_rad:
            dq = dq * (cfg.max_step_rad / max_dq)
        q = np.clip(q + dq, lo, hi)

    for i, qi in enumerate(q_idx):
        dk.qpos[qi] = float(q[i])
    mujoco.mj_forward(model, dk)
    ep_final: float = float(np.linalg.norm(target_world - dk.site_xpos[site_id]))
    er_final: float = float(np.linalg.norm(np.cross(dk.site_xmat[site_id].reshape(3, 3)[:, 0], r_target[:, 0])))
    return q, ep_final, er_final


def solve_anti_twist_ik(
    model: mujoco.MjModel,
    base_data: mujoco.MjData,
    site_id: int,
    side: str,
    q_idx: Tuple[int, ...],
    d_idx: Tuple[int, ...],
    lo: np.ndarray,
    hi: np.ndarray,
    target_world: np.ndarray,
    fwd_des: np.ndarray,
    q_seed: np.ndarray,
    q_posture: np.ndarray,
    angle_mors_deg: float = 0.0,
    cfg: ArmIkConfig = ArmIkConfig(),
    single_seed: bool = False,
) -> np.ndarray:
    dk: mujoco.MjData = mujoco.MjData(model)
    r_target: np.ndarray = _build_target_rotation(fwd_des, side, angle_mors_deg)
    sign_y: float = 1.0 if side == "right" else -1.0

    if single_seed:
        seeds: List[np.ndarray] = [np.asarray(q_seed, dtype=float)]
    else:
        seeds = [
            np.asarray(q_seed, dtype=float),
            np.asarray(q_posture, dtype=float),
            np.array([-0.42, -0.45 * sign_y, -0.15 * sign_y, -0.35, 0.0, 1.15, 0.0], dtype=float),
            np.array([-0.42, -0.35 * sign_y, 0.0, -0.55, 0.0, 1.15, 0.0], dtype=float),
            np.array([-0.55, -0.45 * sign_y, 0.15 * sign_y, -0.25, 0.0, 1.35, 0.0], dtype=float),
        ]

    weights: np.ndarray = np.asarray(cfg.twist_weights[: len(q_idx)], dtype=float)
    best_q: np.ndarray = np.clip(q_seed, lo, hi)
    best_score: float = math.inf

    for seed in seeds:
        dk.qpos[:] = base_data.qpos[:]
        q_sol, ep_err, er_err = _solve_single_pass(
            model=model,
            dk=dk,
            site_id=site_id,
            q_idx=q_idx,
            d_idx=d_idx,
            lo=lo,
            hi=hi,
            target_world=target_world,
            r_target=r_target,
            q_init=seed,
            q_posture=q_posture,
            cfg=cfg,
        )
        pen_m: float = _arm_penetration_depth(model, dk, side)
        twist_cost: float = float(np.sum(weights * np.array([0.0, 0.0, q_sol[2] ** 2, 0.0, q_sol[4] ** 2, 0.0, q_sol[6] ** 2])))
        posture_cost: float = float(np.sum(weights * ((q_sol - q_posture) ** 2)))
        score: float = (
            120.0 * ep_err
            + 8.0 * er_err
            + cfg.collision_penalty_weight * pen_m
            + cfg.twist_cost_weight * twist_cost
            + cfg.posture_weight * posture_cost
        )
        if score < best_score:
            best_score = score
            best_q = q_sol.copy()

    return best_q

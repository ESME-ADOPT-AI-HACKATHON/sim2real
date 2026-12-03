from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import mujoco
import numpy as np


ARM_JOINT_LIMITS_BRIDGE: dict[str, tuple[tuple[float, float], ...]] = {
    "left": (
        (-3.05, 2.64),
        (-1.55, 2.22),
        (-2.58, 2.58),
        (-1.01, 2.06),
        (-1.90, 1.90),
        (-1.50, 1.50),
        (-1.50, 1.50),
    ),
    "right": (
        (-3.05, 2.64),
        (-2.22, 1.55),
        (-2.58, 2.58),
        (-1.01, 2.06),
        (-1.90, 1.90),
        (-1.50, 1.50),
        (-1.50, 1.50),
    ),
}


@dataclass(frozen=True)
class ArmIkConfig:
    """Configuration for damped Levenberg-Marquardt anti-twist IK."""

    twist_weights: tuple[float, ...] = (1.0, 1.0, 2.5, 1.0, 3.0, 1.5, 1.5)
    pos_tol_m: float = 0.002
    rot_tol_rad: float = 0.08
    max_iters: int = 240
    damping_base: float = 0.06
    max_step_rad: float = 0.08
    collision_penalty_weight: float = 2000.0
    twist_cost_weight: float = 0.02


@dataclass(frozen=True)
class GripperSizingConfig:
    """Dex1 jaw geometry and grasp margin parameters in meters."""

    max_opening_m: float = 0.08194
    jaw_thickness_m: float = 0.029
    jaw_outer_offset_m: float = 0.0302
    wall_clearance_m: float = 0.001
    pre_open_margin_m: float = 0.025
    squeeze_margin_m: float = 0.042
    min_close_opening_m: float = 0.002
    max_slide_q_m: float = 0.041


@dataclass(frozen=True)
class GripperTargets:
    """Computed Dex1 pre-open and close targets for a tray cell."""

    pre_open_m: float
    close_open_m: float
    q_pre_open: float
    q_close: float
    limit_reason: str


def compute_case_gripper_targets(
    case_size_xy_m: tuple[float, float],
    angle_mors_deg: float,
    case_max_opening_m: float,
    object_diam_m: float,
    cfg: GripperSizingConfig = GripperSizingConfig(),
) -> GripperTargets:
    """Compute cell-bounded pre-open and object-sized close targets for Dex1."""
    cap_m: float = min(cfg.max_opening_m, max(0.0, float(case_max_opening_m)))
    if cap_m < float(object_diam_m) + 0.002:
        raise ValueError(
            f"Case max opening {cap_m * 1e3:.1f}mm too narrow for "
            f"object diameter {object_diam_m * 1e3:.1f}mm"
        )

    pre_open_m: float = min(cap_m, float(object_diam_m) + cfg.pre_open_margin_m)
    limit_reason: str = "case" if pre_open_m >= cap_m - 1e-6 and cap_m < cfg.max_opening_m else "pince"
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
    """Compute axis-angle rotation vector from SO(3) error matrix."""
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
    """Build 3x3 target rotation matrix aligning TCP X with approach and Y with jaw angle."""
    x_ax: np.ndarray = np.asarray(fwd_des, dtype=float)
    x_norm: float = float(np.linalg.norm(x_ax))
    if x_norm < 1e-9:
        x_ax = np.array([0.25, 0.0, -0.96], dtype=float)
        x_norm = float(np.linalg.norm(x_ax))
    x_ax = x_ax / x_norm

    theta: float = math.radians(float(angle_mors_deg))
    sign_y: float = 1.0 if side == "right" else -1.0
    jaw_hint: np.ndarray = np.array([math.sin(theta), sign_y * math.cos(theta), 0.0], dtype=float)
    z_ax: np.ndarray = np.cross(x_ax, jaw_hint)
    if float(np.linalg.norm(z_ax)) < 1e-5:
        z_ax = np.cross(x_ax, np.array([0.0, 1.0, 0.0], dtype=float))
    z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-9)
    y_ax: np.ndarray = np.cross(z_ax, x_ax)
    y_ax = y_ax / max(float(np.linalg.norm(y_ax)), 1e-9)
    return np.column_stack((x_ax, y_ax, z_ax))


def _arm_penetration_depth(model: mujoco.MjModel, data: mujoco.MjData, side: str) -> float:
    """Sum penetration depth between the active arm and torso/head/other arm."""
    arm_prefix: str = f"{side}_"
    total_pen: float = 0.0
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        if con.dist >= -0.0005:
            continue
        b1_name: Optional[str] = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[int(con.geom1)])
        )
        b2_name: Optional[str] = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[int(con.geom2)])
        )
        n1: str = b1_name or ""
        n2: str = b2_name or ""
        is_arm_1: bool = arm_prefix in n1
        is_arm_2: bool = arm_prefix in n2
        if is_arm_1 == is_arm_2:
            continue
        other: str = n2 if is_arm_1 else n1
        if (
            "torso" in other
            or "head" in other
            or "left_" in other
            or "right_" in other
            or "plateau" in other
            or "plat_" in other
            or "cell_" in other
        ):
            total_pen += max(0.0, -float(con.dist))
    return total_pen


def _solve_single_pass(
    model: mujoco.MjModel,
    dk: mujoco.MjData,
    site_id: int,
    q_idx: tuple[int, ...],
    d_idx: tuple[int, ...],
    lo: np.ndarray,
    hi: np.ndarray,
    target_world: np.ndarray,
    r_target: np.ndarray,
    q_init: np.ndarray,
    cfg: ArmIkConfig,
) -> tuple[np.ndarray, float, float]:
    """Run one damped Levenberg-Marquardt IK pass from q_init within [lo, hi]."""
    n_dof: int = len(q_idx)
    q: np.ndarray = np.clip(q_init.copy(), lo, hi)
    jacp: np.ndarray = np.zeros((3, model.nv), dtype=float)
    jacr: np.ndarray = np.zeros((3, model.nv), dtype=float)
    eye_6: np.ndarray = np.eye(6, dtype=float)

    for _ in range(cfg.max_iters):
        for i, qi in enumerate(q_idx):
            dk.qpos[qi] = float(q[i])
        mujoco.mj_forward(model, dk)

        ep: np.ndarray = target_world - dk.site_xpos[site_id]
        r_curr: np.ndarray = dk.site_xmat[site_id].reshape(3, 3)
        er: np.ndarray = _rotation_log(r_target @ r_curr.T)
        ep_norm: float = float(np.linalg.norm(ep))
        er_norm: float = float(np.linalg.norm(er))
        if ep_norm < cfg.pos_tol_m and er_norm < cfg.rot_tol_rad:
            break

        err: np.ndarray = np.concatenate((ep * 10.0, er * 0.4))
        mujoco.mj_jacSite(model, dk, jacp, jacr, site_id)
        jac: np.ndarray = np.vstack((jacp[:, d_idx] * 10.0, jacr[:, d_idx] * 0.4))

        lam: float = cfg.damping_base + 0.02 * min(ep_norm, 0.25)
        lhs: np.ndarray = jac @ jac.T + (lam * lam) * eye_6
        dq: np.ndarray = 0.45 * (jac.T @ np.linalg.solve(lhs, err))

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
    r_final: np.ndarray = dk.site_xmat[site_id].reshape(3, 3)
    er_final: float = float(np.linalg.norm(_rotation_log(r_target @ r_final.T)))
    return q, ep_final, er_final


def solve_anti_twist_ik(
    model: mujoco.MjModel,
    base_data: mujoco.MjData,
    site_id: int,
    side: str,
    q_idx: tuple[int, ...],
    d_idx: tuple[int, ...],
    lo: np.ndarray,
    hi: np.ndarray,
    target_world: np.ndarray,
    fwd_des: np.ndarray,
    q_seed: np.ndarray,
    q_posture: np.ndarray,
    angle_mors_deg: float = 0.0,
    cfg: ArmIkConfig = ArmIkConfig(),
    single_seed: bool = False,
) -> tuple[np.ndarray, float, float, float]:
    """Solve 6-DOF anti-twist IK within bridge joint limits and return (q, pos_err, rot_err, pen_m)."""
    bridge_lims: tuple[tuple[float, float], ...] = ARM_JOINT_LIMITS_BRIDGE[side]
    lo_eff: np.ndarray = np.maximum(lo, np.array([b[0] for b in bridge_lims], dtype=float))
    hi_eff: np.ndarray = np.minimum(hi, np.array([b[1] for b in bridge_lims], dtype=float))

    dk: mujoco.MjData = mujoco.MjData(model)
    r_target: np.ndarray = _build_target_rotation(fwd_des, side, angle_mors_deg)
    sign_y: float = 1.0 if side == "right" else -1.0

    if single_seed:
        seeds: list[np.ndarray] = [np.asarray(q_seed, dtype=float)]
    else:
        seeds = [
            np.asarray(q_seed, dtype=float),
            np.asarray(q_posture, dtype=float),
            np.array([-0.42, -0.45 * sign_y, -0.15 * sign_y, -0.35, 0.0, 1.15, 0.0], dtype=float),
            np.array([-0.42, -0.35 * sign_y, 0.0, -0.55, 0.0, 1.15, 0.0], dtype=float),
            np.array([-0.55, -0.45 * sign_y, 0.15 * sign_y, -0.25, 0.0, 1.35, 0.0], dtype=float),
        ]

    weights: np.ndarray = np.asarray(cfg.twist_weights[: len(q_idx)], dtype=float)
    best_q: np.ndarray = np.clip(q_seed, lo_eff, hi_eff)
    best_ep: float = math.inf
    best_er: float = math.inf
    best_pen: float = math.inf
    best_score: float = math.inf

    for seed in seeds:
        dk.qpos[:] = base_data.qpos[:]
        q_sol, ep_err, er_err = _solve_single_pass(
            model=model,
            dk=dk,
            site_id=site_id,
            q_idx=q_idx,
            d_idx=d_idx,
            lo=lo_eff,
            hi=hi_eff,
            target_world=target_world,
            r_target=r_target,
            q_init=seed,
            cfg=cfg,
        )
        pen_m: float = _arm_penetration_depth(model, dk, side)
        twist_vec: np.ndarray = np.array(
            [0.0, 0.0, q_sol[2] ** 2, 0.0, q_sol[4] ** 2, 0.0, q_sol[6] ** 2], dtype=float
        )
        twist_cost: float = float(np.sum(weights * twist_vec))
        score: float = (
            120.0 * ep_err
            + 8.0 * er_err
            + cfg.collision_penalty_weight * pen_m
            + cfg.twist_cost_weight * twist_cost
        )
        if score < best_score:
            best_score = score
            best_q = q_sol.copy()
            best_ep = ep_err
            best_er = er_err
            best_pen = pen_m

    return best_q, best_ep, best_er, best_pen


def verify_trajectory_collision_free(
    model: mujoco.MjModel,
    base_data: mujoco.MjData,
    side: str,
    q_idx: tuple[int, ...],
    waypoints: list[tuple[str, np.ndarray]],
    q_start: np.ndarray,
    max_vel_rad_s: np.ndarray,
    dt_s: float = 0.02,
    max_pen_m: float = 0.002,
) -> float:
    """Simulate rate-limited path every dt_s and raise ValueError on any collision > max_pen_m."""
    dk: mujoco.MjData = mujoco.MjData(model)
    q_cur: np.ndarray = np.asarray(q_start, dtype=float).copy()
    max_step: np.ndarray = np.asarray(max_vel_rad_s, dtype=float) * dt_s
    worst_pen: float = 0.0

    for stage_name, q_tgt in waypoints:
        tgt: np.ndarray = np.asarray(q_tgt, dtype=float)
        for step_idx in range(600):
            dq: np.ndarray = np.clip(tgt - q_cur, -max_step, max_step)
            q_cur = q_cur + dq
            dk.qpos[:] = base_data.qpos[:]
            for i, qi in enumerate(q_idx):
                dk.qpos[qi] = float(q_cur[i])
            mujoco.mj_forward(model, dk)
            pen_m: float = _arm_penetration_depth(model, dk, side)
            worst_pen = max(worst_pen, pen_m)
            if pen_m > max_pen_m:
                raise ValueError(
                    f"Path collision during stage '{stage_name}' at t={step_idx * dt_s:.2f}s: "
                    f"penetration={pen_m * 1e3:.1f}mm > {max_pen_m * 1e3:.1f}mm"
                )
            if float(np.max(np.abs(tgt - q_cur))) < 1e-4:
                break
    return worst_pen

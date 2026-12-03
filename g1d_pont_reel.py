from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import pathlib
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np

if str(pathlib.Path(__file__).resolve().parent / "mujoco") not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "mujoco"))

from ik_grasp_planner import (
    ARM_JOINT_LIMITS_BRIDGE,
    GripperTargets,
    compute_case_gripper_targets,
    solve_anti_twist_ik,
    verify_trajectory_collision_free,
)


N_MOTORS: int = 35
PERIOD_S: float = 1.0 / 250.0
LOWSTATE_STALE_S: float = 0.5
SLIDE_TO_RAD: float = 5.2 / 0.041
MAX_IK_POS_ERR_M: float = 0.010
MAX_IK_PEN_M: float = 0.002

LEFT_ARM_MOTORS: tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_MOTORS: tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)
LEFT_GRIPPER_MOTOR: int = 31
RIGHT_GRIPPER_MOTOR: int = 33

ARM_SUFFIXES: tuple[str, ...] = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)

JOINT_LIMITS: dict[int, tuple[float, float]] = {
    **{mid: lim for mid, lim in zip(LEFT_ARM_MOTORS, ARM_JOINT_LIMITS_BRIDGE["left"])},
    **{mid: lim for mid, lim in zip(RIGHT_ARM_MOTORS, ARM_JOINT_LIMITS_BRIDGE["right"])},
    31: (0.0, 5.2),
    33: (0.0, 5.2),
}

MAX_VEL_RAD_S: dict[int, float] = {
    15: 0.5,
    16: 0.5,
    17: 0.5,
    18: 0.5,
    19: 0.7,
    20: 0.7,
    21: 0.7,
    22: 0.5,
    23: 0.5,
    24: 0.5,
    25: 0.5,
    26: 0.7,
    27: 0.7,
    28: 0.7,
    31: 2.0,
    33: 2.0,
}


@dataclass(frozen=True)
class BridgeConfig:
    """CLI configuration for the real-robot 250 Hz DDS bridge."""

    interface: str
    domain_id: int = 0
    envoyer: bool = False
    case_id: int | None = None
    jusqua: str | None = None
    dry_run_duration_s: float = 3.0


@dataclass(frozen=True)
class TrajectoryStage:
    """One named waypoint in a planned case grasp sequence."""

    name: str
    q_arm: np.ndarray
    grip_slide_m: float
    timeout_s: float = 10.0


def motor_gains(motor_idx: int) -> tuple[float, float]:
    """Return (kp, kd) stiffness gains by G1-D motor class."""
    if motor_idx in (LEFT_GRIPPER_MOTOR, RIGHT_GRIPPER_MOTOR):
        return 5.0, 0.05
    if motor_idx == 12:
        return 180.0, 2.6
    if motor_idx in (19, 20, 21, 26, 27, 28):
        return 40.0, 1.5
    if motor_idx in (4, 10, 15, 16, 17, 18, 22, 23, 24, 25):
        return 80.0, 3.0
    return 300.0, 3.0


class G1DRealBridge:
    """Dedicated 250 Hz DDS bridge with measured-pose arming, rate limiting, and dry-run mode."""

    def __init__(self, interface: str, domain_id: int, envoyer: bool) -> None:
        """Initialize CycloneDDS channels without publishing anything until armed."""
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.envoyer: bool = envoyer
        self.worst_period_s: float = 0.0
        self._lock: threading.Lock = threading.Lock()
        self._state: Any = None
        self._t_state: float = 0.0
        self._targets: dict[int, float] = {}
        self._published: dict[int, float] = {}
        self._stop_event: threading.Event = threading.Event()

        ChannelFactoryInitialize(domain_id, interface)
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_lowstate, 10)
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._msg = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()

    def _on_lowstate(self, msg: Any) -> None:
        """Store latest measured LowState_ and its monotonic timestamp."""
        with self._lock:
            self._state = msg
            self._t_state = time.monotonic()

    def arm_from_lowstate(self, timeout_s: float = 3.0) -> dict[int, float]:
        """Wait for rt/lowstate and initialize all 35 motor commands to the measured pose."""
        deadline: float = time.monotonic() + timeout_s
        while True:
            with self._lock:
                state = self._state
            if state is not None:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("rt/lowstate silent: check interface/domain; nothing published")
            time.sleep(0.01)

        self._msg.mode_pr = 0
        self._msg.mode_machine = int(state.mode_machine)
        for i in range(N_MOTORS):
            mc = self._msg.motor_cmd[i]
            mc.mode = 1
            mc.kp, mc.kd = motor_gains(i)
            mc.q = float(state.motor_state[i].q)
            mc.dq = 0.0
            mc.tau = 0.0
        with self._lock:
            self._published = {i: float(self._msg.motor_cmd[i].q) for i in JOINT_LIMITS}
            self._targets = dict(self._published)
            return dict(self._published)

    def set_target(self, motor_idx: int, q_rad: float) -> None:
        """Set a single joint target clamped to JOINT_LIMITS."""
        lo, hi = JOINT_LIMITS[motor_idx]
        clamped: float = min(max(float(q_rad), lo), hi)
        with self._lock:
            self._targets[motor_idx] = clamped

    def set_arm_targets(self, side: str, q_arm: np.ndarray, grip_slide_m: float) -> dict[int, float]:
        """Set bounded 7-DOF arm and Dex1 gripper targets and return the target map."""
        motors: tuple[int, ...] = RIGHT_ARM_MOTORS if side == "right" else LEFT_ARM_MOTORS
        grip_motor: int = RIGHT_GRIPPER_MOTOR if side == "right" else LEFT_GRIPPER_MOTOR
        grip_rad: float = float(np.clip(grip_slide_m * SLIDE_TO_RAD, 0.0, 5.2))
        desired: dict[int, float] = {}
        for idx, mid in enumerate(motors):
            self.set_target(mid, float(q_arm[idx]))
            desired[mid] = self._targets[mid]
        self.set_target(grip_motor, grip_rad)
        desired[grip_motor] = self._targets[grip_motor]
        return desired

    def published_pose(self) -> dict[int, float]:
        """Return a snapshot of the last published (or simulated) joint positions."""
        with self._lock:
            return dict(self._published)

    def measured_pose(self) -> dict[int, float]:
        """Return the latest measured joint positions from rt/lowstate."""
        with self._lock:
            if self._state is None:
                return dict(self._published)
            return {mid: float(self._state.motor_state[mid].q) for mid in JOINT_LIMITS}

    def publish_loop(self) -> None:
        """Dedicated 250 Hz thread: rate-limit, clamp, check state freshness, and write LowCmd."""
        next_t: float = time.monotonic()
        last_t: float = next_t
        stale_logged: bool = False
        while not self._stop_event.is_set():
            with self._lock:
                targets: dict[int, float] = dict(self._targets)
                age_s: float = time.monotonic() - self._t_state
                is_stale: bool = age_s > LOWSTATE_STALE_S
                if is_stale != stale_logged:
                    stale_logged = is_stale
                    status: str = "silent: holding pose" if is_stale else "resumed"
                    print(f"[BRIDGE] rt/lowstate {status}", flush=True)
                if is_stale:
                    targets = dict(self._published)
                for mid, target_q in targets.items():
                    max_step: float = MAX_VEL_RAD_S[mid] * PERIOD_S
                    delta: float = min(max(target_q - self._published[mid], -max_step), max_step)
                    lo, hi = JOINT_LIMITS[mid]
                    q_next: float = min(max(self._published[mid] + delta, lo), hi)
                    self._published[mid] = q_next
                    self._msg.motor_cmd[mid].q = q_next
            self._msg.crc = self._crc.Crc(self._msg)
            if self.envoyer:
                self._pub.Write(self._msg)
            now_t: float = time.monotonic()
            self.worst_period_s = max(self.worst_period_s, now_t - last_t)
            last_t = now_t
            next_t = max(next_t + PERIOD_S, time.monotonic())
            time.sleep(max(0.0, next_t - time.monotonic()))

    def stop(self) -> None:
        """Signal the 250 Hz thread to exit."""
        self._stop_event.set()


def _load_case_entry(
    cases_json: pathlib.Path, case_id: int
) -> tuple[str, float, GripperTargets]:
    """Load tray cell parameters and compute case-bounded gripper targets."""
    raw: dict[str, Any] = json.loads(cases_json.read_text(encoding="utf-8"))
    if str(case_id) not in raw["cases"]:
        raise ValueError(f"Unknown case_id={case_id}")
    entry: dict[str, Any] = raw["cases"][str(case_id)]
    side: str = "right" if entry["bras"] == "droite" else "left"
    sx, sy = entry["taille"]
    diam, _ = entry["cylindre"]
    angle_mors: float = float(entry.get("angle_mors", 0.0))
    grip: GripperTargets = compute_case_gripper_targets(
        case_size_xy_m=(float(sx), float(sy)),
        angle_mors_deg=angle_mors,
        case_max_opening_m=float(entry.get("ouverture_max", 0.08194)),
        object_diam_m=float(diam),
    )
    return side, angle_mors, grip


def _solve_case_poses(
    xml_path: pathlib.Path,
    case_id: int,
    side: str,
    angle_mors: float,
    start_pose: dict[int, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, mujoco.MjModel, mujoco.MjData, tuple[int, ...]]:
    """Solve Clear, Above, Descend, and Lift IK poses and reject solutions exceeding tolerances."""
    model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(xml_path))
    data: mujoco.MjData = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    motors: tuple[int, ...] = RIGHT_ARM_MOTORS if side == "right" else LEFT_ARM_MOTORS
    q_idx: tuple[int, ...] = tuple(
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}")])
        for s in ARM_SUFFIXES
    )
    d_idx: tuple[int, ...] = tuple(
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}")])
        for s in ARM_SUFFIXES
    )
    lo: np.ndarray = np.array(
        [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}"), 0] for s in ARM_SUFFIXES],
        dtype=float,
    )
    hi: np.ndarray = np.array(
        [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}"), 1] for s in ARM_SUFFIXES],
        dtype=float,
    )
    site_id: int = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_dex1_tcp"))

    bid: int = -1
    for b_i in range(model.nbody):
        b_name: str | None = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_i)
        if b_name and b_name.startswith(f"inst_{case_id}_"):
            bid = b_i
            break
    if bid < 0:
        raise ValueError(f"Instrument body inst_{case_id}_* not found in {xml_path}")

    p0: np.ndarray = data.xpos[bid].copy()
    q_measured: np.ndarray = np.array([start_pose[m] for m in motors], dtype=float)
    sign_y: float = 1.0 if side == "right" else -1.0
    q_abduct: np.ndarray = q_measured.copy()
    q_abduct[1] = -0.58 * sign_y
    q_clear: np.ndarray = np.array([-0.25, -0.58 * sign_y, 0.0, -0.85, 0.0, 0.30, 0.0], dtype=float)
    fwd_grasp: np.ndarray = np.array([0.42, 0.10 * sign_y, -0.90], dtype=float)
    fwd_lift: np.ndarray = np.array([0.48, 0.12 * sign_y, -0.87], dtype=float)

    q_above, ep_a, _, pen_a = solve_anti_twist_ik(
        model, data, site_id, side, q_idx, d_idx, lo, hi,
        p0 + np.array([0.0, 0.0, 0.085]), fwd_grasp, q_clear, q_clear, angle_mors,
    )
    if ep_a > MAX_IK_POS_ERR_M or pen_a > MAX_IK_PEN_M:
        raise ValueError(
            f"IK failed on case {case_id} stage Above: pos_err={ep_a * 1e3:.1f}mm, pen={pen_a * 1e3:.1f}mm"
        )

    q_grasp, ep_g, _, pen_g = solve_anti_twist_ik(
        model, data, site_id, side, q_idx, d_idx, lo, hi,
        p0 + np.array([0.0, 0.0, 0.015]), fwd_grasp, q_above, q_above, angle_mors, single_seed=True,
    )
    if ep_g > MAX_IK_POS_ERR_M or pen_g > MAX_IK_PEN_M:
        raise ValueError(
            f"IK failed on case {case_id} stage Descend: pos_err={ep_g * 1e3:.1f}mm, pen={pen_g * 1e3:.1f}mm"
        )

    q_lift, ep_l, _, pen_l = solve_anti_twist_ik(
        model, data, site_id, side, q_idx, d_idx, lo, hi,
        p0 + np.array([0.03, -0.02 * sign_y, 0.105]), fwd_lift, q_grasp, q_grasp, angle_mors, single_seed=True,
    )
    if ep_l > MAX_IK_POS_ERR_M or pen_l > MAX_IK_PEN_M:
        raise ValueError(
            f"IK failed on case {case_id} stage Lift: pos_err={ep_l * 1e3:.1f}mm, pen={pen_l * 1e3:.1f}mm"
        )
    return q_measured, q_abduct, q_clear, q_above, q_grasp, q_lift, model, data, q_idx


def _build_case_stages(
    q_measured: np.ndarray,
    q_abduct: np.ndarray,
    q_clear: np.ndarray,
    q_above: np.ndarray,
    q_grasp: np.ndarray,
    q_lift: np.ndarray,
    grip: GripperTargets,
    jusqua: str | None = None,
) -> list[TrajectoryStage]:
    """Build ordered grasp stages with Abduct+Clear entry/exit, optionally stopping after `jusqua`."""
    all_stages: list[TrajectoryStage] = [
        TrajectoryStage("Abduct", q_abduct, grip.q_pre_open),
        TrajectoryStage("Clear", q_clear, grip.q_pre_open),
        TrajectoryStage("Above", q_above, grip.q_pre_open),
        TrajectoryStage("Descend", q_grasp, grip.q_pre_open),
        TrajectoryStage("Close", q_grasp, grip.q_close),
        TrajectoryStage("Lift", q_lift, grip.q_close),
        TrajectoryStage("Lower", q_grasp, grip.q_close),
        TrajectoryStage("Release", q_grasp, grip.q_pre_open),
        TrajectoryStage("Retract", q_above, grip.q_pre_open),
        TrajectoryStage("ClearReturn", q_clear, grip.q_pre_open),
        TrajectoryStage("AbductReturn", q_abduct, grip.q_pre_open),
        TrajectoryStage("Return", q_measured, 0.041),
    ]
    if jusqua is None:
        return all_stages
    trimmed: list[TrajectoryStage] = []
    for st in all_stages:
        trimmed.append(st)
        if st.name.lower() == jusqua.strip().lower():
            return trimmed
    valid_names: str = ", ".join(st.name for st in all_stages)
    raise ValueError(f"Unknown --jusqua stage '{jusqua}'. Valid: {valid_names}")


def plan_case_trajectory(
    xml_path: pathlib.Path,
    cases_json: pathlib.Path,
    case_id: int,
    start_pose: dict[int, float],
    jusqua: str | None = None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, list[TrajectoryStage]]:
    """Plan, verify 20ms collision-free path including return, and return stages."""
    side, angle_mors, grip = _load_case_entry(cases_json, case_id)
    q_measured, q_abduct, q_clear, q_above, q_grasp, q_lift, model, data, q_idx = _solve_case_poses(
        xml_path, case_id, side, angle_mors, start_pose
    )
    stages: list[TrajectoryStage] = _build_case_stages(
        q_measured, q_abduct, q_clear, q_above, q_grasp, q_lift, grip, jusqua=jusqua
    )
    motors: tuple[int, ...] = RIGHT_ARM_MOTORS if side == "right" else LEFT_ARM_MOTORS
    max_v: np.ndarray = np.array([MAX_VEL_RAD_S[m] for m in motors], dtype=float)
    check_waypoints: list[tuple[str, np.ndarray]] = [(st.name, st.q_arm) for st in stages]
    if jusqua is not None:
        check_waypoints.append(("ClearReturn", q_clear))
        check_waypoints.append(("AbductReturn", q_abduct))
        check_waypoints.append(("Return", q_measured))
    verify_trajectory_collision_free(
        model, data, side, q_idx, check_waypoints, q_measured, max_v, dt_s=0.02, max_pen_m=MAX_IK_PEN_M
    )
    return side, q_abduct, q_clear, q_above, stages


def wait_until_reached(
    bridge: G1DRealBridge,
    pub_thread: threading.Thread,
    desired: dict[int, float],
    timeout_s: float,
    tol_rad: float = 0.01,
    meas_tol_rad: float = 0.16,
    stall_tol_rad: float = 0.55,
    stall_timeout_s: float = 0.80,
) -> None:
    """Wait until targeted joints reach target (and measured pose when active) or abort on stall."""
    deadline: float = time.monotonic() + timeout_s
    stall_since: float | None = None
    while time.monotonic() < deadline:
        if not pub_thread.is_alive():
            raise RuntimeError("250 Hz publishing thread died unexpectedly")
        cur: dict[int, float] = bridge.published_pose()
        pub_ok: bool = all(abs(cur[mid] - tgt) < tol_rad for mid, tgt in desired.items())
        if not bridge.envoyer:
            if pub_ok:
                return
            time.sleep(0.02)
            continue

        arm_ids: list[int] = [
            mid for mid in desired if mid not in (LEFT_GRIPPER_MOTOR, RIGHT_GRIPPER_MOTOR)
        ]
        meas: dict[int, float] = bridge.measured_pose()
        if arm_ids:
            worst_follow_err: float = max(abs(cur[mid] - meas[mid]) for mid in arm_ids)
            if worst_follow_err > stall_tol_rad:
                if stall_since is None:
                    stall_since = time.monotonic()
                elif time.monotonic() - stall_since > stall_timeout_s:
                    raise RuntimeError(
                        f"Arm blocked: following error {worst_follow_err:.3f} rad > {stall_tol_rad:.2f} rad"
                    )
            else:
                stall_since = None

        meas_ok: bool = all(abs(meas[mid] - desired[mid]) < meas_tol_rad for mid in arm_ids)
        if pub_ok and meas_ok:
            return
        time.sleep(0.02)
    cur_end: dict[int, float] = bridge.published_pose()
    max_err: float = max(abs(cur_end[mid] - tgt) for mid, tgt in desired.items())
    raise TimeoutError(f"Stage timed out after {timeout_s:.1f}s (max_err={max_err:.3f} rad)")


CELL_STAGES: frozenset[str] = frozenset({"Descend", "Close", "Lift", "Lower", "Release"})


def safe_shutdown_return(
    bridge: G1DRealBridge,
    pub_thread: threading.Thread,
    start_pose: dict[int, float],
    planned_side: str | None,
    q_clear_safe: np.ndarray | None,
    q_above_safe: np.ndarray | None,
    in_cell: bool,
    needs_return: bool,
    q_abduct_safe: np.ndarray | None = None,
) -> list[str]:
    """Return safely to start_pose (via Above only if in_cell) and report any errors."""
    errors: list[str] = []
    if not needs_return:
        return errors

    steps: list[tuple[str, np.ndarray | None, float, float]] = []
    if in_cell and planned_side is not None and q_above_safe is not None:
        steps.append(("Above", q_above_safe, 8.0, 0.02))
    if planned_side is not None and q_clear_safe is not None:
        steps.append(("ClearReturn", q_clear_safe, 8.0, 0.02))
    if planned_side is not None and q_abduct_safe is not None:
        steps.append(("AbductReturn", q_abduct_safe, 8.0, 0.02))
    steps.append(("Return", None, 10.0, 0.01))

    for step_name, arm_q, timeout_s, tol_rad in steps:
        if not pub_thread.is_alive():
            msg: str = f"retour '{step_name}' impossible: thread 250 Hz arrete"
            errors.append(msg)
            print(f"[BRIDGE] ERREUR retour securite : {msg}", flush=True)
            break
        if arm_q is not None and planned_side is not None:
            desired: dict[int, float] = bridge.set_arm_targets(planned_side, arm_q, 0.041)
        else:
            desired = dict(start_pose)
            for mid, q0 in start_pose.items():
                bridge.set_target(mid, q0)
        try:
            wait_until_reached(bridge, pub_thread, desired, timeout_s, tol_rad=tol_rad)
        except (TimeoutError, RuntimeError) as exc:
            err_msg: str = f"retour '{step_name}' echoue: {exc}"
            errors.append(err_msg)
            print(f"[BRIDGE] ERREUR retour securite : {err_msg}", flush=True)
    return errors


def parse_args() -> BridgeConfig:
    """Parse command-line options for the 250 Hz G1-D bridge."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Safe 250 Hz G1-D DDS bridge (dry-run by default; pass --envoyer to publish)"
    )
    parser.add_argument("--interface", required=True, help="Network interface connected to robot or lo")
    parser.add_argument("--domain", type=int, default=0, help="CycloneDDS domain (0=robot, 1=sim)")
    parser.add_argument("--envoyer", action="store_true", help="Publish rt/lowcmd (default is dry-run)")
    parser.add_argument("--case", type=int, default=None, help="Optional plateau case 1..9 to execute")
    parser.add_argument("--jusqua", type=str, default=None, help="Optional stop stage (e.g. Above)")
    parser.add_argument("--dry-run-duration", type=float, default=3.0, help="Seconds in idle dry-run")
    ns = parser.parse_args()
    return BridgeConfig(
        interface=str(ns.interface),
        domain_id=int(ns.domain),
        envoyer=bool(ns.envoyer),
        case_id=ns.case,
        jusqua=ns.jusqua,
        dry_run_duration_s=float(ns.dry_run_duration),
    )


def main() -> int:
    """Arm from measured pose, plan and validate trajectory, publish at 250 Hz, and exit cleanly."""
    cfg: BridgeConfig = parse_args()
    root_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    xml_path: pathlib.Path = root_dir / "mujoco" / "unitree_G1_D_plateau.xml"
    cases_json: pathlib.Path = root_dir / "config" / "cases_plateau9.json"

    bridge: G1DRealBridge = G1DRealBridge(cfg.interface, cfg.domain_id, envoyer=cfg.envoyer)
    start_pose: dict[int, float] = bridge.arm_from_lowstate()
    mode_str: str = "ENVOYER (ACTIF)" if cfg.envoyer else "DRY-RUN (AUCUN ENVOI)"
    print(f"[BRIDGE] mode={mode_str} domain={cfg.domain_id} iface={cfg.interface}", flush=True)
    print(f"[BRIDGE] pose mesuree depart : { {k: round(v, 3) for k, v in start_pose.items()} }", flush=True)

    planned_side: str | None = None
    q_abduct_safe: np.ndarray | None = None
    q_clear_safe: np.ndarray | None = None
    q_above_safe: np.ndarray | None = None
    stages: list[TrajectoryStage] = []
    if cfg.case_id is not None:
        planned_side, q_abduct_safe, q_clear_safe, q_above_safe, stages = plan_case_trajectory(
            xml_path, cases_json, cfg.case_id, start_pose, jusqua=cfg.jusqua
        )
        print(f"[BRIDGE] plan valide ({len(stages)} etapes, side={planned_side}) :", flush=True)
        for st in stages:
            print(
                f"  - {st.name:8s} q={np.round(st.q_arm, 3).tolist()} grip_rad={st.grip_slide_m * SLIDE_TO_RAD:.2f}",
                flush=True,
            )

    if cfg.envoyer:
        input("[BRIDGE] Appuyez sur Entree pour demarrer la publication 250 Hz (E-STOP en main) ")

    pub_thread: threading.Thread = threading.Thread(target=bridge.publish_loop, daemon=True)
    pub_thread.start()

    in_cell: bool = False
    needs_return: bool = False
    try:
        if stages and planned_side is not None:
            for st in stages:
                needs_return = True
                if st.name in CELL_STAGES:
                    in_cell = True
                desired: dict[int, float] = bridge.set_arm_targets(planned_side, st.q_arm, st.grip_slide_m)
                print(
                    f"[BRIDGE] stage={st.name} side={planned_side} q={np.round(st.q_arm, 3).tolist()} "
                    f"grip_rad={st.grip_slide_m * SLIDE_TO_RAD:.2f}",
                    flush=True,
                )
                wait_until_reached(bridge, pub_thread, desired, st.timeout_s)
                if st.name == "Retract":
                    in_cell = False
                elif st.name == "Return":
                    needs_return = False
        else:
            t_end: float = time.monotonic() + cfg.dry_run_duration_s
            while pub_thread.is_alive() and (cfg.envoyer or time.monotonic() < t_end):
                pose_now: dict[int, float] = bridge.published_pose()
                print(f"[DRY-RUN] cibles={ {k: round(v, 3) for k, v in pose_now.items()} }", flush=True)
                time.sleep(0.5)
    finally:
        try:
            safe_shutdown_return(
                bridge=bridge,
                pub_thread=pub_thread,
                start_pose=start_pose,
                planned_side=planned_side,
                q_clear_safe=q_clear_safe,
                q_above_safe=q_above_safe,
                in_cell=in_cell,
                needs_return=needs_return,
                q_abduct_safe=q_abduct_safe,
            )
        finally:
            bridge.stop()
            pub_thread.join(timeout=1.0)
            print(
                f"[BRIDGE] arrete ; pire ecart publication : {bridge.worst_period_s * 1000.0:.1f} ms",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

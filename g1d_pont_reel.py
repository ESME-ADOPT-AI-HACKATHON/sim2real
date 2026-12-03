from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import pathlib
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

if str(pathlib.Path(__file__).resolve().parent / "mujoco") not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "mujoco"))

from ik_grasp_planner import GripperTargets, compute_case_gripper_targets, solve_anti_twist_ik


N_MOTORS: int = 35
PERIOD_S: float = 1.0 / 250.0
LOWSTATE_STALE_S: float = 0.5
SLIDE_TO_RAD: float = 5.2 / 0.041

LEFT_ARM_MOTORS: Tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_MOTORS: Tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)
LEFT_GRIPPER_MOTOR: int = 31
RIGHT_GRIPPER_MOTOR: int = 33

ARM_SUFFIXES: Tuple[str, ...] = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)

JOINT_LIMITS: Dict[int, Tuple[float, float]] = {
    15: (-3.05, 2.64),
    16: (-1.55, 2.22),
    17: (-2.58, 2.58),
    18: (-1.01, 2.06),
    19: (-1.90, 1.90),
    20: (-1.50, 1.50),
    21: (-1.50, 1.50),
    22: (-3.05, 2.64),
    23: (-2.22, 1.55),
    24: (-2.58, 2.58),
    25: (-1.01, 2.06),
    26: (-1.90, 1.90),
    27: (-1.50, 1.50),
    28: (-1.50, 1.50),
    31: (0.0, 5.2),
    33: (0.0, 5.2),
}

MAX_VEL_RAD_S: Dict[int, float] = {
    15: 0.7,
    16: 0.7,
    17: 0.7,
    18: 0.7,
    19: 1.0,
    20: 1.0,
    21: 1.0,
    22: 0.7,
    23: 0.7,
    24: 0.7,
    25: 0.7,
    26: 1.0,
    27: 1.0,
    28: 1.0,
    31: 2.0,
    33: 2.0,
}


@dataclass(frozen=True)
class BridgeConfig:
    interface: str
    domain_id: int = 0
    envoyer: bool = False
    case_id: Optional[int] = None
    listen_dds: bool = False
    dry_run_duration_s: float = 4.0


def motor_gains(motor_idx: int) -> Tuple[float, float]:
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
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.envoyer: bool = envoyer
        self.worst_period_s: float = 0.0
        self._lock: threading.Lock = threading.Lock()
        self._state: Any = None
        self._t_state: float = 0.0
        self._targets: Dict[int, float] = {}
        self._published: Dict[int, float] = {}
        self._pending_case: Optional[int] = None
        self._stop_event: threading.Event = threading.Event()

        ChannelFactoryInitialize(domain_id, interface)
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_lowstate, 10)
        self._sub_grasp = ChannelSubscriber("rt/tars/grasp_cmd", String_)
        self._sub_grasp.Init(self._on_grasp_cmd, 10)
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._msg = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()

    def _on_lowstate(self, msg: Any) -> None:
        with self._lock:
            self._state = msg
            self._t_state = time.monotonic()

    def _on_grasp_cmd(self, msg: Any) -> None:
        try:
            payload: Dict[str, Any] = json.loads(str(msg.data))
            cid: int = int(payload.get("case_id", 0))
            if 1 <= cid <= 9:
                with self._lock:
                    self._pending_case = cid
        except (ValueError, TypeError, AttributeError):
            return

    def pop_pending_case(self) -> Optional[int]:
        with self._lock:
            cid: Optional[int] = self._pending_case
            self._pending_case = None
            return cid

    def arm_from_lowstate(self, timeout_s: float = 3.0) -> Dict[int, float]:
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
        lo, hi = JOINT_LIMITS[motor_idx]
        clamped: float = min(max(float(q_rad), lo), hi)
        with self._lock:
            self._targets[motor_idx] = clamped

    def set_arm_targets(
        self,
        side: str,
        q_arm: np.ndarray,
        grip_slide_m: float,
    ) -> None:
        motors: Tuple[int, ...] = RIGHT_ARM_MOTORS if side == "right" else LEFT_ARM_MOTORS
        grip_motor: int = RIGHT_GRIPPER_MOTOR if side == "right" else LEFT_GRIPPER_MOTOR
        grip_rad: float = float(np.clip(grip_slide_m * SLIDE_TO_RAD, 0.0, 5.2))
        for idx, mid in enumerate(motors):
            self.set_target(mid, float(q_arm[idx]))
        self.set_target(grip_motor, grip_rad)

    def published_pose(self) -> Dict[int, float]:
        with self._lock:
            return dict(self._published)

    def publish_loop(self) -> None:
        next_t: float = time.monotonic()
        last_t: float = next_t
        stale_logged: bool = False
        while not self._stop_event.is_set():
            with self._lock:
                targets: Dict[int, float] = dict(self._targets)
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
            next_t += PERIOD_S
            time.sleep(max(0.0, next_t - time.monotonic()))

    def stop(self) -> None:
        self._stop_event.set()


def plan_case_trajectory(
    xml_path: pathlib.Path,
    cases_json: pathlib.Path,
    case_id: int,
    start_pose: Dict[int, float],
) -> Tuple[str, List[Tuple[str, np.ndarray, float, float]]]:
    raw: Dict[str, Any] = json.loads(cases_json.read_text(encoding="utf-8"))
    entry: Dict[str, Any] = raw["cases"][str(case_id)]
    side: str = "right" if entry["bras"] == "droite" else "left"
    sign_y: float = 1.0 if side == "right" else -1.0
    sx, sy = entry["taille"]
    diam, _ = entry["cylindre"]
    grip: GripperTargets = compute_case_gripper_targets(
        case_size_xy_m=(float(sx), float(sy)),
        angle_mors_deg=float(entry.get("angle_mors", 0.0)),
        case_max_opening_m=float(entry.get("ouverture_max", 0.08194)),
        object_diam_m=float(diam),
    )

    model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(xml_path))
    data: mujoco.MjData = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    motors: Tuple[int, ...] = RIGHT_ARM_MOTORS if side == "right" else LEFT_ARM_MOTORS
    q_idx_list: List[int] = []
    d_idx_list: List[int] = []
    lo_list: List[float] = []
    hi_list: List[float] = []
    for suf in ARM_SUFFIXES:
        jid: int = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{suf}")
        q_idx_list.append(int(model.jnt_qposadr[jid]))
        d_idx_list.append(int(model.jnt_dofadr[jid]))
        lo_list.append(float(model.jnt_range[jid, 0]))
        hi_list.append(float(model.jnt_range[jid, 1]))
    q_idx: Tuple[int, ...] = tuple(q_idx_list)
    d_idx: Tuple[int, ...] = tuple(d_idx_list)
    lo: np.ndarray = np.array(lo_list, dtype=float)
    hi: np.ndarray = np.array(hi_list, dtype=float)
    site_id: int = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_dex1_tcp"))

    q_measured: np.ndarray = np.array([start_pose[m] for m in motors], dtype=float)
    bid: int = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"inst_{case_id}_{entry['nom']}"))
    if bid < 0:
        for b_i in range(model.nbody):
            b_name: Optional[str] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_i)
            if b_name and b_name.startswith(f"inst_{case_id}_"):
                bid = b_i
                break
    p0: np.ndarray = data.xpos[bid].copy()
    fwd_down: np.ndarray = np.array([0.25, 0.10 * sign_y, -0.96], dtype=float)
    q_above: np.ndarray = solve_anti_twist_ik(
        model, data, site_id, side, q_idx, d_idx, lo, hi,
        p0 + np.array([0.0, 0.0, 0.12]), fwd_down, q_measured, q_measured,
    )
    q_grasp: np.ndarray = solve_anti_twist_ik(
        model, data, site_id, side, q_idx, d_idx, lo, hi,
        p0 + np.array([0.0, 0.0, 0.015]), fwd_down, q_above, q_above, single_seed=True,
    )
    q_lift: np.ndarray = solve_anti_twist_ik(
        model, data, site_id, side, q_idx, d_idx, lo, hi,
        p0 + np.array([0.05, -0.04 * sign_y, 0.20]), np.array([0.65, 0.15 * sign_y, -0.74]),
        q_grasp, q_grasp, single_seed=True,
    )
    stages: List[Tuple[str, np.ndarray, float, float]] = [
        ("Above", q_above, grip.q_pre_open, 1.5),
        ("Descend", q_grasp, grip.q_pre_open, 1.5),
        ("Close", q_grasp, grip.q_close, 1.2),
        ("Lift", q_lift, grip.q_close, 1.8),
        ("Lower", q_grasp, grip.q_close, 1.5),
        ("Release", q_grasp, grip.q_pre_open, 1.0),
        ("Retract", q_above, grip.q_pre_open, 1.2),
        ("Return", q_measured, 0.041, 1.5),
    ]
    return side, stages


def parse_args() -> BridgeConfig:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Safe 250 Hz G1-D DDS bridge (dry-run by default; pass --envoyer to publish)"
    )
    parser.add_argument("--interface", required=True, help="Network interface connected to robot or lo")
    parser.add_argument("--domain", type=int, default=0, help="CycloneDDS domain ID (0=real robot, 1=unitree_mujoco)")
    parser.add_argument("--envoyer", action="store_true", help="Actually publish rt/lowcmd (default is dry-run)")
    parser.add_argument("--case", type=int, default=None, help="Optional plateau case 1..9 to execute")
    parser.add_argument("--listen", action="store_true", help="Listen for rt/tars/grasp_cmd triggers")
    parser.add_argument("--dry-run-duration", type=float, default=3.0, help="Seconds to log in dry-run idle mode")
    ns = parser.parse_args()
    return BridgeConfig(
        interface=str(ns.interface),
        domain_id=int(ns.domain),
        envoyer=bool(ns.envoyer),
        case_id=ns.case,
        listen_dds=bool(ns.listen),
        dry_run_duration_s=float(ns.dry_run_duration),
    )


def main() -> int:
    cfg: BridgeConfig = parse_args()
    root_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    xml_path: pathlib.Path = root_dir / "mujoco" / "unitree_G1_D_plateau.xml"
    cases_json: pathlib.Path = root_dir / "config" / "cases_plateau9.json"

    bridge: G1DRealBridge = G1DRealBridge(cfg.interface, cfg.domain_id, envoyer=cfg.envoyer)
    start_pose: Dict[int, float] = bridge.arm_from_lowstate()
    mode_str: str = "ENVOYER (ACTIF)" if cfg.envoyer else "DRY-RUN (AUCUN ENVOI)"
    print(f"[BRIDGE] mode={mode_str} domain={cfg.domain_id} iface={cfg.interface}", flush=True)
    print(f"[BRIDGE] pose mesuree depart : { {k: round(v, 3) for k, v in start_pose.items()} }", flush=True)

    if cfg.envoyer:
        input("[BRIDGE] Appuyez sur Entree pour demarrer la publication 250 Hz (E-STOP en main) ")

    pub_thread: threading.Thread = threading.Thread(target=bridge.publish_loop, daemon=True)
    pub_thread.start()

    try:
        if cfg.case_id is not None:
            side, stages = plan_case_trajectory(xml_path, cases_json, cfg.case_id, start_pose)
            for name, q_tgt, grip_m, hold_s in stages:
                bridge.set_arm_targets(side, q_tgt, grip_m)
                print(
                    f"[BRIDGE] stage={name} side={side} q={np.round(q_tgt, 3).tolist()} grip_rad={grip_m * SLIDE_TO_RAD:.2f}",
                    flush=True,
                )
                time.sleep(hold_s)
        elif cfg.listen_dds:
            print("[BRIDGE] En attente de rt/tars/grasp_cmd (Ctrl-C pour quitter)...", flush=True)
            while pub_thread.is_alive():
                cid: Optional[int] = bridge.pop_pending_case()
                if cid is not None:
                    side, stages = plan_case_trajectory(xml_path, cases_json, cid, bridge.published_pose())
                    for name, q_tgt, grip_m, hold_s in stages:
                        bridge.set_arm_targets(side, q_tgt, grip_m)
                        time.sleep(hold_s)
                time.sleep(0.05)
        else:
            t_end: float = time.monotonic() + cfg.dry_run_duration_s
            while pub_thread.is_alive() and (cfg.envoyer or time.monotonic() < t_end):
                pose_now: Dict[int, float] = bridge.published_pose()
                print(f"[DRY-RUN] cibles={ {k: round(v, 3) for k, v in pose_now.items()} }", flush=True)
                time.sleep(0.5)
    finally:
        for mid, q0 in start_pose.items():
            bridge.set_target(mid, q0)
        deadline: float = time.monotonic() + 8.0
        while pub_thread.is_alive() and time.monotonic() < deadline:
            cur: Dict[int, float] = bridge.published_pose()
            if all(abs(cur[mid] - q0) < 0.01 for mid, q0 in start_pose.items()):
                break
            time.sleep(0.05)
        bridge.stop()
        pub_thread.join(timeout=1.0)
        print(f"[BRIDGE] arrete ; pire ecart publication : {bridge.worst_period_s * 1000.0:.1f} ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

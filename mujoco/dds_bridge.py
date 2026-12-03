from dataclasses import dataclass
import json
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


LEFT_ARM_INDICES: Tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_INDICES: Tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)
WAIST_YAW_INDEX: int = 12
WAIST_PITCH_INDEX: int = 14
K_ARM_SDK_WEIGHT_INDEX: int = 29

ARM_JOINT_LIMITS: Tuple[Tuple[float, float], ...] = (
    (-3.0892, 2.6704),
    (-2.2515, 2.2515),
    (-2.6180, 2.6180),
    (-1.0472, 2.0944),
    (-1.97222, 1.97222),
    (-1.61443, 1.61443),
    (-1.61443, 1.61443),
)
RIGHT_ROLL_LIMITS: Tuple[float, float] = (-2.2515, 1.5882)
LEFT_ROLL_LIMITS: Tuple[float, float] = (-1.5882, 2.2515)


@dataclass(frozen=True)
class DdsBridgeConfig:
    enabled: bool = True
    mirror_real: bool = False
    domain_id: int = 0
    iface: str = "lo"
    cmd_timeout_s: float = 0.50
    state_stale_s: float = 0.45
    max_arm_vel_rad_s: float = 0.70
    max_wrist_vel_rad_s: float = 1.60
    kp_shoulder_elbow: float = 45.0
    kd_shoulder_elbow: float = 2.0
    kp_wrist: float = 18.0
    kd_wrist: float = 1.0
    kp_dex1: float = 25.0
    kd_dex1: float = 1.0
    topic_lowstate: str = "rt/lowstate"
    topic_arm_sdk: str = "rt/arm_sdk"
    topic_lowcmd: str = "rt/lowcmd"
    topic_hand_l_state: str = "rt/dex1/left/state"
    topic_hand_r_state: str = "rt/dex1/right/state"
    topic_hand_l_cmd: str = "rt/dex1/left/cmd"
    topic_hand_r_cmd: str = "rt/dex1/right/cmd"
    topic_vision: str = "rt/tars/vision_detections"
    topic_grasp_cmd: str = "rt/tars/grasp_cmd"
    topic_audio_msg: str = "rt/audio_msg"
    topic_lidar_ut: str = "rt/utlidar/cloud"
    topic_lidar_ut_deskew: str = "rt/utlidar/cloud_deskewed"
    topic_lidar_livox: str = "rt/livox/lidar"


@dataclass(frozen=True)
class DdsSnapshotStats:
    connected: bool
    mirror_real: bool
    armed: bool
    iface: str
    domain_id: int
    tx_lowstate: int
    tx_arm_cmd: int
    tx_vision: int
    rx_arm_cmd: int
    rx_lowstate: int
    rx_lidar: int
    rx_grasp_cmd: int
    ext_arm_active: bool
    last_error: str


@dataclass(frozen=True)
class RealRobotFeedback:
    has_lowstate: bool
    state_age_s: float
    tick: int
    mode_machine: int
    fault_count: int
    q_left: Tuple[float, ...]
    q_right: Tuple[float, ...]
    imu_rpy_deg: Tuple[float, float, float]
    dex1_l_mm: float
    dex1_r_mm: float
    armed: bool
    arm_weight: float
    has_real_lidar: bool
    lidar_topic: str
    lidar_age_s: float
    lidar_pts_xy: np.ndarray


def _clamp_arm_vec(q_arm: np.ndarray, side: str) -> np.ndarray:
    out: np.ndarray = np.asarray(q_arm, dtype=float).copy()
    roll_lim: Tuple[float, float] = RIGHT_ROLL_LIMITS if side == "right" else LEFT_ROLL_LIMITS
    for idx, (lo, hi) in enumerate(ARM_JOINT_LIMITS):
        if idx == 1:
            lo, hi = roll_lim
        out[idx] = float(np.clip(out[idx], lo + 0.03, hi - 0.03))
    return out


def _decode_pointcloud2_xy(msg: Any) -> Optional[np.ndarray]:
    point_step: int = int(getattr(msg, "point_step", 0))
    fields = getattr(msg, "fields", None)
    raw = getattr(msg, "data", None)
    if point_step < 12 or not fields or not raw:
        return None
    offsets: Dict[str, Tuple[int, int]] = {
        str(f.name): (int(f.offset), int(f.datatype)) for f in fields if str(f.name) in ("x", "y", "z")
    }
    if "x" not in offsets or "y" not in offsets:
        return None
    if offsets["x"][1] != 7 or offsets["y"][1] != 7:
        return None
    buf: bytes = bytes(raw)
    n_pts: int = len(buf) // point_step
    if n_pts <= 0:
        return None
    stride_f32: int = max(1, (n_pts + 1199) // 1200)
    raw_u8: np.ndarray = np.frombuffer(buf[: n_pts * point_step], dtype=np.uint8).reshape(n_pts, point_step)
    sampled: np.ndarray = raw_u8[::stride_f32]
    ox: int = offsets["x"][0]
    oy: int = offsets["y"][0]
    x_val: np.ndarray = np.frombuffer(sampled[:, ox : ox + 4].tobytes(), dtype=np.float32).astype(float)
    y_val: np.ndarray = np.frombuffer(sampled[:, oy : oy + 4].tobytes(), dtype=np.float32).astype(float)
    valid: np.ndarray = np.isfinite(x_val) & np.isfinite(y_val)
    if "z" in offsets and offsets["z"][1] == 7:
        oz: int = offsets["z"][0]
        z_val: np.ndarray = np.frombuffer(sampled[:, oz : oz + 4].tobytes(), dtype=np.float32).astype(float)
        valid &= np.isfinite(z_val) & (z_val > -0.15) & (z_val < 1.35)
    r2: np.ndarray = x_val * x_val + y_val * y_val
    valid &= (r2 > 0.04) & (r2 < 12.25)
    if not np.any(valid):
        return None
    return np.column_stack([x_val[valid], y_val[valid]])


def _quat_to_rpy(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp: float = 2.0 * (w * x + y * z)
    cosr_cosp: float = 1.0 - 2.0 * (x * x + y * y)
    roll: float = math.atan2(sinr_cosp, cosr_cosp)
    sinp: float = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch: float = math.asin(sinp)
    siny_cosp: float = 2.0 * (w * z + x * y)
    cosy_cosp: float = 1.0 - 2.0 * (y * y + z * z)
    yaw: float = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class G1DDdsBridge:
    """CycloneDDS Sim2Real bridge speaking native Unitree G1 unitree_hg topics."""

    def __init__(self, cfg: DdsBridgeConfig, name_to_case: Dict[str, int]) -> None:
        self._cfg: DdsBridgeConfig = cfg
        self._name_to_case: Dict[str, int] = dict(name_to_case)
        self._lock: threading.Lock = threading.Lock()
        self._connected: bool = False
        self._last_error: str = "disabled" if not cfg.enabled else ""
        self._tx_lowstate: int = 0
        self._tx_arm_cmd: int = 0
        self._tx_vision: int = 0
        self._rx_arm_cmd: int = 0
        self._rx_lowstate: int = 0
        self._rx_lidar: int = 0
        self._rx_grasp_cmd: int = 0
        self._tick: int = 0

        self._ext_q_left: np.ndarray = np.zeros(7, dtype=float)
        self._ext_q_right: np.ndarray = np.zeros(7, dtype=float)
        self._ext_weight: float = 0.0
        self._ext_arm_ts: float = 0.0
        self._ext_grip_l: Optional[float] = None
        self._ext_grip_r: Optional[float] = None
        self._pending_case: Optional[int] = None
        self._voice_messages: List[Tuple[str, str]] = []

        self._real_q_left: np.ndarray = np.zeros(7, dtype=float)
        self._real_q_right: np.ndarray = np.zeros(7, dtype=float)
        self._real_imu_rpy: np.ndarray = np.zeros(3, dtype=float)
        self._real_tick: int = 0
        self._real_mode_machine: int = 1
        self._real_fault_count: int = 0
        self._real_lowstate_ts: float = 0.0
        self._real_dex1_l_mm: float = 41.0
        self._real_dex1_r_mm: float = 41.0

        self._real_lidar_xy: np.ndarray = np.zeros((0, 2), dtype=float)
        self._real_lidar_ts: float = 0.0
        self._real_lidar_topic: str = ""

        self._mirror_armed: bool = False
        self._arm_weight: float = 0.0
        self._sent_q_left: np.ndarray = np.zeros(7, dtype=float)
        self._sent_q_right: np.ndarray = np.zeros(7, dtype=float)

        self._pub_lowstate: Any = None
        self._pub_hand_l: Any = None
        self._pub_hand_r: Any = None
        self._pub_arm_sdk: Any = None
        self._pub_hand_l_cmd: Any = None
        self._pub_hand_r_cmd: Any = None
        self._pub_vision: Any = None
        self._subs: List[Any] = []

        self._lowstate_msg: Any = None
        self._hand_l_msg: Any = None
        self._hand_r_msg: Any = None
        self._arm_cmd_msg: Any = None
        self._hand_l_cmd_msg: Any = None
        self._hand_r_cmd_msg: Any = None
        self._vision_msg: Any = None
        self._crc: Any = None

        if cfg.enabled:
            self._init_dds()

    def _init_dds(self) -> None:
        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import (
                std_msgs_msg_dds__String_,
                unitree_hg_msg_dds__HandCmd_,
                unitree_hg_msg_dds__HandState_,
                unitree_hg_msg_dds__LowCmd_,
                unitree_hg_msg_dds__LowState_,
            )
            from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
            from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (
                HandCmd_,
                HandState_,
                LowCmd_,
                LowState_,
            )
            from unitree_sdk2py.utils.crc import CRC

            ChannelFactoryInitialize(self._cfg.domain_id, self._cfg.iface)
            self._crc = CRC()
            self._vision_msg = std_msgs_msg_dds__String_()
            self._pub_vision = ChannelPublisher(self._cfg.topic_vision, String_)
            self._pub_vision.Init()

            sub_gr = ChannelSubscriber(self._cfg.topic_grasp_cmd, String_)
            sub_gr.Init(self._on_grasp_cmd, 10)
            sub_au = ChannelSubscriber(self._cfg.topic_audio_msg, String_)
            sub_au.Init(self._on_audio_msg, 10)
            self._subs = [sub_gr, sub_au]

            if self._cfg.mirror_real:
                self._arm_cmd_msg = unitree_hg_msg_dds__LowCmd_()
                self._hand_l_cmd_msg = unitree_hg_msg_dds__HandCmd_()
                self._hand_r_cmd_msg = unitree_hg_msg_dds__HandCmd_()

                self._pub_arm_sdk = ChannelPublisher(self._cfg.topic_arm_sdk, LowCmd_)
                self._pub_arm_sdk.Init()
                self._pub_hand_l_cmd = ChannelPublisher(self._cfg.topic_hand_l_cmd, HandCmd_)
                self._pub_hand_l_cmd.Init()
                self._pub_hand_r_cmd = ChannelPublisher(self._cfg.topic_hand_r_cmd, HandCmd_)
                self._pub_hand_r_cmd.Init()

                sub_ls = ChannelSubscriber(self._cfg.topic_lowstate, LowState_)
                sub_ls.Init(self._on_real_lowstate, 10)
                sub_hs_l = ChannelSubscriber(self._cfg.topic_hand_l_state, HandState_)
                sub_hs_l.Init(lambda msg: self._on_real_handstate(msg, side="left"), 10)
                sub_hs_r = ChannelSubscriber(self._cfg.topic_hand_r_state, HandState_)
                sub_hs_r.Init(lambda msg: self._on_real_handstate(msg, side="right"), 10)
                sub_lut = ChannelSubscriber(self._cfg.topic_lidar_ut, PointCloud2_)
                sub_lut.Init(lambda msg: self._on_real_lidar(msg, self._cfg.topic_lidar_ut), 5)
                sub_lud = ChannelSubscriber(self._cfg.topic_lidar_ut_deskew, PointCloud2_)
                sub_lud.Init(lambda msg: self._on_real_lidar(msg, self._cfg.topic_lidar_ut_deskew), 5)
                sub_liv = ChannelSubscriber(self._cfg.topic_lidar_livox, PointCloud2_)
                sub_liv.Init(lambda msg: self._on_real_lidar(msg, self._cfg.topic_lidar_livox), 5)
                self._subs.extend([sub_ls, sub_hs_l, sub_hs_r, sub_lut, sub_lud, sub_liv])
            else:
                self._lowstate_msg = unitree_hg_msg_dds__LowState_()
                self._lowstate_msg.version = [1, 0]
                self._lowstate_msg.mode_pr = 0
                self._lowstate_msg.mode_machine = 1
                self._hand_l_msg = unitree_hg_msg_dds__HandState_()
                self._hand_r_msg = unitree_hg_msg_dds__HandState_()

                self._pub_lowstate = ChannelPublisher(self._cfg.topic_lowstate, LowState_)
                self._pub_lowstate.Init()
                self._pub_hand_l = ChannelPublisher(self._cfg.topic_hand_l_state, HandState_)
                self._pub_hand_l.Init()
                self._pub_hand_r = ChannelPublisher(self._cfg.topic_hand_r_state, HandState_)
                self._pub_hand_r.Init()

                sub_arm = ChannelSubscriber(self._cfg.topic_arm_sdk, LowCmd_)
                sub_arm.Init(lambda msg: self._on_lowcmd(msg, is_arm_sdk=True), 10)
                sub_low = ChannelSubscriber(self._cfg.topic_lowcmd, LowCmd_)
                sub_low.Init(lambda msg: self._on_lowcmd(msg, is_arm_sdk=False), 10)
                sub_hl = ChannelSubscriber(self._cfg.topic_hand_l_cmd, HandCmd_)
                sub_hl.Init(lambda msg: self._on_hand_cmd(msg, side="left"), 10)
                sub_hr = ChannelSubscriber(self._cfg.topic_hand_r_cmd, HandCmd_)
                sub_hr.Init(lambda msg: self._on_hand_cmd(msg, side="right"), 10)
                self._subs.extend([sub_arm, sub_low, sub_hl, sub_hr])

            self._connected = True
            self._last_error = ""
        except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
            self._connected = False
            self._last_error = f"{type(exc).__name__}: {exc}"

    def _on_real_lowstate(self, msg: Any) -> None:
        try:
            motors = msg.motor_state
            q_l: np.ndarray = np.array([float(motors[idx].q) for idx in LEFT_ARM_INDICES], dtype=float)
            q_r: np.ndarray = np.array([float(motors[idx].q) for idx in RIGHT_ARM_INDICES], dtype=float)
            faults: int = sum(1 for idx in LEFT_ARM_INDICES + RIGHT_ARM_INDICES if int(motors[idx].motorstate) != 0)
            rpy_deg: np.ndarray = np.degrees(np.array(msg.imu_state.rpy, dtype=float))
            with self._lock:
                self._real_q_left = q_l
                self._real_q_right = q_r
                self._real_imu_rpy = rpy_deg
                self._real_tick = int(getattr(msg, "tick", 0))
                self._real_mode_machine = int(getattr(msg, "mode_machine", 1))
                self._real_fault_count = faults
                self._real_lowstate_ts = time.monotonic()
                self._rx_lowstate += 1
        except (AttributeError, IndexError, TypeError, ValueError):
            return

    def _on_real_handstate(self, msg: Any, side: str) -> None:
        try:
            motors = msg.motor_state
            if not motors:
                return
            mm: float = float(motors[0].q) * 1000.0
            with self._lock:
                if side == "left":
                    self._real_dex1_l_mm = mm
                else:
                    self._real_dex1_r_mm = mm
        except (AttributeError, IndexError, TypeError, ValueError):
            return

    def _on_real_lidar(self, msg: Any, topic: str) -> None:
        pts_xy: Optional[np.ndarray] = _decode_pointcloud2_xy(msg)
        if pts_xy is None:
            return
        with self._lock:
            self._real_lidar_xy = pts_xy
            self._real_lidar_ts = time.monotonic()
            self._real_lidar_topic = topic
            self._rx_lidar += 1

    def _on_lowcmd(self, msg: Any, is_arm_sdk: bool) -> None:
        try:
            cmds = msg.motor_cmd
            weight: float = (
                float(np.clip(float(cmds[K_ARM_SDK_WEIGHT_INDEX].q), 0.0, 1.0))
                if is_arm_sdk
                else (1.0 if any(int(cmds[idx].mode) != 0 for idx in LEFT_ARM_INDICES + RIGHT_ARM_INDICES) else 0.0)
            )
            q_l: np.ndarray = np.array([float(cmds[idx].q) for idx in LEFT_ARM_INDICES], dtype=float)
            q_r: np.ndarray = np.array([float(cmds[idx].q) for idx in RIGHT_ARM_INDICES], dtype=float)
            with self._lock:
                self._ext_q_left = q_l
                self._ext_q_right = q_r
                self._ext_weight = weight
                self._ext_arm_ts = time.monotonic()
                self._rx_arm_cmd += 1
        except (AttributeError, IndexError, TypeError, ValueError):
            return

    def _on_hand_cmd(self, msg: Any, side: str) -> None:
        try:
            cmds = msg.motor_cmd
            if not cmds:
                return
            q_val: float = float(np.clip(float(cmds[0].q), 0.0, 0.041))
            with self._lock:
                if side == "left":
                    self._ext_grip_l = q_val
                else:
                    self._ext_grip_r = q_val
        except (AttributeError, IndexError, TypeError, ValueError):
            return

    def _on_grasp_cmd(self, msg: Any) -> None:
        try:
            raw: str = str(getattr(msg, "data", "")).strip()
            if not raw:
                return
            with self._lock:
                self._voice_messages.append((raw, self._cfg.topic_grasp_cmd))
                self._rx_grasp_cmd += 1
            case_id: Optional[int] = None
            if raw.isdigit():
                case_id = int(raw)
            elif raw.startswith("case:") and raw.split(":", 1)[1].isdigit():
                case_id = int(raw.split(":", 1)[1])
            elif raw.startswith("{"):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    if "case_id" in parsed:
                        case_id = int(parsed["case_id"])
                    elif "name" in parsed:
                        case_id = self._name_to_case.get(str(parsed["name"]).lower())
            else:
                case_id = self._name_to_case.get(raw.lower())

            if case_id is not None and 1 <= case_id <= 9:
                with self._lock:
                    self._pending_case = case_id
        except (ValueError, TypeError, json.JSONDecodeError):
            return

    def _on_audio_msg(self, msg: Any) -> None:
        raw: str = str(getattr(msg, "data", "")).strip()
        if not raw:
            return
        with self._lock:
            self._voice_messages.append((raw, self._cfg.topic_audio_msg))
            self._rx_grasp_cmd += 1

    def pop_voice_messages(self) -> List[Tuple[str, str]]:
        with self._lock:
            items: List[Tuple[str, str]] = list(self._voice_messages)
            self._voice_messages.clear()
            return items

    def read_external_arm_cmd(self) -> Optional[Tuple[np.ndarray, np.ndarray, float, Optional[float], Optional[float]]]:
        with self._lock:
            if not self._connected or self._ext_arm_ts <= 0.0:
                return None
            if (time.monotonic() - self._ext_arm_ts) > self._cfg.cmd_timeout_s:
                return None
            if self._ext_weight <= 0.05:
                return None
            return (
                self._ext_q_left.copy(),
                self._ext_q_right.copy(),
                float(self._ext_weight),
                self._ext_grip_l,
                self._ext_grip_r,
            )

    def pop_grasp_case_id(self) -> Optional[int]:
        with self._lock:
            cid: Optional[int] = self._pending_case
            self._pending_case = None
            return cid

    def publish_state(
        self,
        q_left: np.ndarray,
        dq_left: np.ndarray,
        tau_left: np.ndarray,
        q_right: np.ndarray,
        dq_right: np.ndarray,
        tau_right: np.ndarray,
        waist_yaw: float,
        waist_pitch: float,
        imu_quat: np.ndarray,
        dex1_l: Tuple[float, float],
        dex1_r: Tuple[float, float],
    ) -> None:
        if not self._connected or self._pub_lowstate is None:
            return
        try:
            self._tick += 1
            msg = self._lowstate_msg
            msg.tick = self._tick
            r, p, y = _quat_to_rpy(imu_quat)
            msg.imu_state.quaternion = [float(v) for v in imu_quat]
            msg.imu_state.rpy = [r, p, y]

            msg.motor_state[WAIST_YAW_INDEX].q = float(waist_yaw)
            msg.motor_state[WAIST_PITCH_INDEX].q = float(waist_pitch)

            for i, mid in enumerate(LEFT_ARM_INDICES):
                ms = msg.motor_state[mid]
                ms.mode = 1
                ms.q = float(q_left[i])
                ms.dq = float(dq_left[i])
                ms.tau_est = float(tau_left[i])

            for i, mid in enumerate(RIGHT_ARM_INDICES):
                ms = msg.motor_state[mid]
                ms.mode = 1
                ms.q = float(q_right[i])
                ms.dq = float(dq_right[i])
                ms.tau_est = float(tau_right[i])

            msg.crc = self._crc.Crc(msg)
            self._pub_lowstate.Write(msg)

            self._hand_l_msg.motor_state[0].q = float(dex1_l[0])
            self._hand_l_msg.motor_state[1].q = float(dex1_l[1])
            self._hand_r_msg.motor_state[0].q = float(dex1_r[0])
            self._hand_r_msg.motor_state[1].q = float(dex1_r[1])
            self._pub_hand_l.Write(self._hand_l_msg)
            self._pub_hand_r.Write(self._hand_r_msg)

            with self._lock:
                self._tx_lowstate += 1
        except (OSError, RuntimeError, ValueError):
            return

    def set_mirror_armed(self, armed: bool) -> Tuple[bool, str]:
        with self._lock:
            if not self._cfg.mirror_real:
                return False, "mirror_real disabled"
            if not self._connected:
                self._mirror_armed = False
                return False, "CycloneDDS not connected"
            if not armed:
                self._mirror_armed = False
                return True, "Disarmed cleanly"
            age: float = time.monotonic() - self._real_lowstate_ts if self._real_lowstate_ts > 0.0 else 999.0
            if age > self._cfg.state_stale_s:
                return False, f"No fresh rt/lowstate on {self._cfg.iface} (age={age:.2f}s)"
            if self._real_fault_count > 0:
                return False, f"Real motor fault present ({self._real_fault_count})"
            self._sent_q_left = self._real_q_left.copy()
            self._sent_q_right = self._real_q_right.copy()
            self._arm_weight = 0.0
            self._mirror_armed = True
            return True, "Armed rt/arm_sdk mirror"

    def send_mirror_command(
        self,
        target_q_l: np.ndarray,
        target_q_r: np.ndarray,
        target_grip_l: float,
        target_grip_r: float,
        dt_s: float,
    ) -> bool:
        if not self._connected or not self._cfg.mirror_real or self._pub_arm_sdk is None:
            return False
        step_dt: float = float(np.clip(dt_s, 0.002, 0.08))
        max_step: np.ndarray = np.array(
            [
                self._cfg.max_arm_vel_rad_s,
                self._cfg.max_arm_vel_rad_s,
                self._cfg.max_arm_vel_rad_s,
                self._cfg.max_arm_vel_rad_s,
                self._cfg.max_wrist_vel_rad_s,
                self._cfg.max_wrist_vel_rad_s,
                self._cfg.max_wrist_vel_rad_s,
            ],
            dtype=float,
        ) * step_dt
        with self._lock:
            age: float = time.monotonic() - self._real_lowstate_ts if self._real_lowstate_ts > 0.0 else 999.0
            if self._mirror_armed and (age > self._cfg.state_stale_s or self._real_fault_count > 0):
                self._mirror_armed = False
                self._arm_weight = 0.0
                self._last_error = f"Safety disarm (age={age:.2f}s, faults={self._real_fault_count})"
            if not self._mirror_armed and self._arm_weight <= 0.0:
                return False

            ramp_delta: float = step_dt / 1.2
            if self._mirror_armed:
                self._arm_weight = min(1.0, self._arm_weight + ramp_delta)
                tgt_l: np.ndarray = _clamp_arm_vec(target_q_l, "left")
                tgt_r: np.ndarray = _clamp_arm_vec(target_q_r, "right")
                self._sent_q_left = _clamp_arm_vec(
                    self._sent_q_left + np.clip(tgt_l - self._sent_q_left, -max_step, max_step),
                    "left",
                )
                self._sent_q_right = _clamp_arm_vec(
                    self._sent_q_right + np.clip(tgt_r - self._sent_q_right, -max_step, max_step),
                    "right",
                )
            else:
                self._arm_weight = max(0.0, self._arm_weight - ramp_delta)

            q_l_out: np.ndarray = self._sent_q_left.copy()
            q_r_out: np.ndarray = self._sent_q_right.copy()
            w_out: float = float(self._arm_weight)
            mode_m: int = self._real_mode_machine
            send_hands: bool = self._mirror_armed

        try:
            msg = self._arm_cmd_msg
            msg.mode_pr = 0
            msg.mode_machine = mode_m
            msg.motor_cmd[K_ARM_SDK_WEIGHT_INDEX].q = w_out
            for side_idx, q_side in ((LEFT_ARM_INDICES, q_l_out), (RIGHT_ARM_INDICES, q_r_out)):
                for i, mid in enumerate(side_idx):
                    is_wrist: bool = i >= 4
                    mc = msg.motor_cmd[mid]
                    mc.mode = 0
                    mc.q = float(q_side[i])
                    mc.dq = 0.0
                    mc.tau = 0.0
                    mc.kp = self._cfg.kp_wrist if is_wrist else self._cfg.kp_shoulder_elbow
                    mc.kd = self._cfg.kd_wrist if is_wrist else self._cfg.kd_shoulder_elbow
            msg.crc = self._crc.Crc(msg)
            self._pub_arm_sdk.Write(msg)

            if send_hands:
                gl: float = float(np.clip(target_grip_l, 0.0, 0.041))
                gr: float = float(np.clip(target_grip_r, 0.0, 0.041))
                for hmsg, pub, gval in (
                    (self._hand_l_cmd_msg, self._pub_hand_l_cmd, gl),
                    (self._hand_r_cmd_msg, self._pub_hand_r_cmd, gr),
                ):
                    for fi in range(2):
                        hmsg.motor_cmd[fi].mode = 1
                        hmsg.motor_cmd[fi].q = gval
                        hmsg.motor_cmd[fi].kp = self._cfg.kp_dex1
                        hmsg.motor_cmd[fi].kd = self._cfg.kd_dex1
                    pub.Write(hmsg)

            with self._lock:
                self._tx_arm_cmd += 1
            return True
        except (OSError, RuntimeError, ValueError):
            return False

    def read_real_feedback(self) -> RealRobotFeedback:
        now: float = time.monotonic()
        with self._lock:
            ls_age: float = (now - self._real_lowstate_ts) if self._real_lowstate_ts > 0.0 else 999.0
            ld_age: float = (now - self._real_lidar_ts) if self._real_lidar_ts > 0.0 else 999.0
            return RealRobotFeedback(
                has_lowstate=self._real_lowstate_ts > 0.0 and ls_age <= self._cfg.state_stale_s,
                state_age_s=ls_age,
                tick=self._real_tick,
                mode_machine=self._real_mode_machine,
                fault_count=self._real_fault_count,
                q_left=tuple(float(v) for v in self._real_q_left),
                q_right=tuple(float(v) for v in self._real_q_right),
                imu_rpy_deg=tuple(float(v) for v in self._real_imu_rpy),
                dex1_l_mm=self._real_dex1_l_mm,
                dex1_r_mm=self._real_dex1_r_mm,
                armed=self._mirror_armed,
                arm_weight=self._arm_weight,
                has_real_lidar=self._real_lidar_ts > 0.0 and ld_age <= 1.0 and self._real_lidar_xy.shape[0] > 0,
                lidar_topic=self._real_lidar_topic,
                lidar_age_s=ld_age,
                lidar_pts_xy=self._real_lidar_xy.copy(),
            )

    def publish_vision_payload(self, payload: Dict[str, Any]) -> None:
        if not self._connected or self._pub_vision is None:
            return
        try:
            self._vision_msg.data = json.dumps(payload, separators=(",", ":"))
            self._pub_vision.Write(self._vision_msg)
            with self._lock:
                self._tx_vision += 1
        except (OSError, RuntimeError, ValueError, TypeError):
            return

    def stats(self) -> DdsSnapshotStats:
        with self._lock:
            ext_active: bool = (
                self._connected
                and self._ext_arm_ts > 0.0
                and (time.monotonic() - self._ext_arm_ts) <= self._cfg.cmd_timeout_s
                and self._ext_weight > 0.05
            )
            return DdsSnapshotStats(
                connected=self._connected,
                mirror_real=self._cfg.mirror_real,
                armed=self._mirror_armed,
                iface=self._cfg.iface,
                domain_id=self._cfg.domain_id,
                tx_lowstate=self._tx_lowstate,
                tx_arm_cmd=self._tx_arm_cmd,
                tx_vision=self._tx_vision,
                rx_arm_cmd=self._rx_arm_cmd,
                rx_lowstate=self._rx_lowstate,
                rx_lidar=self._rx_lidar,
                rx_grasp_cmd=self._rx_grasp_cmd,
                ext_arm_active=ext_active,
                last_error=self._last_error,
            )

    def close(self) -> None:
        if self._cfg.mirror_real and self._connected and self._pub_arm_sdk is not None:
            try:
                self._mirror_armed = False
                self._arm_cmd_msg.motor_cmd[K_ARM_SDK_WEIGHT_INDEX].q = 0.0
                self._arm_cmd_msg.crc = self._crc.Crc(self._arm_cmd_msg)
                self._pub_arm_sdk.Write(self._arm_cmd_msg)
            except (OSError, RuntimeError, AttributeError):
                pass
        for sub in self._subs:
            try:
                sub.Close()
            except (OSError, RuntimeError):
                pass
        for pub in (
            self._pub_lowstate,
            self._pub_hand_l,
            self._pub_hand_r,
            self._pub_arm_sdk,
            self._pub_hand_l_cmd,
            self._pub_hand_r_cmd,
            self._pub_vision,
        ):
            if pub is not None:
                try:
                    pub.Close()
                except (OSError, RuntimeError):
                    pass
        self._subs.clear()
        self._connected = False

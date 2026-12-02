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


@dataclass(frozen=True)
class DdsBridgeConfig:
    enabled: bool = True
    domain_id: int = 0
    iface: str = "lo"
    cmd_timeout_s: float = 0.50
    topic_lowstate: str = "rt/lowstate"
    topic_arm_sdk: str = "rt/arm_sdk"
    topic_lowcmd: str = "rt/lowcmd"
    topic_hand_l_state: str = "rt/dex1/left/state"
    topic_hand_r_state: str = "rt/dex1/right/state"
    topic_hand_l_cmd: str = "rt/dex1/left/cmd"
    topic_hand_r_cmd: str = "rt/dex1/right/cmd"
    topic_vision: str = "rt/tars/vision_detections"
    topic_grasp_cmd: str = "rt/tars/grasp_cmd"


@dataclass(frozen=True)
class DdsSnapshotStats:
    connected: bool
    iface: str
    domain_id: int
    tx_lowstate: int
    tx_vision: int
    rx_arm_cmd: int
    rx_grasp_cmd: int
    ext_arm_active: bool
    last_error: str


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
        self._tx_vision: int = 0
        self._rx_arm_cmd: int = 0
        self._rx_grasp_cmd: int = 0
        self._tick: int = 0

        self._ext_q_left: np.ndarray = np.zeros(7, dtype=float)
        self._ext_q_right: np.ndarray = np.zeros(7, dtype=float)
        self._ext_weight: float = 0.0
        self._ext_arm_ts: float = 0.0
        self._ext_grip_l: Optional[float] = None
        self._ext_grip_r: Optional[float] = None
        self._pending_case: Optional[int] = None

        self._pub_lowstate: Any = None
        self._pub_hand_l: Any = None
        self._pub_hand_r: Any = None
        self._pub_vision: Any = None
        self._subs: List[Any] = []

        self._lowstate_msg: Any = None
        self._hand_l_msg: Any = None
        self._hand_r_msg: Any = None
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
                unitree_hg_msg_dds__HandState_,
                unitree_hg_msg_dds__LowState_,
            )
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
            self._lowstate_msg = unitree_hg_msg_dds__LowState_()
            self._lowstate_msg.version = [1, 0]
            self._lowstate_msg.mode_pr = 0
            self._lowstate_msg.mode_machine = 1

            self._hand_l_msg = unitree_hg_msg_dds__HandState_()
            self._hand_r_msg = unitree_hg_msg_dds__HandState_()
            self._vision_msg = std_msgs_msg_dds__String_()

            self._pub_lowstate = ChannelPublisher(self._cfg.topic_lowstate, LowState_)
            self._pub_lowstate.Init()
            self._pub_hand_l = ChannelPublisher(self._cfg.topic_hand_l_state, HandState_)
            self._pub_hand_l.Init()
            self._pub_hand_r = ChannelPublisher(self._cfg.topic_hand_r_state, HandState_)
            self._pub_hand_r.Init()
            self._pub_vision = ChannelPublisher(self._cfg.topic_vision, String_)
            self._pub_vision.Init()

            sub_arm = ChannelSubscriber(self._cfg.topic_arm_sdk, LowCmd_)
            sub_arm.Init(lambda msg: self._on_lowcmd(msg, is_arm_sdk=True), 10)
            sub_low = ChannelSubscriber(self._cfg.topic_lowcmd, LowCmd_)
            sub_low.Init(lambda msg: self._on_lowcmd(msg, is_arm_sdk=False), 10)
            sub_hl = ChannelSubscriber(self._cfg.topic_hand_l_cmd, HandCmd_)
            sub_hl.Init(lambda msg: self._on_hand_cmd(msg, side="left"), 10)
            sub_hr = ChannelSubscriber(self._cfg.topic_hand_r_cmd, HandCmd_)
            sub_hr.Init(lambda msg: self._on_hand_cmd(msg, side="right"), 10)
            sub_gr = ChannelSubscriber(self._cfg.topic_grasp_cmd, String_)
            sub_gr.Init(self._on_grasp_cmd, 10)
            self._subs = [sub_arm, sub_low, sub_hl, sub_hr, sub_gr]

            self._connected = True
            self._last_error = ""
        except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
            self._connected = False
            self._last_error = f"{type(exc).__name__}: {exc}"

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
                    self._rx_grasp_cmd += 1
        except (ValueError, TypeError, json.JSONDecodeError):
            return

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
                iface=self._cfg.iface,
                domain_id=self._cfg.domain_id,
                tx_lowstate=self._tx_lowstate,
                tx_vision=self._tx_vision,
                rx_arm_cmd=self._rx_arm_cmd,
                rx_grasp_cmd=self._rx_grasp_cmd,
                ext_arm_active=ext_active,
                last_error=self._last_error,
            )

    def close(self) -> None:
        for sub in self._subs:
            try:
                sub.Close()
            except (OSError, RuntimeError):
                pass
        for pub in (self._pub_lowstate, self._pub_hand_l, self._pub_hand_r, self._pub_vision):
            if pub is not None:
                try:
                    pub.Close()
                except (OSError, RuntimeError):
                    pass
        self._subs.clear()
        self._connected = False

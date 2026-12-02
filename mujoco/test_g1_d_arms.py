from dataclasses import dataclass
import math
import pathlib
import signal
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import matplotlib
if "--plot" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np


ARM_JOINT_SUFFIXES: Tuple[str, ...] = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)

LEFT_ARM_INDICES: Tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_INDICES: Tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)
WAIST_INDICES: Tuple[int, ...] = (12, 13, 14)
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
class ArmWarmupConfig:
    dt_sim: float = 0.002
    dt_dds: float = 0.005
    lift_each_m: float = 0.05
    torso_pitch_rad: float = 0.05
    torso_yaw_rad: float = 0.0
    gripper_open: float = 0.041
    kp_shoulder_elbow: float = 45.0
    kd_shoulder_elbow: float = 2.0
    kp_wrist: float = 18.0
    kd_wrist: float = 1.0
    max_arm_vel_rad_s: float = 0.70
    max_wrist_vel_rad_s: float = 1.60
    blend_sec: float = 1.5
    lower_sec: float = 2.0
    wrist_circle_sec: float = 5.0
    overhead_sec: float = 4.5
    arm_circle_sec: float = 6.5
    wrist_circle_amp_rad: float = 0.72
    wrist_roll_amp_rad: float = 0.35


@dataclass(frozen=True)
class DdsSafetyConfig:
    iface: str = "enp2s0"
    domain_id: int = 0
    channel: str = "arm_sdk"
    state_timeout_s: float = 3.0
    state_stale_s: float = 0.25


@dataclass(frozen=True)
class PhaseSegment:
    name: str
    duration_s: float
    fn: Callable[[float], np.ndarray]


def _smoothstep(u: float) -> float:
    c: float = float(np.clip(u, 0.0, 1.0))
    return c * c * (3.0 - 2.0 * c)


def _lerp_vec(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    s: float = _smoothstep(u)
    return (1.0 - s) * a + s * b


def _right_pose(
    sp: float,
    sr_out: float,
    sy_out: float = 0.0,
    el: float = 0.35,
    wr: float = 0.0,
    wp: float = 0.0,
    wy: float = 0.0,
) -> np.ndarray:
    return np.array([sp, -sr_out, sy_out, el, wr, wp, wy], dtype=float)


def mirror_right_to_left(q_right: np.ndarray) -> np.ndarray:
    return np.array(
        [
            q_right[0],
            -q_right[1],
            -q_right[2],
            q_right[3],
            -q_right[4],
            q_right[5],
            -q_right[6],
        ],
        dtype=float,
    )


def clamp_arm_joints(q_arm: np.ndarray, side: str) -> np.ndarray:
    out: np.ndarray = np.asarray(q_arm, dtype=float).copy()
    roll_lim: Tuple[float, float] = RIGHT_ROLL_LIMITS if side == "right" else LEFT_ROLL_LIMITS
    for idx, (lo, hi) in enumerate(ARM_JOINT_LIMITS):
        if idx == 1:
            lo, hi = roll_lim
        out[idx] = float(np.clip(out[idx], lo + 0.03, hi - 0.03))
    return out


def build_right_arm_schedule(motion: str, cfg: ArmWarmupConfig) -> Tuple[List[PhaseSegment], float]:
    q_lower: np.ndarray = _right_pose(sp=0.10, sr_out=0.28, el=1.30)
    q_wrist_ready: np.ndarray = _right_pose(sp=0.05, sr_out=0.30, el=0.45)
    q_abduct_mid: np.ndarray = _right_pose(sp=-0.65, sr_out=0.95, el=0.45)
    q_overhead: np.ndarray = _right_pose(sp=-2.05, sr_out=1.05, el=0.15)
    q_circle_start: np.ndarray = _right_pose(sp=-0.85 + 0.70, sr_out=0.80, el=0.35)

    def seg_lower(u: float) -> np.ndarray:
        return q_lower.copy()

    def seg_wrist(u: float) -> np.ndarray:
        if u < 0.20:
            return _lerp_vec(q_lower, q_wrist_ready, u / 0.20)
        if u > 0.85:
            return _lerp_vec(q_wrist_ready, q_lower, (u - 0.85) / 0.15)
        phase: float = (u - 0.20) / 0.65
        env: float = _smoothstep(min(1.0, phase / 0.15)) * _smoothstep(min(1.0, (1.0 - phase) / 0.15))
        ang: float = 2.0 * math.pi * 2.0 * phase
        wp: float = env * cfg.wrist_circle_amp_rad * math.sin(ang)
        wy: float = env * cfg.wrist_circle_amp_rad * 0.65 * (1.0 - math.cos(ang))
        wr: float = env * cfg.wrist_roll_amp_rad * math.sin(ang)
        return _right_pose(sp=0.05, sr_out=0.30, el=0.45, wr=wr, wp=wp, wy=wy)

    def seg_overhead(u: float) -> np.ndarray:
        if u < 0.22:
            return _lerp_vec(q_lower, q_abduct_mid, u / 0.22)
        if u < 0.45:
            return _lerp_vec(q_abduct_mid, q_overhead, (u - 0.22) / 0.23)
        if u < 0.65:
            return q_overhead.copy()
        if u < 0.85:
            return _lerp_vec(q_overhead, q_abduct_mid, (u - 0.65) / 0.20)
        return _lerp_vec(q_abduct_mid, q_lower, (u - 0.85) / 0.15)

    def seg_arm_circle(u: float) -> np.ndarray:
        if u < 0.18:
            return _lerp_vec(q_lower, q_circle_start, u / 0.18)
        if u > 0.84:
            return _lerp_vec(q_circle_start, q_lower, (u - 0.84) / 0.16)
        phase: float = (u - 0.18) / 0.66
        ang: float = 2.0 * math.pi * 2.0 * phase
        sp: float = -0.85 + 0.70 * math.cos(ang)
        sr_out: float = 0.80 + 0.45 * math.sin(ang)
        return _right_pose(sp=sp, sr_out=sr_out, el=0.35)

    catalog: Dict[str, PhaseSegment] = {
        "lower": PhaseSegment("lower_arm", cfg.lower_sec, seg_lower),
        "wrist_circle": PhaseSegment("wrist_circle", cfg.wrist_circle_sec, seg_wrist),
        "overhead": PhaseSegment("overhead_raise", cfg.overhead_sec, seg_overhead),
        "arm_circle": PhaseSegment("arm_circle", cfg.arm_circle_sec, seg_arm_circle),
    }
    if motion == "all":
        order: Tuple[str, ...] = ("lower", "wrist_circle", "overhead", "arm_circle")
    elif motion in catalog:
        order = (motion,)
    else:
        raise ValueError(f"Unsupported motion '{motion}'")
    phases: List[PhaseSegment] = [catalog[k] for k in order]
    total_s: float = sum(p.duration_s for p in phases)
    return phases, total_s


def eval_right_schedule(
    t_s: float,
    q_init_right: np.ndarray,
    phases: Sequence[PhaseSegment],
    blend_s: float,
) -> Tuple[str, np.ndarray]:
    if t_s < blend_s:
        first_q: np.ndarray = phases[0].fn(0.0)
        return "blend_in", _lerp_vec(q_init_right, first_q, t_s / max(blend_s, 1e-3))
    elapsed: float = t_s - blend_s
    for seg in phases:
        if elapsed <= seg.duration_s:
            return seg.name, seg.fn(elapsed / max(seg.duration_s, 1e-3))
        elapsed -= seg.duration_s
    return "hold_end", phases[-1].fn(1.0)


def expand_arms(
    q_right_cmd: np.ndarray,
    arm: str,
    q_left_hold: np.ndarray,
    q_right_hold: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    q_right_safe: np.ndarray = clamp_arm_joints(q_right_cmd, "right")
    q_left_safe: np.ndarray = clamp_arm_joints(mirror_right_to_left(q_right_cmd), "left")
    if arm == "right":
        return q_left_hold.copy(), q_right_safe
    if arm == "left":
        return q_left_safe, q_right_hold.copy()
    if arm == "both":
        return q_left_safe, q_right_safe
    raise ValueError(f"Unsupported arm '{arm}'")


class G1DArmSimulator:
    def __init__(self, xml_path: pathlib.Path, cfg: ArmWarmupConfig) -> None:
        self._model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(xml_path))
        self._cfg: ArmWarmupConfig = cfg
        self._lock: threading.Lock = threading.Lock()
        self._act: Dict[str, int] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self._model.nu)
        }
        self._jnt_qadr: Dict[str, int] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, i): int(self._model.jnt_qposadr[i])
            for i in range(self._model.njnt)
        }
        self._site_l: int = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "left_dex1_tcp")
        self._site_r: int = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "right_dex1_tcp")
        self._torso_id: int = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    def acquire_lock(self) -> threading.Lock:
        return self._lock

    def read_home_arms(self, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray]:
        q_l: np.ndarray = np.array(
            [data.qpos[self._jnt_qadr[f"left_{s}"]] for s in ARM_JOINT_SUFFIXES],
            dtype=float,
        )
        q_r: np.ndarray = np.array(
            [data.qpos[self._jnt_qadr[f"right_{s}"]] for s in ARM_JOINT_SUFFIXES],
            dtype=float,
        )
        return q_l, q_r

    def reset_unlocked(self, data: mujoco.MjData) -> None:
        mujoco.mj_resetDataKeyframe(self._model, data, 0)
        mujoco.mj_forward(self._model, data)

    def nonfloor_contacts_unlocked(self, data: mujoco.MjData) -> List[Tuple[str, str]]:
        hits: List[Tuple[str, str]] = []
        for idx in range(data.ncon):
            con = data.contact[idx]
            b1: int = int(self._model.geom_bodyid[con.geom1])
            b2: int = int(self._model.geom_bodyid[con.geom2])
            if b1 != 0 and b2 != 0:
                n1: str = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, b1)
                n2: str = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, b2)
                hits.append((n1, n2))
        return hits

    def step_unlocked(self, data: mujoco.MjData, q_left: np.ndarray, q_right: np.ndarray) -> Dict[str, object]:
        data.ctrl[self._act["Left_Wheel_vel"]] = 0.0
        data.ctrl[self._act["Right_Wheel_vel"]] = 0.0
        data.ctrl[self._act["LZ_mt_pos"]] = self._cfg.lift_each_m
        data.ctrl[self._act["LZ_it_pos"]] = self._cfg.lift_each_m
        data.ctrl[self._act["Yaw_pos"]] = self._cfg.torso_pitch_rad
        data.ctrl[self._act["torso_pos"]] = self._cfg.torso_yaw_rad

        for idx, suffix in enumerate(ARM_JOINT_SUFFIXES):
            data.ctrl[self._act[f"left_{suffix}_pos"]] = float(q_left[idx])
            data.ctrl[self._act[f"right_{suffix}_pos"]] = float(q_right[idx])

        for act_name in (
            "left_dex1_finger_1_pos",
            "left_dex1_finger_2_pos",
            "right_dex1_finger_1_pos",
            "right_dex1_finger_2_pos",
        ):
            data.ctrl[self._act[act_name]] = self._cfg.gripper_open

        mujoco.mj_step(self._model, data)
        return {
            "tcp_l": data.site_xpos[self._site_l].copy(),
            "tcp_r": data.site_xpos[self._site_r].copy(),
            "torso": data.xpos[self._torso_id].copy(),
            "selfcol": self.nonfloor_contacts_unlocked(data),
        }


def save_warmup_plot(
    out_path: pathlib.Path,
    t_hist: List[float],
    r_tcp_hist: List[np.ndarray],
    q_r_hist: List[np.ndarray],
    phase_marks: List[Tuple[float, str]],
) -> None:
    if not t_hist:
        return
    t_arr: np.ndarray = np.asarray(t_hist, dtype=float)
    tcp: np.ndarray = np.vstack(r_tcp_hist)
    q_arr: np.ndarray = np.vstack(q_r_hist)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), constrained_layout=True)
    axes[0].plot(t_arr, tcp[:, 0], label="TCP X (m)")
    axes[0].plot(t_arr, tcp[:, 1], label="TCP Y (m)")
    axes[0].plot(t_arr, tcp[:, 2], label="TCP Z (m)")
    axes[0].axhline(1.43, color="red", linestyle="--", linewidth=0.9, label="Head top ~1.43 m")
    axes[0].set_title("G1-D End-Effector Position (Dex1 TCP)")
    axes[0].set_ylabel("Position (m)")
    axes[0].set_ylim(-0.55, 1.85)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower left", ncol=4)

    axes[1].plot(t_arr, q_arr[:, 0], label="shoulder_pitch")
    axes[1].plot(t_arr, q_arr[:, 1], label="shoulder_roll")
    axes[1].plot(t_arr, q_arr[:, 3], label="elbow")
    axes[1].set_title("Shoulder & Elbow Joint Trajectories")
    axes[1].set_ylabel("Angle (rad)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=3)

    axes[2].plot(t_arr, q_arr[:, 4], label="wrist_roll")
    axes[2].plot(t_arr, q_arr[:, 5], label="wrist_pitch")
    axes[2].plot(t_arr, q_arr[:, 6], label="wrist_yaw")
    axes[2].set_title("Wrist Joint Trajectories")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Angle (rad)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", ncol=3)

    for ts, label in phase_marks:
        for ax in axes:
            ax.axvline(ts, color="gray", linestyle=":", linewidth=0.9)
        axes[0].text(ts + 0.1, 1.71, label, fontsize=8, rotation=0)

    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)


def run_mujoco_sim(
    xml_path: pathlib.Path,
    plot_path: pathlib.Path,
    motion: str,
    arm: str,
    use_viewer: bool,
    cfg: ArmWarmupConfig,
) -> int:
    sim: G1DArmSimulator = G1DArmSimulator(xml_path, cfg)
    data: mujoco.MjData = mujoco.MjData(sim.model)
    with sim.acquire_lock():
        sim.reset_unlocked(data)
        q_l_home, q_r_home = sim.read_home_arms(data)

    phases, body_s = build_right_arm_schedule(motion, cfg)
    total_s: float = cfg.blend_sec + body_s + 0.5
    steps: int = int(total_s / cfg.dt_sim)
    sub_steps: int = max(1, int(round(0.02 / cfg.dt_sim)))

    t_hist: List[float] = []
    tcp_hist: List[np.ndarray] = []
    q_hist: List[np.ndarray] = []
    phase_marks: List[Tuple[float, str]] = []
    last_phase: str = ""
    all_collisions: List[Tuple[float, str, str]] = []
    max_z: float = -10.0
    min_z: float = 10.0

    def step_chunk(step_idx_start: int, chunk_len: int) -> Tuple[int, str]:
        nonlocal last_phase, max_z, min_z
        idx: int = step_idx_start
        for _ in range(chunk_len):
            t_s: float = idx * cfg.dt_sim
            pname, q_r_target = eval_right_schedule(t_s, q_r_home, phases, cfg.blend_sec)
            if pname != last_phase:
                phase_marks.append((t_s, pname))
                last_phase = pname
            q_l_cmd, q_r_cmd = expand_arms(q_r_target, arm, q_l_home, q_r_home)
            info = sim.step_unlocked(data, q_l_cmd, q_r_cmd)
            tcp_active = info["tcp_l"] if arm == "left" else info["tcp_r"]
            max_z = max(max_z, float(tcp_active[2]))
            min_z = min(min_z, float(tcp_active[2]))
            for b1, b2 in info["selfcol"]:
                all_collisions.append((t_s, str(b1), str(b2)))
            if idx % 10 == 0:
                t_hist.append(t_s)
                tcp_hist.append(np.asarray(tcp_active, dtype=float))
                q_hist.append(q_l_cmd if arm == "left" else q_r_cmd)
            idx += 1
        return idx, last_phase

    if use_viewer:
        stop_view: threading.Event = threading.Event()
        prev_sig = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda _s, _f: stop_view.set())
        try:
            with mujoco.viewer.launch_passive(sim.model, data) as viewer:
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -18.0
                viewer.cam.distance = 2.4
                viewer.cam.lookat[:] = [0.15, 0.0, 1.05]
                step_idx: int = 0
                while viewer.is_running() and step_idx < steps and not stop_view.is_set():
                    t0: float = time.monotonic()
                    with sim.acquire_lock():
                        with viewer.lock():
                            step_idx, _ = step_chunk(step_idx, sub_steps)
                    viewer.sync()
                    dt_wait: float = 0.02 - (time.monotonic() - t0)
                    if dt_wait > 0.0:
                        time.sleep(dt_wait)
        finally:
            signal.signal(signal.SIGINT, prev_sig)
    else:
        with sim.acquire_lock():
            step_chunk(0, steps)

    save_warmup_plot(plot_path, t_hist, tcp_hist, q_hist, phase_marks)
    unique_cols: List[Tuple[str, str]] = sorted({(b1, b2) for _, b1, b2 in all_collisions})
    print(
        f"MUJOCO_WARMUP_OK motion={motion} arm={arm} duration={total_s:.2f}s "
        f"tcp_z=[{min_z:.3f}, {max_z:.3f}]m self_collisions={len(unique_cols)} plot={plot_path}"
    )
    if unique_cols:
        print(f"SELF_COLLISION_DETECTED pairs={unique_cols}")
        return 2
    return 0


class RealG1DArmSession:
    def __init__(self, dds_cfg: DdsSafetyConfig, warmup_cfg: ArmWarmupConfig) -> None:
        self._dds_cfg: DdsSafetyConfig = dds_cfg
        self._cfg: ArmWarmupConfig = warmup_cfg
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._lock: threading.Lock = threading.Lock()
        self._msg: Optional[object] = None
        self._rx_time: float = 0.0
        self._last_tick: int = -1
        self._low_cmd_cls = LowCmd_
        self._low_cmd = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()

        ChannelFactoryInitialize(dds_cfg.domain_id, dds_cfg.iface)
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_lowstate, 10)
        self._pub: Optional[ChannelPublisher] = None
        self._pub_cls = ChannelPublisher

    def _on_lowstate(self, msg: object) -> None:
        with self._lock:
            tick_val: int = int(getattr(msg, "tick", -1))
            if tick_val != self._last_tick or self._msg is None:
                self._msg = msg
                self._last_tick = tick_val
                self._rx_time = time.monotonic()

    def wait_for_fresh_state(self) -> Tuple[np.ndarray, np.ndarray, int, int, np.ndarray, List[int]]:
        deadline: float = time.monotonic() + self._dds_cfg.state_timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._msg is not None:
                    break
            time.sleep(0.01)
        return self.read_fresh_state()

    def read_fresh_state(self) -> Tuple[np.ndarray, np.ndarray, int, int, np.ndarray, List[int]]:
        with self._lock:
            if self._msg is None:
                raise TimeoutError(f"No rt/lowstate received on interface {self._dds_cfg.iface}")
            age: float = time.monotonic() - self._rx_time
            if age > self._dds_cfg.state_stale_s:
                raise TimeoutError(f"rt/lowstate stale ({age:.3f}s)")
            motors = self._msg.motor_state
            q_all: np.ndarray = np.array([float(m.q) for m in motors], dtype=float)
            dq_all: np.ndarray = np.array([float(m.dq) for m in motors], dtype=float)
            states: List[int] = [int(m.motorstate) for m in motors]
            mode_pr: int = int(self._msg.mode_pr)
            mode_machine: int = int(self._msg.mode_machine)
            imu_rpy: np.ndarray = np.array(self._msg.imu_state.rpy, dtype=float)
            return q_all, dq_all, mode_pr, mode_machine, imu_rpy, states

    def init_publisher(self, mode_machine: int) -> None:
        topic: str = "rt/arm_sdk" if self._dds_cfg.channel == "arm_sdk" else "rt/lowcmd"
        self._low_cmd.mode_pr = 0
        self._low_cmd.mode_machine = int(mode_machine)
        self._pub = self._pub_cls(topic, self._low_cmd_cls)
        self._pub.Init()

    def write_arm_command(
        self,
        q_left_15_21: np.ndarray,
        q_right_22_28: np.ndarray,
        arm: str,
        weight: float,
        gain_scale: float = 1.0,
        enable_motors: bool = True,
    ) -> None:
        if self._pub is None:
            raise RuntimeError("DDS publisher is not initialized")
        active_left: bool = arm in ("left", "both")
        active_right: bool = arm in ("right", "both")
        is_arm_sdk: bool = self._dds_cfg.channel == "arm_sdk"
        scale: float = float(np.clip(gain_scale, 0.0, 1.0))
        for motor in self._low_cmd.motor_cmd:
            motor.mode = 0
            motor.q = 0.0
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = 0.0
            motor.kd = 0.0

        if is_arm_sdk:
            self._low_cmd.motor_cmd[K_ARM_SDK_WEIGHT_INDEX].q = float(np.clip(weight, 0.0, 1.0))

        pairs: List[Tuple[Tuple[int, ...], np.ndarray, bool]] = [
            (LEFT_ARM_INDICES, q_left_15_21, active_left),
            (RIGHT_ARM_INDICES, q_right_22_28, active_right),
        ]
        for indices, q_side, enabled in pairs:
            if not enabled:
                continue
            for local_i, motor_idx in enumerate(indices):
                is_wrist: bool = local_i >= 4
                motor = self._low_cmd.motor_cmd[motor_idx]
                motor.mode = 0 if is_arm_sdk else int(enable_motors)
                motor.q = float(q_side[local_i])
                motor.dq = 0.0
                motor.tau = 0.0
                motor.kp = scale * (self._cfg.kp_wrist if is_wrist else self._cfg.kp_shoulder_elbow)
                motor.kd = scale * (self._cfg.kd_wrist if is_wrist else self._cfg.kd_shoulder_elbow)

        self._low_cmd.crc = self._crc.Crc(self._low_cmd)
        if self._pub.Write(self._low_cmd) is False:
            raise RuntimeError("Failed to write LowCmd_ packet over CycloneDDS")

    def close(self) -> None:
        self._sub.Close()
        if self._pub is not None:
            self._pub.Close()


def run_probe(dds_cfg: DdsSafetyConfig, warmup_cfg: ArmWarmupConfig, probe_sec: float) -> int:
    session: RealG1DArmSession = RealG1DArmSession(dds_cfg, warmup_cfg)
    try:
        q_all, _, mode_pr, mode_machine, imu_rpy, states = session.wait_for_fresh_state()
        print(
            f"PROBE_CONNECTED iface={dds_cfg.iface} mode_pr={mode_pr} mode_machine={mode_machine} "
            f"imu_rpy={np.round(imu_rpy, 3).tolist()}"
        )
        t_end: float = time.monotonic() + probe_sec
        while time.monotonic() < t_end:
            q_all, _, mode_pr, mode_machine, _, states = session.read_fresh_state()
            bad_arm: Dict[int, int] = {
                i: states[i] for i in LEFT_ARM_INDICES + RIGHT_ARM_INDICES if states[i] != 0
            }
            print(
                f"waist={np.round(q_all[list(WAIST_INDICES)], 3).tolist()} "
                f"L_arm={np.round(q_all[list(LEFT_ARM_INDICES)], 3).tolist()} "
                f"R_arm={np.round(q_all[list(RIGHT_ARM_INDICES)], 3).tolist()} "
                f"faults={bad_arm}"
            )
            time.sleep(0.5)
        return 0
    finally:
        session.close()


def _clamp_vel_step(q_prev: np.ndarray, q_target: np.ndarray, dt: float, cfg: ArmWarmupConfig) -> np.ndarray:
    max_delta: np.ndarray = np.array(
        [
            cfg.max_arm_vel_rad_s,
            cfg.max_arm_vel_rad_s,
            cfg.max_arm_vel_rad_s,
            cfg.max_arm_vel_rad_s,
            cfg.max_wrist_vel_rad_s,
            cfg.max_wrist_vel_rad_s,
            cfg.max_wrist_vel_rad_s,
        ],
        dtype=float,
    ) * dt
    delta: np.ndarray = np.clip(q_target - q_prev, -max_delta, max_delta)
    return q_prev + delta


def run_real(
    dds_cfg: DdsSafetyConfig,
    cfg: ArmWarmupConfig,
    motion: str,
    arm: str,
    skip_confirm: bool,
) -> int:
    if not skip_confirm:
        print(
            f"REAL_HARDWARE_GUARD iface={dds_cfg.iface} channel={dds_cfg.channel} motion={motion} arm={arm}\n"
            "Ensure 1.2 m clear radius around G1-D and emergency stop is ready."
        )
        reply: str = input("Type YES to execute real motion (anything else aborts): ").strip()
        if reply != "YES":
            print("ABORTED by user")
            return 1

    session: RealG1DArmSession = RealG1DArmSession(dds_cfg, cfg)
    try:
        q_all, _, _, mode_machine, _, states = session.wait_for_fresh_state()
        active_indices: Tuple[int, ...] = (
            LEFT_ARM_INDICES if arm == "left" else (RIGHT_ARM_INDICES if arm == "right" else LEFT_ARM_INDICES + RIGHT_ARM_INDICES)
        )
        if not np.all(np.isfinite(q_all[list(active_indices)])):
            raise ValueError("Non-finite joint feedback from rt/lowstate")
        faults: Dict[int, int] = {i: states[i] for i in active_indices if states[i] != 0}
        if faults:
            raise RuntimeError(f"Motor fault state present before start: {faults}")

        q_l_init: np.ndarray = q_all[list(LEFT_ARM_INDICES)].copy()
        q_r_init: np.ndarray = q_all[list(RIGHT_ARM_INDICES)].copy()
        q_l_sent: np.ndarray = q_l_init.copy()
        q_r_sent: np.ndarray = q_r_init.copy()
        q_r_ref_init: np.ndarray = mirror_right_to_left(q_l_init) if arm == "left" else q_r_init

        session.init_publisher(mode_machine)
        phases, body_s = build_right_arm_schedule(motion, cfg)
        total_s: float = cfg.blend_sec + body_s

        t_start: float = time.monotonic()
        try:
            while True:
                loop_t0: float = time.monotonic()
                elapsed: float = loop_t0 - t_start
                if elapsed > total_s:
                    break
                session.read_fresh_state()
                _, q_r_sched = eval_right_schedule(elapsed, q_r_ref_init, phases, cfg.blend_sec)
                q_l_tgt, q_r_tgt = expand_arms(q_r_sched, arm, q_l_init, q_r_init)
                q_l_sent = clamp_arm_joints(_clamp_vel_step(q_l_sent, q_l_tgt, cfg.dt_dds, cfg), "left")
                q_r_sent = clamp_arm_joints(_clamp_vel_step(q_r_sent, q_r_tgt, cfg.dt_dds, cfg), "right")
                weight: float = float(np.clip(elapsed / max(cfg.blend_sec, 0.2), 0.0, 1.0))
                session.write_arm_command(q_l_sent, q_r_sent, arm, weight)
                sleep_s: float = cfg.dt_dds - (time.monotonic() - loop_t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        finally:
            ramp_steps: int = int(1.5 / cfg.dt_dds)
            is_arm_sdk: bool = dds_cfg.channel == "arm_sdk"
            for idx in range(ramp_steps):
                loop_t0 = time.monotonic()
                w_down: float = max(0.0, 1.0 - float(idx + 1) / float(ramp_steps))
                try:
                    session.write_arm_command(
                        q_l_sent,
                        q_r_sent,
                        arm,
                        weight=w_down,
                        gain_scale=1.0 if is_arm_sdk else w_down,
                        enable_motors=is_arm_sdk or (idx + 1 < ramp_steps),
                    )
                except RuntimeError:
                    break
                sleep_s = cfg.dt_dds - (time.monotonic() - loop_t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        print(f"REAL_WARMUP_DONE motion={motion} arm={arm} channel={dds_cfg.channel}")
        return 0
    finally:
        session.close()


def _parse_arg(flag: str, default: str) -> str:
    if flag in sys.argv:
        idx: int = sys.argv.index(flag)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default


def main() -> int:
    mode: str = _parse_arg("--mode", "sim")
    motion: str = _parse_arg("--motion", "all")
    arm: str = _parse_arg("--arm", "right")
    iface: str = _parse_arg("--iface", "enp2s0")
    channel: str = _parse_arg("--channel", "arm_sdk")
    probe_sec: float = float(_parse_arg("--probe-sec", "4.0"))
    use_viewer: bool = "--vue" in sys.argv
    skip_confirm: bool = "--yes" in sys.argv

    if channel not in ("arm_sdk", "lowcmd"):
        raise ValueError(f"Unsupported channel '{channel}'; use arm_sdk or lowcmd")

    base_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    xml_path: pathlib.Path = base_dir / "unitree_G1_D.xml"
    plot_path: pathlib.Path = base_dir / "g1_d_arms_warmup.png"

    warmup_cfg: ArmWarmupConfig = ArmWarmupConfig()
    dds_cfg: DdsSafetyConfig = DdsSafetyConfig(iface=iface, channel=channel)

    if mode == "sim":
        return run_mujoco_sim(xml_path, plot_path, motion, arm, use_viewer, warmup_cfg)
    if mode == "probe":
        return run_probe(dds_cfg, warmup_cfg, probe_sec)
    if mode == "real":
        return run_real(dds_cfg, warmup_cfg, motion, arm, skip_confirm)
    raise ValueError(f"Unsupported mode '{mode}'; use sim, probe, or real")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, TimeoutError, OSError, KeyboardInterrupt) as exc:
        print(f"G1D_ARM_WARMUP_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

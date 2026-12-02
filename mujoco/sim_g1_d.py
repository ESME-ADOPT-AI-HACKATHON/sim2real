from dataclasses import dataclass
import pathlib
import queue
import sys
import threading
import time
from typing import Dict, List, Tuple
import matplotlib
if "--plot" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np


@dataclass(frozen=True)
class G1DConfig:
    dt: float = 0.002
    wheel_radius: float = 0.0848
    wheel_max_rad_s: float = 8.0
    lift_min_each: float = 0.0
    lift_max_each: float = 0.21
    torso_pitch_min: float = -0.04
    torso_pitch_max: float = 1.20
    torso_yaw_lim: float = 2.50
    gripper_open: float = 0.041
    gripper_closed: float = 0.005


@dataclass
class G1DTelemetry:
    time_s: List[float]
    agv_x_m: List[float]
    torso_z_cm: List[float]
    lift_cm: List[float]
    tau_wheel_nm: List[float]
    tau_lift_n: List[float]
    tau_torso_nm: List[float]
    tau_shoulder_nm: List[float]

    @classmethod
    def empty(cls) -> "G1DTelemetry":
        return cls([], [], [], [], [], [], [], [])

    def append_sample(
        self,
        t_s: float,
        ax_m: float,
        tz_cm: float,
        l_cm: float,
        tw: float,
        tl: float,
        tt: float,
        ts: float,
        max_len: int = 400,
    ) -> None:
        self.time_s.append(t_s)
        self.agv_x_m.append(ax_m)
        self.torso_z_cm.append(tz_cm)
        self.lift_cm.append(l_cm)
        self.tau_wheel_nm.append(tw)
        self.tau_lift_n.append(tl)
        self.tau_torso_nm.append(tt)
        self.tau_shoulder_nm.append(ts)
        if len(self.time_s) > max_len:
            for buf in (
                self.time_s,
                self.agv_x_m,
                self.torso_z_cm,
                self.lift_cm,
                self.tau_wheel_nm,
                self.tau_lift_n,
                self.tau_torso_nm,
                self.tau_shoulder_nm,
            ):
                del buf[0]


@dataclass(frozen=True)
class G1DCommand:
    v_lin_rad_s: float = 0.0
    v_ang_rad_s: float = 0.0
    lift_each_m: float = 0.05
    torso_pitch_rad: float = 0.05
    torso_yaw_rad: float = 0.0
    arm_reach: float = 0.0
    gripper_close: bool = False


class G1DController:
    def __init__(self, model: mujoco.MjModel, config: G1DConfig) -> None:
        self._model: mujoco.MjModel = model
        self._config: G1DConfig = config
        self._lock: threading.Lock = threading.Lock()
        self._agv_id: int = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "AGV_link")
        self._torso_id: int = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._act: Dict[str, int] = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(model.nu)
        }
        self._jnt_qadr: Dict[str, int] = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i): int(model.jnt_qposadr[i])
            for i in range(model.njnt)
        }

    def acquire_lock(self) -> threading.Lock:
        return self._lock

    def reset_unlocked(self, data: mujoco.MjData) -> None:
        mujoco.mj_resetDataKeyframe(self._model, data, 0)
        mujoco.mj_forward(self._model, data)

    def step_unlocked(self, data: mujoco.MjData, cmd: G1DCommand) -> Dict[str, float]:
        wl: float = float(np.clip(-(cmd.v_lin_rad_s - cmd.v_ang_rad_s), -self._config.wheel_max_rad_s, self._config.wheel_max_rad_s))
        wr: float = float(np.clip(cmd.v_lin_rad_s + cmd.v_ang_rad_s, -self._config.wheel_max_rad_s, self._config.wheel_max_rad_s))
        lift_target: float = float(np.clip(cmd.lift_each_m, self._config.lift_min_each, self._config.lift_max_each))
        pitch_target: float = float(np.clip(cmd.torso_pitch_rad, self._config.torso_pitch_min, self._config.torso_pitch_max))
        yaw_target: float = float(np.clip(cmd.torso_yaw_rad, -self._config.torso_yaw_lim, self._config.torso_yaw_lim))
        reach: float = float(np.clip(cmd.arm_reach, 0.0, 1.0))
        grip: float = self._config.gripper_closed if cmd.gripper_close else self._config.gripper_open

        data.ctrl[self._act["Left_Wheel_vel"]] = wl
        data.ctrl[self._act["Right_Wheel_vel"]] = wr
        data.ctrl[self._act["LZ_mt_pos"]] = lift_target
        data.ctrl[self._act["LZ_it_pos"]] = lift_target
        data.ctrl[self._act["Yaw_pos"]] = pitch_target
        data.ctrl[self._act["torso_pos"]] = yaw_target

        sp: float = 0.25 - 0.85 * reach
        el: float = 0.90 - 0.65 * reach
        data.ctrl[self._act["left_shoulder_pitch_joint_pos"]] = sp
        data.ctrl[self._act["left_shoulder_roll_joint_pos"]] = 0.22 - 0.10 * reach
        data.ctrl[self._act["left_shoulder_yaw_joint_pos"]] = 0.0
        data.ctrl[self._act["left_elbow_joint_pos"]] = el
        data.ctrl[self._act["left_wrist_roll_joint_pos"]] = 0.0
        data.ctrl[self._act["left_wrist_pitch_joint_pos"]] = 0.0
        data.ctrl[self._act["left_wrist_yaw_joint_pos"]] = 0.0

        data.ctrl[self._act["right_shoulder_pitch_joint_pos"]] = sp
        data.ctrl[self._act["right_shoulder_roll_joint_pos"]] = -0.22 + 0.10 * reach
        data.ctrl[self._act["right_shoulder_yaw_joint_pos"]] = 0.0
        data.ctrl[self._act["right_elbow_joint_pos"]] = el
        data.ctrl[self._act["right_wrist_roll_joint_pos"]] = 0.0
        data.ctrl[self._act["right_wrist_pitch_joint_pos"]] = 0.0
        data.ctrl[self._act["right_wrist_yaw_joint_pos"]] = 0.0

        data.ctrl[self._act["left_dex1_finger_1_pos"]] = grip
        data.ctrl[self._act["left_dex1_finger_2_pos"]] = grip
        data.ctrl[self._act["right_dex1_finger_1_pos"]] = grip
        data.ctrl[self._act["right_dex1_finger_2_pos"]] = grip

        mujoco.mj_step(self._model, data)

        lift_tot: float = float(data.qpos[self._jnt_qadr["LZ_mt_Joint"]] + data.qpos[self._jnt_qadr["LZ_it_Joint"]])
        tau_w: float = max(abs(float(data.actuator_force[self._act["Left_Wheel_vel"]])), abs(float(data.actuator_force[self._act["Right_Wheel_vel"]])))
        tau_l: float = max(abs(float(data.actuator_force[self._act["LZ_mt_pos"]])), abs(float(data.actuator_force[self._act["LZ_it_pos"]])))
        tau_t: float = max(abs(float(data.actuator_force[self._act["Yaw_pos"]])), abs(float(data.actuator_force[self._act["torso_pos"]])))
        tau_s: float = max(abs(float(data.actuator_force[self._act["left_shoulder_pitch_joint_pos"]])), abs(float(data.actuator_force[self._act["right_shoulder_pitch_joint_pos"]])))
        return {
            "agv_x": float(data.xpos[self._agv_id, 0]),
            "agv_y": float(data.xpos[self._agv_id, 1]),
            "agv_z": float(data.xpos[self._agv_id, 2]),
            "torso_z": float(data.xpos[self._torso_id, 2]),
            "lift_tot": lift_tot,
            "tau_wheel": tau_w,
            "tau_lift": tau_l,
            "tau_torso": tau_t,
            "tau_shoulder": tau_s,
        }


def _init_figures() -> Tuple[mujoco.MjvFigure, mujoco.MjvFigure]:
    fig_pos: mujoco.MjvFigure = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig_pos)
    fig_pos.title = "G1-D : Torso Z (cm) & Mast Lift (cm)"
    fig_pos.flg_legend = 1
    fig_pos.gridsize[:] = [4, 4]
    fig_pos.linename[0] = "Torso Z (cm)"
    fig_pos.linename[1] = "Mast Lift (cm)"
    fig_pos.linename[2] = "AGV X (x10 cm)"
    fig_pos.linergb[0] = [0.2, 0.85, 1.0]
    fig_pos.linergb[1] = [0.3, 1.0, 0.4]
    fig_pos.linergb[2] = [1.0, 0.8, 0.2]
    fig_pos.range[1] = [0.0, 130.0]

    fig_tau: mujoco.MjvFigure = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig_tau)
    fig_tau.title = "G1-D Efforts (Nm / N/10)"
    fig_tau.flg_legend = 1
    fig_tau.gridsize[:] = [4, 4]
    fig_tau.linename[0] = "Roues |Tau| (Nm)"
    fig_tau.linename[1] = "Mast F/10 (x10 N)"
    fig_tau.linename[2] = "Torse |Tau| (Nm)"
    fig_tau.linename[3] = "Epaule |Tau| (Nm)"
    fig_tau.linergb[0] = [0.2, 0.85, 1.0]
    fig_tau.linergb[1] = [1.0, 0.45, 0.2]
    fig_tau.linergb[2] = [0.9, 0.5, 1.0]
    fig_tau.linergb[3] = [0.3, 1.0, 0.4]
    fig_tau.range[1] = [0.0, 60.0]
    return fig_pos, fig_tau


def _update_figures(fig_pos: mujoco.MjvFigure, fig_tau: mujoco.MjvFigure, hist: G1DTelemetry) -> None:
    n: int = min(200, len(hist.time_s))
    if n < 2:
        return
    sl = slice(-n, None)
    xs: np.ndarray = np.arange(n, dtype=np.float32)
    s1 = (
        np.array(hist.torso_z_cm[sl], dtype=np.float32),
        np.array(hist.lift_cm[sl], dtype=np.float32),
        np.array(hist.agv_x_m[sl], dtype=np.float32) * 10.0,
    )
    for idx, vals in enumerate(s1):
        fig_pos.linepnt[idx] = n
        fig_pos.linedata[idx, 0 : 2 * n : 2] = xs
        fig_pos.linedata[idx, 1 : 2 * n : 2] = vals
    fig_pos.range[0] = [0.0, float(max(n - 1, 1))]

    s2 = (
        np.array(hist.tau_wheel_nm[sl], dtype=np.float32),
        np.array(hist.tau_lift_n[sl], dtype=np.float32) / 10.0,
        np.array(hist.tau_torso_nm[sl], dtype=np.float32),
        np.array(hist.tau_shoulder_nm[sl], dtype=np.float32),
    )
    for idx, vals in enumerate(s2):
        fig_tau.linepnt[idx] = n
        fig_tau.linedata[idx, 0 : 2 * n : 2] = xs
        fig_tau.linedata[idx, 1 : 2 * n : 2] = vals
    fig_tau.range[0] = [0.0, float(max(n - 1, 1))]


def run_viewer(model: mujoco.MjModel, config: G1DConfig) -> None:
    data: mujoco.MjData = mujoco.MjData(model)
    ctrl: G1DController = G1DController(model, config)
    with ctrl.acquire_lock():
        ctrl.reset_unlocked(data)
    hist: G1DTelemetry = G1DTelemetry.empty()
    fig_pos, fig_tau = _init_figures()
    key_queue: queue.Queue[int] = queue.Queue(maxsize=32)

    v_lin: float = 0.0
    v_ang: float = 0.0
    lift_each: float = 0.05
    t_pitch: float = 0.05
    t_yaw: float = 0.0
    arm_reach: float = 0.0
    grip_closed: bool = False
    step_idx: int = 0

    def on_key(keycode: int) -> None:
        try:
            key_queue.put_nowait(keycode)
        except queue.Full:
            pass

    print("G1-D Interactive Controls: W/S=Drive | A/D=Turn | Space=Stop | U/J=Lift | I/K=Pitch | O/L=Yaw | M=Arms | G=Dex1 | R=Reset")
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            last_sync: float = time.time()
            last_hud: float = 0.0
            hud1: str = "Unitree G1-D"
            hud2: str = "W/S: Avant/Arr | A/D: Tourner | Space: Stop | U/J: Mat | I/K: Pitch | O/L: Yaw | M: Bras | G: Pinces Dex1 | R: Reset"
            while viewer.is_running():
                with ctrl.acquire_lock(), viewer.lock():
                    while not key_queue.empty():
                        kc: int = key_queue.get_nowait()
                        if kc == 87:
                            v_lin = min(v_lin + 2.0, config.wheel_max_rad_s)
                        elif kc == 83:
                            v_lin = max(v_lin - 2.0, -config.wheel_max_rad_s)
                        elif kc == 65:
                            v_ang = min(v_ang + 1.5, 4.0)
                        elif kc == 68:
                            v_ang = max(v_ang - 1.5, -4.0)
                        elif kc == 32:
                            v_lin = 0.0
                            v_ang = 0.0
                        elif kc == 85:
                            lift_each = min(lift_each + 0.03, config.lift_max_each)
                        elif kc == 74:
                            lift_each = max(lift_each - 0.03, config.lift_min_each)
                        elif kc == 73:
                            t_pitch = min(t_pitch + 0.08, config.torso_pitch_max)
                        elif kc == 75:
                            t_pitch = max(t_pitch - 0.08, config.torso_pitch_min)
                        elif kc == 79:
                            t_yaw = min(t_yaw + 0.15, config.torso_yaw_lim)
                        elif kc == 76:
                            t_yaw = max(t_yaw - 0.15, -config.torso_yaw_lim)
                        elif kc == 77:
                            arm_reach = 1.0 if arm_reach < 0.5 else 0.0
                        elif kc == 71:
                            grip_closed = not grip_closed
                        elif kc == 82:
                            ctrl.reset_unlocked(data)
                            hist = G1DTelemetry.empty()
                            v_lin = 0.0
                            v_ang = 0.0
                            lift_each = 0.05
                            t_pitch = 0.05
                            t_yaw = 0.0
                            arm_reach = 0.0
                            grip_closed = False
                            step_idx = 0

                    cmd: G1DCommand = G1DCommand(
                        v_lin_rad_s=v_lin,
                        v_ang_rad_s=v_ang,
                        lift_each_m=lift_each,
                        torso_pitch_rad=t_pitch,
                        torso_yaw_rad=t_yaw,
                        arm_reach=arm_reach,
                        gripper_close=grip_closed,
                    )
                    tel: Dict[str, float] = ctrl.step_unlocked(data, cmd)
                    step_idx += 1
                    if step_idx % 20 == 0:
                        hist.append_sample(
                            t_s=step_idx * config.dt,
                            ax_m=tel["agv_x"],
                            tz_cm=tel["torso_z"] * 100.0,
                            l_cm=tel["lift_tot"] * 100.0,
                            tw=tel["tau_wheel"],
                            tl=tel["tau_lift"],
                            tt=tel["tau_torso"],
                            ts=tel["tau_shoulder"],
                        )
                    hud1 = (
                        f"AGV=({tel['agv_x']:+.2f}, {tel['agv_y']:+.2f})m | Lift={tel['lift_tot']*100:.1f}cm | "
                        f"TorsoZ={tel['torso_z']*100:.1f}cm | Tau[Roue:{tel['tau_wheel']:.1f}Nm Mat:{tel['tau_lift']:.0f}N "
                        f"Torse:{tel['tau_torso']:.1f}Nm Epaule:{tel['tau_shoulder']:.1f}Nm]"
                    )

                now: float = time.time()
                if now - last_sync > 0.02:
                    viewer.sync()
                    last_sync = now
                    if now - last_hud > 0.08:
                        try:
                            _update_figures(fig_pos, fig_tau, hist)
                            vp = viewer.viewport
                            fw: int = max(180, min(400, (vp.width - 30) // 2))
                            fh: int = max(140, min(220, vp.height // 3))
                            rl = mujoco.MjrRect(vp.left + 10, vp.bottom + 10, fw, fh)
                            rr = mujoco.MjrRect(vp.left + vp.width - fw - 10, vp.bottom + 10, fw, fh)
                            viewer.set_figures([(rl, fig_pos), (rr, fig_tau)])
                            viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, hud1, hud2)])
                        except (RuntimeError, ValueError):
                            pass
                        last_hud = now
    except KeyboardInterrupt:
        pass


def run_benchmark(model: mujoco.MjModel, config: G1DConfig, out_png: pathlib.Path) -> None:
    data: mujoco.MjData = mujoco.MjData(model)
    ctrl: G1DController = G1DController(model, config)
    hist: G1DTelemetry = G1DTelemetry.empty()

    with ctrl.acquire_lock():
        ctrl.reset_unlocked(data)
        for step in range(3000):
            t_s: float = step * config.dt
            if t_s < 1.0:
                cmd = G1DCommand(0.0, 0.0, 0.05, 0.05, 0.0, 0.0, False)
            elif t_s < 3.5:
                a: float = min(1.0, (t_s - 1.0) / 2.0)
                cmd = G1DCommand(4.0, 0.0, 0.05 + 0.15 * a, 0.05 + 0.15 * a, 0.0, a, True)
            else:
                cmd = G1DCommand(0.0, 2.0, 0.20, 0.20, 0.4, 1.0, False)
            tel: Dict[str, float] = ctrl.step_unlocked(data, cmd)
            if step % 15 == 0:
                hist.append_sample(
                    t_s=t_s,
                    ax_m=tel["agv_x"],
                    tz_cm=tel["torso_z"] * 100.0,
                    l_cm=tel["lift_tot"] * 100.0,
                    tw=tel["tau_wheel"],
                    tl=tel["tau_lift"],
                    tt=tel["tau_torso"],
                    ts=tel["tau_shoulder"],
                    max_len=1000,
                )

    print(
        f"G1-D BENCHMARK OK | AGV=({tel['agv_x']:+.3f},{tel['agv_y']:+.3f},{tel['agv_z']:.3f})m | "
        f"Lift={tel['lift_tot']*100:.1f}cm | TorsoZ={tel['torso_z']*100:.1f}cm | "
        f"Peak[Wheel={max(hist.tau_wheel_nm):.1f}Nm Lift={max(hist.tau_lift_n):.0f}N Torso={max(hist.tau_torso_nm):.1f}Nm]"
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(hist.time_s, hist.torso_z_cm, label="Torso Z (cm)", linewidth=2.0)
    axes[0].plot(hist.time_s, hist.lift_cm, label="Telescopic Lift (cm)", linewidth=2.0)
    axes[0].plot(hist.time_s, np.array(hist.agv_x_m) * 100.0, label="AGV X (cm)", linewidth=1.8)
    axes[0].set_title("Unitree G1-D : Deplacement AGV, Elevation mat & Hauteur Torse")
    axes[0].set_ylabel("Position / Hauteur (cm)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(hist.time_s, hist.tau_wheel_nm, label="Roues max |Tau| (Nm)", linewidth=1.8)
    axes[1].plot(hist.time_s, np.array(hist.tau_lift_n) / 10.0, label="Mat |F|/10 (x10 N)", linewidth=1.8)
    axes[1].plot(hist.time_s, hist.tau_torso_nm, label="Torse |Tau| (Nm)", linewidth=1.8)
    axes[1].plot(hist.time_s, hist.tau_shoulder_nm, label="Epaules |Tau| (Nm)", linewidth=1.8)
    axes[1].set_title("Unitree G1-D : Efforts actionneurs")
    axes[1].set_xlabel("Temps (s)")
    axes[1].set_ylabel("Effort (Nm ou x10 N)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.savefig(str(out_png), dpi=130)
    if "--plot" in sys.argv:
        plt.show()
    plt.close(fig)


def main() -> None:
    here: pathlib.Path = pathlib.Path(__file__).resolve().parent
    model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(here / "unitree_G1_D.xml"))
    config: G1DConfig = G1DConfig()
    if "--vue" in sys.argv:
        run_viewer(model, config)
    else:
        run_benchmark(model, config, here / "g1_d_telemetry.png")


if __name__ == "__main__":
    main()

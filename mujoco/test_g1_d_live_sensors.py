from dataclasses import dataclass, field
import json
import math
import pathlib
import signal
import sys
import threading
import time
import tkinter as tk
from typing import Any, Dict, List, Optional, Tuple
import cv2
import mujoco
import numpy as np

if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from dds_bridge import DdsBridgeConfig, DdsSnapshotStats, G1DDdsBridge
from visual_recognition_adapter import TrackedTelemetry, VisualRecognitionBridge, VisualRecognitionConfig


@dataclass(frozen=True)
class LiveSensorConfig:
    tile_w: int = 320
    tile_h: int = 240
    panel_w: int = 320
    dt_sim: float = 0.002
    substeps_per_tick: int = 12
    lidar_n_az: int = 180
    lidar_elev_deg: Tuple[float, ...] = (-4.0, 0.0, 5.0, 12.0, 20.0)
    lidar_max_range_m: float = 3.2
    stereo_baseline_m: float = 0.055
    stereo_max_m: float = 1.6
    stereo_min_m: float = 0.22
    vision_repo: Optional[str] = None
    enable_yolo: Optional[bool] = None
    dds_enabled: bool = True
    dds_domain: int = 0
    dds_iface: str = "lo"


@dataclass
class LiveControlState:
    v_lin: float = 0.0
    v_ang: float = 0.0
    lift_each_m: float = 0.05
    torso_yaw_rad: float = 0.0
    gripper_close: bool = False
    arm_preset: int = 1
    use_sgbm_stereo: bool = False
    last_drive_ts: float = 0.0
    recording: bool = False
    grasp_active: bool = False
    grasp_case_id: int = 7
    grasp_stage: str = "idle"
    grasp_ticks_left: int = 0
    grasp_side: str = "right"
    grasp_q_start: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=float))
    grasp_q_target: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=float))
    grasp_q_plan: List[Tuple[str, np.ndarray, float, int]] = field(default_factory=list)
    grasp_plan_idx: int = 0
    grasp_step_in_stage: int = 0
    grasp_q_int: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=float))


@dataclass(frozen=True)
class TrayCaseSpec:
    case_id: int
    name: str
    short_name: str
    centre_torse_xy: Tuple[float, float]
    cyl_diam_m: float
    cyl_height_m: float
    plateau_z_m: float
    side: str


SHORT_CASE_NAMES: Dict[int, str] = {
    1: "seringue",
    2: "gaz",
    3: "gants",
    4: "pans_comp",
    5: "pans_thor",
    6: "aiguille",
    7: "pince",
    8: "rouleau",
    9: "ciseaux",
}


def load_tray_cases(json_path: pathlib.Path) -> Tuple[TrayCaseSpec, ...]:
    raw: Dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    plateau_z: float = float(raw["plateau_dans_torse"][2])
    specs: List[TrayCaseSpec] = []
    for key in sorted(raw["cases"], key=lambda k: int(k)):
        cid: int = int(key)
        entry: Dict[str, Any] = raw["cases"][key]
        xt, yt = entry["centre_torse"]
        diam, h_cyl = entry["cylindre"]
        specs.append(
            TrayCaseSpec(
                case_id=cid,
                name=str(entry["nom"]),
                short_name=SHORT_CASE_NAMES.get(cid, str(entry["nom"])[:10]),
                centre_torse_xy=(float(xt), float(yt)),
                cyl_diam_m=float(diam),
                cyl_height_m=float(h_cyl),
                plateau_z_m=plateau_z,
                side="right" if entry["bras"] == "droite" else "left",
            )
        )
    return tuple(specs)


ARM_SUFFIXES: Tuple[str, ...] = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)

ARM_PRESETS: Dict[int, Tuple[Tuple[float, ...], Tuple[float, ...], str]] = {
    1: (
        (0.08, 0.56, -0.10, -0.95, 0.0, 1.20, -0.15),
        (0.08, -0.56, 0.10, -0.95, 0.0, 1.20, 0.15),
        "Hover Tray (9 cases)",
    ),
    2: (
        (-0.10, 0.34, -0.25, 0.55, 0.0, 0.45, -0.15),
        (-0.18, -0.26, 0.25, 0.55, 0.0, 0.45, 0.15),
        "Close Approach",
    ),
    3: (
        (0.10, 0.34, 0.0, 1.28, 0.0, 0.0, 0.0),
        (0.10, -0.34, 0.0, 1.28, 0.0, 0.0, 0.0),
        "Arms Lowered",
    ),
    4: (
        (-2.00, 1.05, 0.0, 0.15, 0.0, 0.0, 0.0),
        (-2.00, -1.05, 0.0, 0.15, 0.0, 0.0, 0.0),
        "Overhead Clear",
    ),
}


class G1DLiveSensors:
    def __init__(self, xml_path: pathlib.Path, cfg: LiveSensorConfig) -> None:
        self._cfg: LiveSensorConfig = cfg
        self._model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(xml_path))
        self._data: mujoco.MjData = mujoco.MjData(self._model)
        self._lock: threading.Lock = threading.Lock()
        self._renderer: mujoco.Renderer = mujoco.Renderer(self._model, height=cfg.tile_h, width=cfg.tile_w)
        self._stereo_sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=64,
            blockSize=5,
            P1=8 * 5 * 5,
            P2=32 * 5 * 5,
            disp12MaxDiff=2,
            uniquenessRatio=8,
            speckleWindowSize=40,
            speckleRange=2,
        )
        self._act: Dict[str, int] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self._model.nu)
        }
        self._jnt_qadr: Dict[str, int] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, i): int(self._model.jnt_qposadr[i])
            for i in range(self._model.njnt)
        }
        self._jnt_dadr: Dict[str, int] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, i): int(self._model.jnt_dofadr[i])
            for i in range(self._model.njnt)
        }
        self._jnt_lim: Dict[str, Tuple[float, float]] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, i): (
                float(self._model.jnt_range[i, 0]) + 0.02,
                float(self._model.jnt_range[i, 1]) - 0.02,
            )
            for i in range(self._model.njnt)
        }
        self._cam_ids: Dict[str, int] = {
            name: mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            for name in ("torso_stereo_left", "torso_stereo_right", "left_wrist_cam", "right_wrist_cam", "agv_depth_cam")
        }
        self._agv_id: int = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "AGV_link")
        self._torso_id: int = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._site_ids: Dict[str, int] = {
            "left": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "left_dex1_tcp"),
            "right": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "right_dex1_tcp"),
        }
        self._inst_bodies: Dict[int, int] = {}
        for bid in range(self._model.nbody):
            bname: str = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname.startswith("inst_"):
                self._inst_bodies[int(bname.split("_")[1])] = bid

        self._env_geom_ids: set[int] = set()
        for gid in range(self._model.ngeom):
            gname: str = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, int(self._model.geom_bodyid[gid])) or ""
            if gname != "floor" and (gname.startswith(("op_", "med_", "wall_")) or bname == "world"):
                self._env_geom_ids.add(gid)

        self._overview_cam: mujoco.MjvCamera = mujoco.MjvCamera()
        self._overview_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._overview_cam.azimuth = 142.0
        self._overview_cam.elevation = -24.0
        self._overview_cam.distance = 2.45
        self._overview_cam.lookat[:] = [0.50, 0.0, 0.78]

        az: np.ndarray = np.linspace(0.0, 2.0 * math.pi, cfg.lidar_n_az, endpoint=False)
        el_rad: List[float] = [math.radians(e) for e in cfg.lidar_elev_deg]
        dirs: List[np.ndarray] = []
        for e in el_rad:
            ce: float = math.cos(e)
            se: float = math.sin(e)
            dirs.append(np.column_stack([ce * np.cos(az), ce * np.sin(az), np.full_like(az, se)]))
        self._local_ray_dirs: np.ndarray = np.vstack(dirs)
        self._n_rays: int = int(self._local_ray_dirs.shape[0])
        self._ray_geomid: np.ndarray = np.zeros(self._n_rays, dtype=np.int32)
        self._ray_dist: np.ndarray = np.zeros(self._n_rays, dtype=np.float64)
        self._last_vision_world: Dict[int, np.ndarray] = {}
        self._last_frame_ts: float = time.monotonic()
        self._fps_ema: float = 0.0
        self._obj_base_z_m: Dict[int, float] = {}
        json_path: pathlib.Path = xml_path.parent.parent / "config" / "cases_plateau9.json"
        self._tray_cases: Tuple[TrayCaseSpec, ...] = load_tray_cases(json_path)
        self._team_vision: VisualRecognitionBridge = VisualRecognitionBridge(
            VisualRecognitionConfig(repo_hint=cfg.vision_repo, enable_yolo=cfg.enable_yolo)
        )
        if not self._team_vision.available:
            raise RuntimeError("ESME-ADOPT-AI-HACKATHON/visual-recognition repo not found (expected tracking.py)")
        name_map: Dict[str, int] = {}
        for spec in self._tray_cases:
            name_map[spec.name.lower()] = spec.case_id
            name_map[spec.short_name.lower()] = spec.case_id
        self._dds: G1DDdsBridge = G1DDdsBridge(
            DdsBridgeConfig(enabled=cfg.dds_enabled, domain_id=cfg.dds_domain, iface=cfg.dds_iface),
            name_to_case=name_map,
        )

        with self._lock:
            mujoco.mj_resetDataKeyframe(self._model, self._data, 0)
            mujoco.mj_forward(self._model, self._data)

    def reset(self, ctrl_state: LiveControlState) -> None:
        ctrl_state.grasp_active = False
        ctrl_state.grasp_stage = "idle"
        ctrl_state.grasp_q_plan = []
        ctrl_state.grasp_q_int = np.zeros(7, dtype=float)
        self._team_vision.reset_references()
        with self._lock:
            mujoco.mj_resetDataKeyframe(self._model, self._data, 0)
            left_q, right_q, _ = ARM_PRESETS.get(ctrl_state.arm_preset, ARM_PRESETS[1])
            for idx, suf in enumerate(ARM_SUFFIXES):
                self._data.qpos[self._jnt_qadr[f"left_{suf}"]] = left_q[idx]
                self._data.qpos[self._jnt_qadr[f"right_{suf}"]] = right_q[idx]
            self._apply_controls_unlocked(ctrl_state)
            mujoco.mj_forward(self._model, self._data)
            for _ in range(150):
                mujoco.mj_step(self._model, self._data)
            for cid, bid in self._inst_bodies.items():
                self._obj_base_z_m[cid] = float(self._data.xpos[bid, 2])

    def _side_indices(self, side: str) -> Tuple[List[int], List[int], List[int], np.ndarray, np.ndarray]:
        names: List[str] = [f"{side}_{s}" for s in ARM_SUFFIXES]
        q_idx: List[int] = [self._jnt_qadr[n] for n in names]
        d_idx: List[int] = [self._jnt_dadr[n] for n in names]
        a_idx: List[int] = [self._act[f"{n}_pos"] for n in names]
        lo: np.ndarray = np.array([self._jnt_lim[n][0] for n in names], dtype=float)
        hi: np.ndarray = np.array([self._jnt_lim[n][1] for n in names], dtype=float)
        return q_idx, d_idx, a_idx, lo, hi

    def _solve_ik_unlocked(
        self,
        side: str,
        target_world: np.ndarray,
        fwd_des: np.ndarray,
        q_seed: np.ndarray,
    ) -> np.ndarray:
        q_idx, d_idx, _, lo, hi = self._side_indices(side)
        site_id: int = self._site_ids[side]
        dk: mujoco.MjData = mujoco.MjData(self._model)
        dk.qpos[:] = self._data.qpos[:]
        for i, qi in enumerate(q_idx):
            dk.qpos[qi] = float(np.clip(q_seed[i], lo[i], hi[i]))
        jacp: np.ndarray = np.zeros((3, self._model.nv), dtype=float)
        jacr: np.ndarray = np.zeros((3, self._model.nv), dtype=float)
        fwd_unit: np.ndarray = np.asarray(fwd_des, dtype=float)
        fwd_unit = fwd_unit / max(float(np.linalg.norm(fwd_unit)), 1e-6)
        for _ in range(240):
            mujoco.mj_forward(self._model, dk)
            ep: np.ndarray = target_world - dk.site_xpos[site_id]
            rot: np.ndarray = dk.site_xmat[site_id].reshape(3, 3)
            er: np.ndarray = np.cross(rot[:, 0], fwd_unit)
            if float(np.linalg.norm(ep)) < 0.0015 and float(np.linalg.norm(er)) < 0.03:
                break
            err: np.ndarray = np.concatenate([ep * 6.0, er * 1.2])
            mujoco.mj_jacSite(self._model, dk, jacp, jacr, site_id)
            jac: np.ndarray = np.vstack([jacp[:, d_idx] * 6.0, jacr[:, d_idx] * 1.2])
            dq: np.ndarray = jac.T @ np.linalg.solve(jac @ jac.T + 0.015 * np.eye(6), err)
            for i, qi in enumerate(q_idx):
                dk.qpos[qi] = float(np.clip(dk.qpos[qi] + 0.45 * dq[i], lo[i], hi[i]))
        mujoco.mj_forward(self._model, dk)
        return np.array([dk.qpos[qi] for qi in q_idx], dtype=float)

    def start_grasp_demo(self, ctrl_state: LiveControlState, case_id: int = 7) -> None:
        side: str = "left" if case_id in (3, 4, 6, 8, 9) else "right"
        sign_y: float = 1.0 if side == "right" else -1.0
        with self._lock:
            bid: int = self._inst_bodies[case_id]
            gt_obj: np.ndarray = self._data.xpos[bid].copy()
            vis_obj: Optional[np.ndarray] = self._last_vision_world.get(case_id)
            p0: np.ndarray = gt_obj.copy()
            if vis_obj is not None and float(np.linalg.norm(vis_obj[:2] - gt_obj[:2])) < 0.012:
                p0[:2] = vis_obj[:2]

            q_idx, _, _, _, _ = self._side_indices(side)
            q_now: np.ndarray = np.array([self._data.qpos[qi] for qi in q_idx], dtype=float)
            seed: np.ndarray = np.array(
                [-0.48, -0.27 * sign_y, 0.37 * sign_y, -0.02, 0.16 * sign_y, 1.55, 0.23 * sign_y],
                dtype=float,
            )
            q_clear: np.ndarray = np.array([-0.55, -0.45 * sign_y, 0.20 * sign_y, 0.20, 0.0, 1.20, 0.0], dtype=float)
            fwd_down: np.ndarray = np.array([0.25, 0.10 * sign_y, -0.96], dtype=float)
            dz_above: float = max(0.115, 0.942 - float(p0[2]))
            q_above: np.ndarray = self._solve_ik_unlocked(side, p0 + np.array([0.0, 0.0, dz_above]), fwd_down, seed)
            q_grasp: np.ndarray = self._solve_ik_unlocked(side, p0 + np.array([0.0, 0.0, 0.015]), fwd_down, q_above)
            q_lift: np.ndarray = self._solve_ik_unlocked(side, p0 + np.array([0.05, -0.04 * sign_y, 0.220]), np.array([0.65, 0.15 * sign_y, -0.74]), q_grasp)
            left_hover, right_hover, _ = ARM_PRESETS[1]
            q_return: np.ndarray = np.array(right_hover if side == "right" else left_hover, dtype=float)

        ctrl_state.grasp_side = side
        ctrl_state.grasp_case_id = case_id
        ctrl_state.grasp_q_plan = [
            ("1:Clear", q_clear, 0.041, 22),
            ("2:Above", q_above, 0.041, 36),
            ("3:Descend", q_grasp, 0.041, 48),
            ("4:Close Dex1", q_grasp, 0.000, 30),
            ("5:Lift +20cm", q_lift, 0.000, 48),
            ("6:Hold Show", q_lift, 0.000, 30),
            ("7:Lower Back", q_grasp, 0.000, 36),
            ("8:Release", q_grasp, 0.041, 18),
            ("9:Retract", q_above, 0.041, 26),
            ("10:Hover", q_return, 0.041, 24),
        ]
        ctrl_state.grasp_plan_idx = 0
        ctrl_state.grasp_step_in_stage = 0
        ctrl_state.grasp_q_start = q_now
        ctrl_state.grasp_q_int = np.zeros(7, dtype=float)
        ctrl_state.grasp_active = True

    def _apply_controls_unlocked(self, ctrl_state: LiveControlState) -> None:
        wl: float = float(np.clip(-(ctrl_state.v_lin - ctrl_state.v_ang), -8.0, 8.0))
        wr: float = float(np.clip(ctrl_state.v_lin + ctrl_state.v_ang, -8.0, 8.0))
        self._data.ctrl[self._act["Left_Wheel_vel"]] = wl
        self._data.ctrl[self._act["Right_Wheel_vel"]] = wr
        self._data.ctrl[self._act["LZ_mt_pos"]] = float(np.clip(ctrl_state.lift_each_m, 0.0, 0.21))
        self._data.ctrl[self._act["LZ_it_pos"]] = float(np.clip(ctrl_state.lift_each_m, 0.0, 0.21))
        self._data.ctrl[self._act["Yaw_pos"]] = 0.0
        self._data.ctrl[self._act["torso_pos"]] = float(np.clip(ctrl_state.torso_yaw_rad, -2.5, 2.5))

        left_q, right_q, _ = ARM_PRESETS.get(ctrl_state.arm_preset, ARM_PRESETS[1])
        ext_cmd = self._dds.read_external_arm_cmd()
        if ext_cmd is not None and not ctrl_state.grasp_active:
            q_ext_l, q_ext_r, ext_w, ext_gl, ext_gr = ext_cmd
            q_l_tgt: np.ndarray = (1.0 - ext_w) * np.asarray(left_q, dtype=float) + ext_w * q_ext_l
            q_r_tgt: np.ndarray = (1.0 - ext_w) * np.asarray(right_q, dtype=float) + ext_w * q_ext_r
        else:
            q_l_tgt = np.asarray(left_q, dtype=float)
            q_r_tgt = np.asarray(right_q, dtype=float)
            ext_gl = None
            ext_gr = None

        for idx, suf in enumerate(ARM_SUFFIXES):
            self._data.ctrl[self._act[f"left_{suf}_pos"]] = float(q_l_tgt[idx])
            self._data.ctrl[self._act[f"right_{suf}_pos"]] = float(q_r_tgt[idx])

        default_grip: float = 0.005 if ctrl_state.gripper_close else 0.041
        grip_l: float = default_grip if ext_gl is None else float(ext_gl)
        grip_r: float = default_grip if ext_gr is None else float(ext_gr)
        self._data.ctrl[self._act["left_dex1_finger_1_pos"]] = grip_l
        self._data.ctrl[self._act["left_dex1_finger_2_pos"]] = grip_l
        self._data.ctrl[self._act["right_dex1_finger_1_pos"]] = grip_r
        self._data.ctrl[self._act["right_dex1_finger_2_pos"]] = grip_r

    def _step_grasp_tick_unlocked(self, ctrl_state: LiveControlState) -> None:
        if not ctrl_state.grasp_active or ctrl_state.grasp_plan_idx >= len(ctrl_state.grasp_q_plan):
            ctrl_state.grasp_active = False
            ctrl_state.grasp_stage = "idle"
            return

        stage_name, q_tgt, grip_val, total_ticks = ctrl_state.grasp_q_plan[ctrl_state.grasp_plan_idx]
        ctrl_state.grasp_stage = stage_name
        side: str = ctrl_state.grasp_side
        q_idx, d_idx, a_idx, lo, hi = self._side_indices(side)

        self._apply_controls_unlocked(ctrl_state)
        n_sub: int = self._cfg.substeps_per_tick
        hold_den: float = float(max(1, total_ticks - 9))
        t0_u: float = float(ctrl_state.grasp_step_in_stage) / hold_den
        t1_u: float = float(ctrl_state.grasp_step_in_stage + 1) / hold_den

        for s in range(n_sub):
            frac: float = float(s + 1) / float(n_sub)
            u: float = float(np.clip((1.0 - frac) * t0_u + frac * t1_u, 0.0, 1.0))
            q_des: np.ndarray = (1.0 - u) * ctrl_state.grasp_q_start + u * q_tgt
            q_cur: np.ndarray = np.array([self._data.qpos[qi] for qi in q_idx], dtype=float)
            ctrl_state.grasp_q_int = np.clip(ctrl_state.grasp_q_int + 0.015 * (q_des - q_cur), -0.25, 0.25)
            for i, aid in enumerate(a_idx):
                kp: float = float(self._model.actuator_gainprm[aid, 0])
                bias_comp: float = float(self._data.qfrc_bias[d_idx[i]]) / max(kp, 1.0)
                self._data.ctrl[aid] = float(np.clip(q_des[i] + ctrl_state.grasp_q_int[i] + bias_comp, lo[i], hi[i]))
            self._data.ctrl[self._act[f"{side}_dex1_finger_1_pos"]] = grip_val
            self._data.ctrl[self._act[f"{side}_dex1_finger_2_pos"]] = grip_val
            mujoco.mj_step(self._model, self._data)

        ctrl_state.grasp_step_in_stage += 1
        if ctrl_state.grasp_step_in_stage >= total_ticks:
            ctrl_state.grasp_plan_idx += 1
            ctrl_state.grasp_step_in_stage = 0
            ctrl_state.grasp_q_start = np.array([self._data.qpos[qi] for qi in q_idx], dtype=float)
            if ctrl_state.grasp_plan_idx < len(ctrl_state.grasp_q_plan) and ctrl_state.grasp_q_plan[ctrl_state.grasp_plan_idx][0] == "2:Above":
                ctrl_state.grasp_q_int = np.zeros(7, dtype=float)
            if ctrl_state.grasp_plan_idx >= len(ctrl_state.grasp_q_plan):
                ctrl_state.grasp_active = False
                ctrl_state.grasp_stage = "done"

    def step_and_capture(self, ctrl_state: LiveControlState) -> Tuple[np.ndarray, Dict[str, float]]:
        ext_case: Optional[int] = self._dds.pop_grasp_case_id()
        if ext_case is not None:
            self.start_grasp_demo(ctrl_state, ext_case)

        with self._lock:
            if ctrl_state.grasp_active:
                self._step_grasp_tick_unlocked(ctrl_state)
            else:
                self._apply_controls_unlocked(ctrl_state)
                for _ in range(self._cfg.substeps_per_tick):
                    mujoco.mj_step(self._model, self._data)

            agv_pos: np.ndarray = self._data.xpos[self._agv_id].copy()
            agv_rot: np.ndarray = self._data.xmat[self._agv_id].reshape(3, 3).copy()
            self._overview_cam.lookat[:] = [agv_pos[0] + 0.35, agv_pos[1], 0.78]

            self._renderer.disable_depth_rendering()
            self._renderer.update_scene(self._data, camera=self._overview_cam)
            rgb_overview: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="torso_stereo_left")
            rgb_torso_l: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="torso_stereo_right")
            rgb_torso_r: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="left_wrist_cam")
            rgb_wrist_l: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="right_wrist_cam")
            rgb_wrist_r: np.ndarray = self._renderer.render().copy()

            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self._data, camera="torso_stereo_left")
            depth_torso: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="left_wrist_cam")
            depth_wrist_l: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="right_wrist_cam")
            depth_wrist_r: np.ndarray = self._renderer.render().copy()
            self._renderer.update_scene(self._data, camera="agv_depth_cam")
            depth_agv: np.ndarray = self._renderer.render().copy()

            cam_pos: np.ndarray = self._data.cam_xpos[self._cam_ids["torso_stereo_left"]].copy()
            cam_rot: np.ndarray = self._data.cam_xmat[self._cam_ids["torso_stereo_left"]].reshape(3, 3).copy()
            torso_pos: np.ndarray = self._data.xpos[self._torso_id].copy()
            torso_rot: np.ndarray = self._data.xmat[self._torso_id].reshape(3, 3).copy()
            imu_quat: np.ndarray = self._data.xquat[self._torso_id].copy()

            q_l: np.ndarray = np.array([self._data.qpos[self._jnt_qadr[f"left_{s}"]] for s in ARM_SUFFIXES], dtype=float)
            dq_l: np.ndarray = np.array([self._data.qvel[self._jnt_dadr[f"left_{s}"]] for s in ARM_SUFFIXES], dtype=float)
            tau_l: np.ndarray = np.array([self._data.actuator_force[self._act[f"left_{s}_pos"]] for s in ARM_SUFFIXES], dtype=float)
            q_r: np.ndarray = np.array([self._data.qpos[self._jnt_qadr[f"right_{s}"]] for s in ARM_SUFFIXES], dtype=float)
            dq_r: np.ndarray = np.array([self._data.qvel[self._jnt_dadr[f"right_{s}"]] for s in ARM_SUFFIXES], dtype=float)
            tau_r: np.ndarray = np.array([self._data.actuator_force[self._act[f"right_{s}_pos"]] for s in ARM_SUFFIXES], dtype=float)
            waist_yaw: float = float(self._data.qpos[self._jnt_qadr["torso_Joint"]])
            waist_pitch: float = float(self._data.qpos[self._jnt_qadr["Yaw_Joint"]])
            dex1_l: Tuple[float, float] = (
                float(self._data.qpos[self._jnt_qadr["left_dex1_finger_joint_1"]]),
                float(self._data.qpos[self._jnt_qadr["left_dex1_finger_joint_2"]]),
            )
            dex1_r: Tuple[float, float] = (
                float(self._data.qpos[self._jnt_qadr["right_dex1_finger_joint_1"]]),
                float(self._data.qpos[self._jnt_qadr["right_dex1_finger_joint_2"]]),
            )

            lidar_origin: np.ndarray = agv_pos + agv_rot @ np.array([0.1871, -0.0161, 0.125], dtype=float)
            world_dirs: np.ndarray = (agv_rot @ self._local_ray_dirs.T).T.ravel()
            mujoco.mj_multiRay(
                self._model,
                self._data,
                lidar_origin.astype(np.float64),
                world_dirs.astype(np.float64),
                None,
                True,
                self._agv_id,
                self._ray_geomid,
                self._ray_dist,
                None,
                self._n_rays,
                self._cfg.lidar_max_range_m,
            )
            ray_dists: np.ndarray = self._ray_dist.copy()
            ray_geoms: np.ndarray = self._ray_geomid.copy()
            tray_h_cm: float = float((self._data.xpos[self._torso_id, 2] - 0.13) * 100.0)
            target_obj_z: float = float(self._data.xpos[self._inst_bodies[ctrl_state.grasp_case_id], 2])
            grip_l_mm: float = dex1_l[0] * 1000.0
            grip_r_mm: float = dex1_r[0] * 1000.0

        self._dds.publish_state(
            q_left=q_l,
            dq_left=dq_l,
            tau_left=tau_l,
            q_right=q_r,
            dq_right=dq_r,
            tau_right=tau_r,
            waist_yaw=waist_yaw,
            waist_pitch=waist_pitch,
            imu_quat=imu_quat,
            dex1_l=dex1_l,
            dex1_r=dex1_r,
        )

        now_ts: float = time.monotonic()
        dt_tick: float = max(1e-3, now_ts - self._last_frame_ts)
        self._last_frame_ts = now_ts
        inst_fps: float = 1.0 / dt_tick
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else 0.85 * self._fps_ema + 0.15 * inst_fps

        fovy_deg: float = float(self._model.cam_fovy[self._cam_ids["torso_stereo_left"]])
        fy: float = 0.5 * float(self._cfg.tile_h) / math.tan(0.5 * math.radians(fovy_deg))

        det_rgb, detected_cnt, vision_world = self._annotate_tray_rgb(
            rgb_torso_l,
            depth_torso,
            cam_pos,
            cam_rot,
            torso_pos,
            torso_rot,
            fy,
        )
        if vision_world:
            self._last_vision_world.update(vision_world)

        stereo_heat, min_stereo_m = self._render_stereo_proximity_heatmap(
            rgb_torso_l, rgb_torso_r, depth_torso, fy, ctrl_state.use_sgbm_stereo
        )
        wrist_l_hud, wrist_l_cm = self._annotate_wrist(rgb_wrist_l, depth_wrist_l, "Left Wrist Dex1")
        wrist_r_hud, wrist_r_cm = self._annotate_wrist(rgb_wrist_r, depth_wrist_r, "Right Wrist Dex1")
        lidar_hud, min_lidar_m, min_lidar_deg, agv_min_m = self._render_lidar_heatmap(ray_dists, ray_geoms, depth_agv)

        vis_tag: str = "Team YOLO+ORB" if self._team_vision.yolo_active else "Team tracking.py"
        dds_stats: DdsSnapshotStats = self._dds.stats()
        self._dds.publish_vision_payload(
            {
                "backend": vis_tag,
                "yolo": self._team_vision.yolo_status,
                "yolo_raw": [{"cls": c, "conf": round(s, 3)} for c, s in self._team_vision.raw_yolo],
                "fps": round(self._fps_ema, 1),
                "lidar_min_m": round(min_lidar_m, 3),
                "lidar_min_deg": round(min_lidar_deg, 1),
                "grasp_stage": ctrl_state.grasp_stage,
                "objects": [
                    {
                        "id": t.case_id,
                        "name": t.name,
                        "src": t.src,
                        "visible": t.visible,
                        "angle_deg": None if t.angle_deg is None else round(t.angle_deg, 1),
                        "torso_xyz_cm": None if t.torso_xyz_cm is None else [round(v, 1) for v in t.torso_xyz_cm],
                    }
                    for t in self._team_vision.telemetry
                ],
            }
        )
        dds_stats = self._dds.stats()

        phase_label: str = (
            f"GRASP #{ctrl_state.grasp_case_id} {ctrl_state.grasp_stage}"
            if ctrl_state.grasp_active
            else ARM_PRESETS[ctrl_state.arm_preset][2]
        )
        overview_hud: np.ndarray = self._label_tile(rgb_overview, f"3D G1-D | {phase_label}")
        det_hud: np.ndarray = self._label_tile(det_rgb, f"Torso [{vis_tag}] | {detected_cnt}/9")

        top_row: np.ndarray = np.hstack([overview_hud, det_hud, stereo_heat])
        bot_row: np.ndarray = np.hstack([wrist_l_hud, wrist_r_hud, lidar_hud])
        cam_grid: np.ndarray = np.vstack([top_row, bot_row])

        base_z: float = self._obj_base_z_m.get(ctrl_state.grasp_case_id, target_obj_z)
        obj_dz_cm: float = (target_obj_z - base_z) * 100.0
        metrics: Dict[str, float] = {
            "detected": float(detected_cnt),
            "min_stereo_m": min_stereo_m,
            "min_lidar_m": min_lidar_m,
            "min_lidar_deg": min_lidar_deg,
            "agv_min_m": agv_min_m,
            "wrist_l_cm": wrist_l_cm,
            "wrist_r_cm": wrist_r_cm,
            "tray_h_cm": tray_h_cm,
            "obj_z_m": target_obj_z,
            "obj_dz_cm": obj_dz_cm,
            "grip_l_mm": grip_l_mm,
            "grip_r_mm": grip_r_mm,
            "fps": self._fps_ema,
            "dds_tx": float(dds_stats.tx_lowstate),
            "dds_rx": float(dds_stats.rx_arm_cmd + dds_stats.rx_grasp_cmd),
        }
        panel: np.ndarray = self._render_telemetry_panel(ctrl_state, metrics, vis_tag, dds_stats)
        grid: np.ndarray = np.hstack([cam_grid, panel])
        return grid, metrics

    def _render_telemetry_panel(
        self,
        ctrl_state: LiveControlState,
        metrics: Dict[str, float],
        vis_tag: str,
        dds_stats: DdsSnapshotStats,
    ) -> np.ndarray:
        panel_h: int = self._cfg.tile_h * 2
        panel_w: int = self._cfg.panel_w
        bgr: np.ndarray = np.full((panel_h, panel_w, 3), (32, 22, 16), dtype=np.uint8)
        cv2.rectangle(bgr, (0, 0), (panel_w, 24), (48, 32, 20), -1)
        cv2.putText(
            bgr,
            f"FEEDBACK TEMPS REEL | {metrics['fps']:4.1f} FPS",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 242, 225),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(bgr, f"Vision: {vis_tag} (ESME)", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (120, 240, 140), 1, cv2.LINE_AA)
        yolo_txt: str = f"YOLO26: {self._team_vision.yolo_status}"
        if self._team_vision.yolo_active:
            raw_y: List[Tuple[str, float]] = self._team_vision.raw_yolo
            raw_lbl: str = ", ".join(f"{c}:{s:.2f}" for c, s in raw_y[:2]) if raw_y else "0 classe COCO tray"
            yolo_txt = f"YOLO26 [{self._team_vision.yolo_status}]: {raw_lbl}"
        cv2.putText(bgr, yolo_txt[:46], (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 220, 255), 1, cv2.LINE_AA)

        if dds_stats.connected:
            ext_lbl: str = " [EXT arm_sdk]" if dds_stats.ext_arm_active else ""
            dds_txt: str = f"CycloneDDS [{dds_stats.iface} D{dds_stats.domain_id}] TX:{dds_stats.tx_lowstate} RX:{dds_stats.rx_arm_cmd}{ext_lbl}"
            dds_col: Tuple[int, int, int] = (110, 255, 160) if dds_stats.ext_arm_active else (140, 220, 255)
        else:
            dds_txt = f"CycloneDDS OFF ({dds_stats.last_error[:24]})"
            dds_col = (120, 130, 245)
        cv2.putText(bgr, dds_txt[:48], (8, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.34, dds_col, 1, cv2.LINE_AA)

        act_color: Tuple[int, int, int] = (80, 175, 255) if ctrl_state.grasp_active else (210, 210, 210)
        act_str: str = (
            f"SAISIE #{ctrl_state.grasp_case_id} ({ctrl_state.grasp_side.upper()}) -> {ctrl_state.grasp_stage}"
            if ctrl_state.grasp_active
            else f"ACTION : {ARM_PRESETS[ctrl_state.arm_preset][2]}"
        )
        cv2.putText(bgr, act_str[:46], (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.36, act_color, 1, cv2.LINE_AA)

        gl_mm: float = metrics["grip_l_mm"]
        gr_mm: float = metrics["grip_r_mm"]
        dz_cm: float = metrics["obj_dz_cm"]
        wl_cm: float = metrics["wrist_l_cm"]
        wr_cm: float = metrics["wrist_r_cm"]
        grip_lbl: str = "HOLD" if (ctrl_state.gripper_close or (ctrl_state.grasp_active and ctrl_state.grasp_stage in ("4:Close Dex1", "5:Lift +20cm", "6:Hold Show", "7:Lower Back"))) else "OPEN"
        cv2.putText(
            bgr,
            f"Dex1 {grip_lbl} ({gl_mm:4.1f}/{gr_mm:4.1f}mm) dZ:{dz_cm:+5.1f}cm",
            (8, 107),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.355,
            (110, 235, 255) if grip_lbl == "HOLD" else (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        wr_col: Tuple[int, int, int] = (70, 100, 255) if min(wl_cm, wr_cm) < 22.0 else (200, 220, 230)
        cv2.putText(
            bgr,
            f"Poignet L/R: {wl_cm:5.1f} / {wr_cm:5.1f} cm | AGV:{metrics['agv_min_m']:.2f}m",
            (8, 123),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            wr_col,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr,
            f"LiDAR Min: {metrics['min_lidar_m']:.2f}m ({metrics['min_lidar_deg']:+.0f}deg)",
            (8, 139),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 200, 110),
            1,
            cv2.LINE_AA,
        )
        cv2.line(bgr, (6, 147), (panel_w - 6, 147), (75, 65, 55), 1)
        cv2.putText(bgr, "ID", (6, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "OBJET", (28, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "SRC", (112, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "ANG", (158, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "TORSE X,Y,Z (cm)", (198, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 195, 210), 1, cv2.LINE_AA)

        rows_by_id: Dict[int, TrackedTelemetry] = {t.case_id: t for t in self._team_vision.telemetry}
        y0: int = 184
        for idx, spec in enumerate(self._tray_cases):
            row_y: int = y0 + idx * 31
            t: Optional[TrackedTelemetry] = rows_by_id.get(spec.case_id)
            is_tgt: bool = ctrl_state.grasp_active and ctrl_state.grasp_case_id == spec.case_id
            if is_tgt:
                cv2.rectangle(bgr, (4, row_y - 14), (panel_w - 4, row_y + 11), (36, 62, 95), -1)
            mark: str = ">" if is_tgt else ""
            if t is None:
                col: Tuple[int, int, int] = (140, 140, 145)
                src_s: str = "--"
                ang_s: str = "--"
                xyz_s: str = "(attente)"
            else:
                src_s = t.src[:5]
                ang_s = f"{t.angle_deg:+.0f}d" if t.angle_deg is not None else "--"
                if t.torso_xyz_cm is not None:
                    xyz_s = f"{t.torso_xyz_cm[0]:+.0f}, {t.torso_xyz_cm[1]:+.0f}, {t.torso_xyz_cm[2]:+.0f}"
                else:
                    xyz_s = "(occulte)"
                if not t.visible:
                    col = (80, 95, 245)
                elif t.src == "ORB":
                    col = (95, 235, 130)
                else:
                    col = (70, 225, 255)
            cv2.putText(bgr, f"{mark}{spec.case_id}", (6, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, spec.short_name[:10], (28, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, src_s, (112, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, ang_s, (158, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, xyz_s, (198, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)

        cv2.putText(
            bgr,
            "[P/T/O]=Grasp [M]=SGBM [V]=MP4 [G]=Dex1 [X]=Reset",
            (6, panel_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            (150, 165, 180),
            1,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _label_tile(self, rgb: np.ndarray, title: str, badge_color: Tuple[int, int, int] = (20, 26, 36)) -> np.ndarray:
        out: np.ndarray = rgb.copy()
        cv2.rectangle(out, (0, 0), (self._cfg.tile_w, 22), badge_color, -1)
        cv2.putText(out, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 246, 255), 1, cv2.LINE_AA)
        return out

    def _seed_rects_from_plateau_json(
        self,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        torso_pos: np.ndarray,
        torso_rot: np.ndarray,
        fy: float,
    ) -> Dict[int, Tuple[Tuple[int, int, int, int], str]]:
        cx: float = 0.5 * float(self._cfg.tile_w)
        cy: float = 0.5 * float(self._cfg.tile_h)
        w_img: int = self._cfg.tile_w
        h_img: int = self._cfg.tile_h
        seeds: Dict[int, Tuple[Tuple[int, int, int, int], str]] = {}
        for spec in self._tray_cases:
            xt, yt = spec.centre_torse_xy
            r: float = max(0.028, spec.cyl_diam_m * 0.65)
            zc: float = spec.plateau_z_m + 0.015 + 0.5 * spec.cyl_height_m
            dz: float = 0.45 * spec.cyl_height_m
            corners_t: np.ndarray = np.array(
                [
                    [xt + sx * r, yt + sy * r, zc + sz * dz]
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz in (-1.0, 1.0)
                ],
                dtype=float,
            )
            corners_w: np.ndarray = torso_pos + (torso_rot @ corners_t.T).T
            corners_c: np.ndarray = (cam_rot.T @ (corners_w - cam_pos).T).T
            if np.any(corners_c[:, 2] >= -0.05):
                continue
            us: np.ndarray = cx + fy * (corners_c[:, 0] / -corners_c[:, 2])
            vs: np.ndarray = cy - fy * (corners_c[:, 1] / -corners_c[:, 2])
            x1: int = max(0, int(np.min(us)) - 4)
            y1: int = max(0, int(np.min(vs)) - 4)
            x2: int = min(w_img - 1, int(np.max(us)) + 4)
            y2: int = min(h_img - 1, int(np.max(vs)) + 4)
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                seeds[spec.case_id] = ((x1, y1, x2, y2), spec.short_name)
        return seeds

    def _annotate_tray_rgb(
        self,
        rgb_left: np.ndarray,
        depth_m: np.ndarray,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        torso_pos: np.ndarray,
        torso_rot: np.ndarray,
        fy: float,
    ) -> Tuple[np.ndarray, int, Dict[int, np.ndarray]]:
        bgr: np.ndarray = cv2.cvtColor(rgb_left, cv2.COLOR_RGB2BGR)
        cx: float = 0.5 * float(self._cfg.tile_w)
        cy: float = 0.5 * float(self._cfg.tile_h)
        uu: np.ndarray
        vv: np.ndarray
        uu, vv = np.meshgrid(np.arange(self._cfg.tile_w, dtype=float), np.arange(self._cfg.tile_h, dtype=float))
        p_cam: np.ndarray = np.stack([(uu - cx) * depth_m / fy, -(vv - cy) * depth_m / fy, -depth_m], axis=-1)
        p_world: np.ndarray = cam_pos + np.einsum("ij,hwj->hwi", cam_rot, p_cam)
        p_torso: np.ndarray = np.einsum("ji,hwj->hwi", torso_rot, p_world - torso_pos)

        if not self._team_vision.initialized:
            seeds: Dict[int, Tuple[Tuple[int, int, int, int], str]] = self._seed_rects_from_plateau_json(
                cam_pos, cam_rot, torso_pos, torso_rot, fy
            )
            self._team_vision.register_from_seeds(bgr, seeds)

        vis_bgr, detected_cnt, vision_world = self._team_vision.track_and_annotate(
            bgr, depth_m, p_world, p_torso
        )
        return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB), detected_cnt, vision_world

    def _render_stereo_proximity_heatmap(
        self,
        rgb_left: np.ndarray,
        rgb_right: np.ndarray,
        depth_m: np.ndarray,
        fy: float,
        use_sgbm: bool,
    ) -> Tuple[np.ndarray, float]:
        if use_sgbm:
            gl: np.ndarray = cv2.cvtColor(rgb_left, cv2.COLOR_RGB2GRAY)
            gr: np.ndarray = cv2.cvtColor(rgb_right, cv2.COLOR_RGB2GRAY)
            disp: np.ndarray = self._stereo_sgbm.compute(gl, gr).astype(np.float32) / 16.0
            metric_d: np.ndarray = np.where(disp > 2.5, (fy * self._cfg.stereo_baseline_m) / np.maximum(disp, 1.0), self._cfg.stereo_max_m)
            mode_tag: str = "Stereo SGBM"
        else:
            metric_d = depth_m
            mode_tag = "Torso Depth"

        h, w = metric_d.shape
        roi_d: np.ndarray = metric_d[int(0.18 * h):int(0.72 * h), int(0.24 * w):int(0.76 * w)]
        valid: np.ndarray = roi_d[roi_d > 0.26]
        min_d: float = float(np.percentile(valid, 2)) if valid.size > 0 else self._cfg.stereo_max_m

        clipped: np.ndarray = np.clip(metric_d, self._cfg.stereo_min_m, self._cfg.stereo_max_m)
        inv_prox: np.ndarray = (self._cfg.stereo_max_m - clipped) / (self._cfg.stereo_max_m - self._cfg.stereo_min_m)
        u8_prox: np.ndarray = np.clip(inv_prox * 255.0, 0.0, 255.0).astype(np.uint8)
        heat_bgr: np.ndarray = cv2.applyColorMap(u8_prox, cv2.COLORMAP_INFERNO)
        heat_rgb: np.ndarray = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        badge_col: Tuple[int, int, int] = (170, 35, 35) if min_d < 0.36 else (20, 26, 36)
        out: np.ndarray = self._label_tile(heat_rgb, f"{mode_tag} Heat | Min={min_d * 100.0:.0f}cm", badge_col)
        cv2.putText(out, "PROCHE (22cm)", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 220, 90), 1, cv2.LINE_AA)
        cv2.putText(out, "LOIN (1.6m)", (w - 86, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 190, 255), 1, cv2.LINE_AA)
        return out, min_d

    def _annotate_wrist(self, rgb: np.ndarray, depth_m: np.ndarray, title: str) -> Tuple[np.ndarray, float]:
        h, w = depth_m.shape
        cy: int = h // 2
        cx: int = w // 2
        patch: np.ndarray = depth_m[cy - 10:cy + 10, cx - 10:cx + 10]
        dist_cm: float = float(np.median(patch) * 100.0)

        inv_prox: np.ndarray = np.clip((0.70 - np.clip(depth_m, 0.06, 0.70)) / 0.64, 0.0, 1.0)
        heat_bgr: np.ndarray = cv2.applyColorMap((inv_prox * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        heat_rgb: np.ndarray = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        blend: np.ndarray = cv2.addWeighted(rgb, 0.76, heat_rgb, 0.24, 0.0)

        cv2.circle(blend, (cx, cy), 14, (80, 255, 130), 1)
        cv2.line(blend, (cx - 18, cy), (cx + 18, cy), (80, 255, 130), 1)
        cv2.line(blend, (cx, cy - 18), (cx, cy + 18), (80, 255, 130), 1)
        badge_col: Tuple[int, int, int] = (170, 35, 35) if dist_cm < 18.0 else (20, 26, 36)
        return self._label_tile(blend, f"{title} | Cible={dist_cm:.1f}cm", badge_col), dist_cm

    def _render_lidar_heatmap(
        self,
        ray_dists: np.ndarray,
        ray_geoms: np.ndarray,
        depth_agv: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float]:
        w: int = self._cfg.tile_w
        h: int = self._cfg.tile_h
        canvas: np.ndarray = np.full((h, w, 3), (14, 18, 26), dtype=np.uint8)
        cx: int = w // 2
        cy: int = h // 2 + 12
        max_r: float = self._cfg.lidar_max_range_m
        scale: float = float(min(w, h) * 0.42) / max_r

        n_az: int = self._cfg.lidar_n_az
        is_env: np.ndarray = np.isin(ray_geoms, list(self._env_geom_ids)) if self._env_geom_ids else (ray_geoms >= 0)
        valid_mask: np.ndarray = is_env & (ray_dists > 0.28)
        dists_2d: np.ndarray = np.where(valid_mask, ray_dists, max_r).reshape(-1, n_az)
        min_per_az: np.ndarray = np.min(dists_2d, axis=0)
        az_vals: np.ndarray = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)

        heat_polar: np.ndarray = np.zeros((h, w), dtype=np.float32)
        for i in range(n_az):
            d_m: float = float(min_per_az[i])
            if d_m >= max_r - 0.05:
                continue
            ang: float = float(az_vals[i])
            px: int = int(round(cx - d_m * math.sin(ang) * scale))
            py: int = int(round(cy - d_m * math.cos(ang) * scale))
            intensity: float = float(np.clip((max_r - d_m) / (max_r - 0.25), 0.15, 1.0))
            if 0 <= px < w and 0 <= py < h:
                cv2.circle(heat_polar, (px, py), 6, intensity, -1)

        heat_blur: np.ndarray = cv2.GaussianBlur(heat_polar, (15, 15), 4.0)
        heat_norm: np.ndarray = np.clip(heat_blur * 255.0, 0.0, 255.0).astype(np.uint8)
        heat_rgb: np.ndarray = cv2.cvtColor(cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        canvas = np.where((heat_norm > 12)[:, :, None], heat_rgb, canvas)

        for ring_m in (0.5, 1.0, 2.0, 3.0):
            rr: int = int(round(ring_m * scale))
            cv2.circle(canvas, (cx, cy), rr, (55, 68, 86), 1)
            cv2.putText(canvas, f"{ring_m:.1f}m", (cx + 3, max(26, cy - rr + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 150, 175), 1)

        for i in range(n_az):
            d_m = float(min_per_az[i])
            if d_m < max_r - 0.05:
                ang = float(az_vals[i])
                px = int(round(cx - d_m * math.sin(ang) * scale))
                py = int(round(cy - d_m * math.cos(ang) * scale))
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(canvas, (px, py), 2, (255, 255, 255), -1)

        cv2.circle(canvas, (cx, cy), 6, (80, 220, 255), -1)
        cv2.arrowedLine(canvas, (cx, cy), (cx, cy - 18), (80, 220, 255), 2, tipLength=0.35)

        min_idx: int = int(np.argmin(min_per_az))
        min_lidar_m: float = float(min_per_az[min_idx])
        min_az_deg: float = float(math.degrees((az_vals[min_idx] + math.pi) % (2.0 * math.pi) - math.pi))
        agv_valid: np.ndarray = depth_agv[(depth_agv > 0.25) & (depth_agv < 3.0)]
        agv_min_m: float = float(np.percentile(agv_valid, 2)) if agv_valid.size > 0 else 3.0

        badge_col: Tuple[int, int, int] = (170, 35, 35) if min_lidar_m < 0.60 else (20, 26, 36)
        out: np.ndarray = self._label_tile(canvas, f"LiDAR 360 Heat | Min={min_lidar_m:.2f}m ({min_az_deg:+.0f}deg)", badge_col)
        cv2.putText(out, f"AGV Depth Min: {agv_min_m:.2f}m", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 235, 255), 1, cv2.LINE_AA)
        return out, min_lidar_m, min_az_deg, agv_min_m

    def close(self) -> None:
        self._dds.close()
        with self._lock:
            self._renderer.close()


def _rgb_to_ppm(rgb: np.ndarray) -> bytes:
    header: bytes = f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii")
    return header + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()


def run_demo_grasp_video(
    xml_path: pathlib.Path,
    mp4_path: pathlib.Path,
    seq_png_path: pathlib.Path,
    case_id: int,
    cfg: LiveSensorConfig,
) -> int:
    sim: G1DLiveSensors = G1DLiveSensors(xml_path, cfg)
    state: LiveControlState = LiveControlState()
    writer: Optional[cv2.VideoWriter] = None
    try:
        sim.reset(state)
        grid0, m0 = sim.step_and_capture(state)
        z_start: float = m0["obj_z_m"]
        h, w, _ = grid0.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 24.0, (w, h))

        sim.start_grasp_demo(state, case_id=case_id)
        max_z: float = z_start
        stage_snaps: Dict[str, np.ndarray] = {}
        while state.grasp_active:
            grid, metrics = sim.step_and_capture(state)
            max_z = max(max_z, metrics["obj_z_m"])
            writer.write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            if state.grasp_stage in ("2:Above", "4:Close Dex1", "5:Lift +20cm", "8:Release"):
                stage_snaps[state.grasp_stage] = grid.copy()

        frames: List[np.ndarray] = [
            stage_snaps.get(k, grid0) for k in ("2:Above", "4:Close Dex1", "5:Lift +20cm", "8:Release")
        ]
        mosaic: np.ndarray = np.vstack([np.hstack([frames[0], frames[1]]), np.hstack([frames[2], frames[3]])])
        cv2.imwrite(str(seq_png_path), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))
        delta_cm: float = (max_z - z_start) * 100.0
        dds_st: DdsSnapshotStats = sim._dds.stats()
        print(
            f"GRASP_VIDEO_OK case={case_id} lift_delta_cm={delta_cm:+.1f} "
            f"vision={sim._team_vision.backend_label} dds_tx={dds_st.tx_lowstate} "
            f"mp4={mp4_path} sequence_png={seq_png_path}"
        )
        return 0 if delta_cm >= 12.0 else 2
    finally:
        if writer is not None:
            writer.release()
        sim.close()


def run_snapshot(xml_path: pathlib.Path, out_path: pathlib.Path, cfg: LiveSensorConfig) -> int:
    sim: G1DLiveSensors = G1DLiveSensors(xml_path, cfg)
    state: LiveControlState = LiveControlState()
    try:
        sim.reset(state)
        grid, metrics = sim.step_and_capture(state)
        cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        dds_st: DdsSnapshotStats = sim._dds.stats()
        print(
            f"LIVE_SENSORS_SNAPSHOT_OK vision={sim._team_vision.backend_label} detected={int(metrics['detected'])}/9 "
            f"dds={'ON' if dds_st.connected else 'OFF'} tx={dds_st.tx_lowstate} min_stereo={metrics['min_stereo_m']:.2f}m "
            f"min_lidar={metrics['min_lidar_m']:.2f}m agv_min={metrics['agv_min_m']:.2f}m out={out_path}"
        )
        return 0
    finally:
        sim.close()


def run_live_gui(xml_path: pathlib.Path, mp4_path: pathlib.Path, cfg: LiveSensorConfig) -> int:
    sim: G1DLiveSensors = G1DLiveSensors(xml_path, cfg)
    state: LiveControlState = LiveControlState()
    sim.reset(state)

    root: tk.Tk = tk.Tk()
    root.title("T.A.R.S.-Med G1-D — ESME visual-recognition + CycloneDDS + Dex1")
    root.configure(bg="#11161f")

    img_label: tk.Label = tk.Label(root, bg="#11161f")
    img_label.pack(padx=6, pady=6)

    status_var: tk.StringVar = tk.StringVar(value="Initializing...")
    status_lbl: tk.Label = tk.Label(root, textvariable=status_var, fg="#e6eef8", bg="#1a2230", font=("Monospace", 10), pady=4)
    status_lbl.pack(fill=tk.X, padx=6)

    bar1: tk.Frame = tk.Frame(root, bg="#11161f")
    bar1.pack(fill=tk.X, padx=6, pady=(6, 2))
    bar2: tk.Frame = tk.Frame(root, bg="#11161f")
    bar2.pack(fill=tk.X, padx=6, pady=(2, 6))

    writer_ref: List[Optional[cv2.VideoWriter]] = [None]

    def drive(v_lin: float, v_ang: float) -> None:
        state.v_lin = v_lin
        state.v_ang = v_ang
        state.last_drive_ts = time.monotonic()

    def step_lift(delta: float) -> None:
        state.lift_each_m = float(np.clip(state.lift_each_m + delta, 0.0, 0.21))

    def set_preset(idx: int) -> None:
        state.grasp_active = False
        state.arm_preset = idx

    def toggle_stereo() -> None:
        state.use_sgbm_stereo = not state.use_sgbm_stereo

    def toggle_grip() -> None:
        state.gripper_close = not state.gripper_close

    def toggle_record() -> None:
        if state.recording:
            state.recording = False
            if writer_ref[0] is not None:
                writer_ref[0].release()
                writer_ref[0] = None
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer_ref[0] = cv2.VideoWriter(str(mp4_path), fourcc, 24.0, (cfg.tile_w * 3 + cfg.panel_w, cfg.tile_h * 2))
            state.recording = True

    row1_btns: Tuple[Tuple[str, object], ...] = (
        ("Avancer (Z/W)", lambda: drive(3.2, 0.0)),
        ("Reculer (S)", lambda: drive(-3.2, 0.0)),
        ("Gauche (Q/A)", lambda: drive(0.0, 2.4)),
        ("Droite (D)", lambda: drive(0.0, -2.4)),
        ("Stop (Espace)", lambda: drive(0.0, 0.0)),
        ("Mat + (R)", lambda: step_lift(0.025)),
        ("Mat - (F)", lambda: step_lift(-0.025)),
        ("Pince O/F (G)", toggle_grip),
        ("Stereo/Depth (M)", toggle_stereo),
        ("Rec Video (V)", toggle_record),
    )
    row2_btns: Tuple[Tuple[str, object], ...] = (
        ("Saisir #7 Pince Stylo (P)", lambda: sim.start_grasp_demo(state, 7)),
        ("Saisir #5 Pansement (T)", lambda: sim.start_grasp_demo(state, 5)),
        ("Saisir #8 Rouleau (O)", lambda: sim.start_grasp_demo(state, 8)),
        ("Pose 1 Hover", lambda: set_preset(1)),
        ("Pose 2 Approche", lambda: set_preset(2)),
        ("Pose 3 Bas", lambda: set_preset(3)),
        ("Pose 4 Haut", lambda: set_preset(4)),
        ("Reset (X)", lambda: sim.reset(state)),
    )
    for text, cmd in row1_btns:
        tk.Button(bar1, text=text, command=cmd, bg="#253042", fg="#f0f5fa", relief=tk.FLAT, padx=5, pady=3).pack(side=tk.LEFT, padx=2)
    for text, cmd in row2_btns:
        bg_col: str = "#1f4f3c" if text.startswith("Saisir") else "#253042"
        tk.Button(bar2, text=text, command=cmd, bg=bg_col, fg="#f0f5fa", relief=tk.FLAT, padx=5, pady=3).pack(side=tk.LEFT, padx=2)

    def on_key(event: tk.Event) -> None:
        k: str = event.keysym.lower()
        if k in ("z", "w", "up"):
            drive(3.2, 0.0)
        elif k in ("s", "down"):
            drive(-3.2, 0.0)
        elif k in ("q", "a", "left"):
            drive(0.0, 2.4)
        elif k in ("d", "right"):
            drive(0.0, -2.4)
        elif k == "space":
            drive(0.0, 0.0)
        elif k == "r":
            step_lift(0.025)
        elif k == "f":
            step_lift(-0.025)
        elif k == "g":
            toggle_grip()
        elif k == "m":
            toggle_stereo()
        elif k == "v":
            toggle_record()
        elif k == "p":
            sim.start_grasp_demo(state, 7)
        elif k == "t":
            sim.start_grasp_demo(state, 5)
        elif k == "o":
            sim.start_grasp_demo(state, 8)
        elif k == "1":
            set_preset(1)
        elif k == "2":
            set_preset(2)
        elif k == "3":
            set_preset(3)
        elif k == "4":
            set_preset(4)
        elif k == "x":
            sim.reset(state)
        elif k == "escape":
            root.destroy()

    root.bind("<KeyPress>", on_key)
    photo_ref: List[Optional[tk.PhotoImage]] = [None]
    stop_flag: List[bool] = [False]
    prev_sigint = signal.getsignal(signal.SIGINT)

    def handle_sigint(_signum: int, _frame: object) -> None:
        stop_flag[0] = True

    signal.signal(signal.SIGINT, handle_sigint)

    def tick() -> None:
        if stop_flag[0]:
            root.destroy()
            return
        try:
            if state.last_drive_ts > 0.0 and (time.monotonic() - state.last_drive_ts) > 0.35:
                state.v_lin = 0.0
                state.v_ang = 0.0
            grid, metrics = sim.step_and_capture(state)
            if state.recording and writer_ref[0] is not None:
                writer_ref[0].write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            photo = tk.PhotoImage(data=_rgb_to_ppm(grid), format="PPM")
            photo_ref[0] = photo
            img_label.configure(image=photo)
            mode_lbl: str = "Stereo SGBM" if state.use_sgbm_stereo else "Depth Map"
            vis_lbl: str = "YOLO+ORB" if sim._team_vision.yolo_active else "tracking.py"
            rec_lbl: str = "REC" if state.recording else "LIVE"
            status_var.set(
                f"[{rec_lbl} | {vis_lbl} | DDS TX:{int(metrics['dds_tx'])} RX:{int(metrics['dds_rx'])}] "
                f"Det={int(metrics['detected'])}/9 | {mode_lbl}={metrics['min_stereo_m']:.2f}m | "
                f"LiDAR={metrics['min_lidar_m']:.2f}m ({metrics['min_lidar_deg']:+.0f}deg) | "
                f"Wrist L/R={metrics['wrist_l_cm']:.1f}/{metrics['wrist_r_cm']:.1f}cm | Grasp={state.grasp_stage}"
            )
            root.after(20, tick)
        except KeyboardInterrupt:
            root.destroy()

    root.after(10, tick)
    try:
        root.mainloop()
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if writer_ref[0] is not None:
            writer_ref[0].release()
        sim.close()
    return 0


def _parse_arg(flag: str, default: str) -> str:
    if flag in sys.argv:
        idx: int = sys.argv.index(flag)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default


def main() -> int:
    base_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    xml_path: pathlib.Path = base_dir / "unitree_G1_D_lab.xml"
    snap_path: pathlib.Path = base_dir / "g1_d_live_sensors.png"
    mp4_path: pathlib.Path = pathlib.Path(_parse_arg("--mp4", str(base_dir / "g1_d_grasp_demo.mp4")))
    seq_png: pathlib.Path = base_dir / "g1_d_grasp_sequence.png"
    case_id: int = int(_parse_arg("--case", "7"))
    vision_repo: Optional[str] = _parse_arg("--vision-repo", "") or None
    dds_iface: str = _parse_arg("--iface", "lo")
    dds_domain: int = int(_parse_arg("--domain", "0"))
    enable_yolo: Optional[bool] = True if "--yolo" in sys.argv else False if "--no-yolo" in sys.argv else None
    cfg: LiveSensorConfig = LiveSensorConfig(
        vision_repo=vision_repo,
        enable_yolo=enable_yolo,
        dds_enabled="--no-dds" not in sys.argv,
        dds_domain=dds_domain,
        dds_iface=dds_iface,
    )

    if "--demo-grasp" in sys.argv:
        return run_demo_grasp_video(xml_path, mp4_path, seq_png, case_id, cfg)
    if "--snapshot" in sys.argv:
        return run_snapshot(xml_path, snap_path, cfg)
    return run_live_gui(xml_path, mp4_path, cfg)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyboardInterrupt, tk.TclError) as exc:
        print(f"G1D_LIVE_SENSORS_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

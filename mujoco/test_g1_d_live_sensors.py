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

from dds_bridge import DdsBridgeConfig, DdsSnapshotStats, G1DDdsBridge, RealRobotFeedback
from ik_grasp_planner import GripperTargets, compute_case_gripper_targets, solve_anti_twist_ik
from teleimager_bridge import TeleimagerBridge, TeleimagerConfig, TeleimagerFrameSet
from visual_recognition_adapter import TrackedTelemetry, VisualRecognitionBridge, VisualRecognitionConfig
from voice_bridge import VoiceBridge, VoiceCommand, VoiceConfig, VoiceSnapshot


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
    dds_domain: int = 1
    dds_iface: str = "lo"
    mirror_real: bool = False
    arm_on_start: bool = False
    real_cam_source: str = ""
    real_wrist_l_source: str = ""
    real_wrist_r_source: str = ""
    teleimager_host: str = ""
    teleimager_port: int = 60000
    voice_enabled: bool = False
    voice_mic: bool = False
    voice_robot_mcast: bool = False
    voice_wav_path: str = ""
    vosk_model_hint: Optional[str] = None
    voice_grammar: bool = False
    voice_tts: bool = False


class _RealCameraReader:
    def __init__(self, source: str, width: int, height: int) -> None:
        self._source: str = source.strip()
        self._width: int = width
        self._height: int = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._rs_pipeline: Any = None
        self._rs_align: Any = None
        self._rs_depth_scale: float = 0.001
        self._status: str = "off"
        if not self._source:
            return
        if self._source.lower() in ("rs", "realsense"):
            self._init_realsense()
        else:
            self._init_v4l2()

    def _init_realsense(self) -> None:
        try:
            import pyrealsense2 as rs
            pipe: Any = rs.pipeline()
            cfg: Any = rs.config()
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            profile: Any = pipe.start(cfg)
            sensor: Any = profile.get_device().first_depth_sensor()
            self._rs_depth_scale = float(sensor.get_depth_scale())
            self._rs_align = rs.align(rs.stream.color)
            self._rs_pipeline = pipe
            self._status = "realsense"
        except (ImportError, RuntimeError, OSError, AttributeError, ValueError) as exc:
            self._rs_pipeline = None
            self._status = f"rs_err:{type(exc).__name__}"

    def _init_v4l2(self) -> None:
        src: Any = int(self._source) if self._source.isdigit() else self._source
        try:
            cap: cv2.VideoCapture = cv2.VideoCapture(src)
            if not cap.isOpened():
                cap.release()
                self._status = f"cam_unopened:{self._source}"
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._height))
            self._cap = cap
            self._status = f"v4l2:{self._source}"
        except (cv2.error, OSError, ValueError) as exc:
            self._cap = None
            self._status = f"cam_err:{type(exc).__name__}"

    @property
    def active(self) -> bool:
        return self._cap is not None or self._rs_pipeline is not None

    @property
    def status(self) -> str:
        return self._status

    def read(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self._rs_pipeline is not None and self._rs_align is not None:
            try:
                frames: Any = self._rs_pipeline.poll_for_frames()
                if not frames:
                    return None, None
                aligned: Any = self._rs_align.process(frames)
                c_frame: Any = aligned.get_color_frame()
                d_frame: Any = aligned.get_depth_frame()
                if not c_frame:
                    return None, None
                rgb: np.ndarray = np.asanyarray(c_frame.get_data())
                if rgb.shape[1] != self._width or rgb.shape[0] != self._height:
                    rgb = cv2.resize(rgb, (self._width, self._height), interpolation=cv2.INTER_AREA)
                depth_m: Optional[np.ndarray] = None
                if d_frame:
                    raw_d: np.ndarray = np.asanyarray(d_frame.get_data(), dtype=np.float32) * self._rs_depth_scale
                    depth_m = cv2.resize(raw_d, (self._width, self._height), interpolation=cv2.INTER_NEAREST)
                return rgb, depth_m
            except (RuntimeError, OSError, ValueError, cv2.error):
                return None, None

        if self._cap is not None:
            try:
                ok, bgr = self._cap.read()
                if not ok or bgr is None:
                    return None, None
                if bgr.shape[1] != self._width or bgr.shape[0] != self._height:
                    bgr = cv2.resize(bgr, (self._width, self._height), interpolation=cv2.INTER_AREA)
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None
            except (cv2.error, OSError, ValueError):
                return None, None
        return None, None

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except (cv2.error, OSError):
                pass
            self._cap = None
        if self._rs_pipeline is not None:
            try:
                self._rs_pipeline.stop()
            except (RuntimeError, OSError):
                pass
            self._rs_pipeline = None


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
    mirror_arm_pending: bool = False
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
    size_xy_m: Tuple[float, float]
    angle_mors_deg: float
    ouverture_max_m: float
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
        sx, sy = entry["taille"]
        diam, h_cyl = entry["cylindre"]
        specs.append(
            TrayCaseSpec(
                case_id=cid,
                name=str(entry["nom"]),
                short_name=SHORT_CASE_NAMES.get(cid, str(entry["nom"])[:10]),
                centre_torse_xy=(float(xt), float(yt)),
                size_xy_m=(float(sx), float(sy)),
                angle_mors_deg=float(entry.get("angle_mors", 0.0)),
                ouverture_max_m=float(entry.get("ouverture_max", 0.08194)),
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
            DdsBridgeConfig(
                enabled=cfg.dds_enabled,
                mirror_real=cfg.mirror_real,
                domain_id=cfg.dds_domain,
                iface=cfg.dds_iface,
            ),
            name_to_case=name_map,
        )
        self._real_cam: _RealCameraReader = _RealCameraReader(cfg.real_cam_source, cfg.tile_w, cfg.tile_h)
        self._real_wrist_l: _RealCameraReader = _RealCameraReader(cfg.real_wrist_l_source, cfg.tile_w, cfg.tile_h)
        self._real_wrist_r: _RealCameraReader = _RealCameraReader(cfg.real_wrist_r_source, cfg.tile_w, cfg.tile_h)
        self._teleimager: TeleimagerBridge = TeleimagerBridge(
            TeleimagerConfig(
                host=cfg.teleimager_host,
                config_port=cfg.teleimager_port,
                tile_w=cfg.tile_w,
                tile_h=cfg.tile_h,
            )
        )
        self._voice: VoiceBridge = VoiceBridge(
            VoiceConfig(
                enabled=cfg.voice_enabled,
                mic_local=cfg.voice_mic,
                robot_mcast=cfg.voice_robot_mcast,
                wav_path=cfg.voice_wav_path,
                vosk_model_hint=cfg.vosk_model_hint,
                use_grammar=cfg.voice_grammar,
                tts_enabled=cfg.voice_tts,
                iface=cfg.dds_iface,
                domain_id=cfg.dds_domain,
            ),
            name_to_case=name_map,
        )
        self._cmd_q_l: np.ndarray = np.array(ARM_PRESETS[1][0], dtype=float)
        self._cmd_q_r: np.ndarray = np.array(ARM_PRESETS[1][1], dtype=float)
        self._cmd_grip_l: float = 0.041
        self._cmd_grip_r: float = 0.041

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
        angle_mors_deg: float = 0.0,
        single_seed: bool = False,
    ) -> np.ndarray:
        q_idx, d_idx, _, lo, hi = self._side_indices(side)
        site_id: int = self._site_ids[side]
        left_hover, right_hover, _ = ARM_PRESETS[1]
        q_posture: np.ndarray = np.array(right_hover if side == "right" else left_hover, dtype=float)
        q_sol, _, _, _ = solve_anti_twist_ik(
            model=self._model,
            base_data=self._data,
            site_id=site_id,
            side=side,
            q_idx=q_idx,
            d_idx=d_idx,
            lo=lo,
            hi=hi,
            target_world=target_world,
            fwd_des=fwd_des,
            q_seed=q_seed,
            q_posture=q_posture,
            angle_mors_deg=angle_mors_deg,
            single_seed=single_seed,
        )
        return q_sol

    def start_grasp_demo(self, ctrl_state: LiveControlState, case_id: int = 7) -> None:
        spec_map: Dict[int, TrayCaseSpec] = {s.case_id: s for s in self._tray_cases}
        case_spec: Optional[TrayCaseSpec] = spec_map.get(case_id)
        side: str = case_spec.side if case_spec is not None else ("left" if case_id in (3, 4, 6, 8, 9) else "right")
        sign_y: float = 1.0 if side == "right" else -1.0
        angle_mors_deg: float = case_spec.angle_mors_deg if case_spec is not None else 0.0
        if case_spec is not None:
            grip_targets: GripperTargets = compute_case_gripper_targets(
                case_size_xy_m=case_spec.size_xy_m,
                angle_mors_deg=case_spec.angle_mors_deg,
                case_max_opening_m=case_spec.ouverture_max_m,
                object_diam_m=case_spec.cyl_diam_m,
            )
        else:
            grip_targets = GripperTargets(0.082, 0.010, 0.041, 0.005, "pince")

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
            q_clear: np.ndarray = np.array([-0.25, -0.58 * sign_y, 0.0, -0.85, 0.0, 0.30, 0.0], dtype=float)
            fwd_down: np.ndarray = np.array([0.42, 0.10 * sign_y, -0.90], dtype=float)
            fwd_lift: np.ndarray = np.array([0.48, 0.12 * sign_y, -0.87], dtype=float)
            q_above: np.ndarray = self._solve_ik_unlocked(
                side,
                p0 + np.array([0.0, 0.0, 0.085]),
                fwd_down,
                q_clear,
                angle_mors_deg=angle_mors_deg,
            )
            q_grasp: np.ndarray = self._solve_ik_unlocked(
                side,
                p0 + np.array([0.0, 0.0, 0.015]),
                fwd_down,
                q_above,
                angle_mors_deg=angle_mors_deg,
                single_seed=True,
            )
            q_lift: np.ndarray = self._solve_ik_unlocked(
                side,
                p0 + np.array([0.03, -0.02 * sign_y, 0.105]),
                fwd_lift,
                q_grasp,
                angle_mors_deg=angle_mors_deg,
                single_seed=True,
            )
            left_hover, right_hover, _ = ARM_PRESETS[1]
            q_return: np.ndarray = np.array(right_hover if side == "right" else left_hover, dtype=float)

        print(
            f"[GRASP] case={case_id} side={side} pre_open={grip_targets.pre_open_m*1e3:.1f}mm "
            f"(q={grip_targets.q_pre_open:.4f}, lim={grip_targets.limit_reason}) "
            f"close={grip_targets.close_open_m*1e3:.1f}mm (q={grip_targets.q_close:.4f})",
            flush=True,
        )
        q_pre: float = grip_targets.q_pre_open
        q_cls: float = grip_targets.q_close
        ctrl_state.grasp_side = side
        ctrl_state.grasp_case_id = case_id
        ctrl_state.grasp_q_plan = [
            ("1:Clear", q_clear, q_pre, 22),
            ("2:Above", q_above, q_pre, 36),
            ("3:Descend", q_grasp, q_pre, 48),
            ("4:Close Dex1", q_grasp, q_cls, 30),
            ("5:Lift +20cm", q_lift, q_cls, 48),
            ("6:Hold Show", q_lift, q_cls, 30),
            ("7:Lower Back", q_grasp, q_cls, 36),
            ("8:Release", q_grasp, q_pre, 18),
            ("9:Retract", q_above, q_pre, 26),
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
        real_fb_ctrl: RealRobotFeedback = self._dds.read_real_feedback()
        if self._cfg.mirror_real and real_fb_ctrl.has_lowstate and not real_fb_ctrl.armed:
            q_l_tgt = np.asarray(real_fb_ctrl.q_left, dtype=float)
            q_r_tgt = np.asarray(real_fb_ctrl.q_right, dtype=float)
            ext_gl = float(np.clip(real_fb_ctrl.dex1_l_mm * 0.001, 0.0, 0.041))
            ext_gr = float(np.clip(real_fb_ctrl.dex1_r_mm * 0.001, 0.0, 0.041))
        elif ext_cmd is not None and not ctrl_state.grasp_active:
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
        self._cmd_q_l = q_l_tgt.copy()
        self._cmd_q_r = q_r_tgt.copy()
        self._cmd_grip_l = grip_l
        self._cmd_grip_r = grip_r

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

        q_des_last: np.ndarray = ctrl_state.grasp_q_start.copy()
        for s in range(n_sub):
            frac: float = float(s + 1) / float(n_sub)
            u: float = float(np.clip((1.0 - frac) * t0_u + frac * t1_u, 0.0, 1.0))
            q_des: np.ndarray = (1.0 - u) * ctrl_state.grasp_q_start + u * q_tgt
            q_des_last = q_des
            q_cur: np.ndarray = np.array([self._data.qpos[qi] for qi in q_idx], dtype=float)
            ctrl_state.grasp_q_int = np.clip(ctrl_state.grasp_q_int + 0.015 * (q_des - q_cur), -0.25, 0.25)
            for i, aid in enumerate(a_idx):
                kp: float = float(self._model.actuator_gainprm[aid, 0])
                bias_comp: float = float(self._data.qfrc_bias[d_idx[i]]) / max(kp, 1.0)
                self._data.ctrl[aid] = float(np.clip(q_des[i] + ctrl_state.grasp_q_int[i] + bias_comp, lo[i], hi[i]))
            self._data.ctrl[self._act[f"{side}_dex1_finger_1_pos"]] = grip_val
            self._data.ctrl[self._act[f"{side}_dex1_finger_2_pos"]] = grip_val
            mujoco.mj_step(self._model, self._data)

        if side == "left":
            self._cmd_q_l = q_des_last.copy()
            self._cmd_grip_l = float(grip_val)
        else:
            self._cmd_q_r = q_des_last.copy()
            self._cmd_grip_r = float(grip_val)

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

    def _process_voice_inputs(self, ctrl_state: LiveControlState) -> None:
        for raw_txt, src_topic in self._dds.pop_voice_messages():
            self._voice.submit_text(raw_txt, src_topic)

        cmds: List[VoiceCommand] = self._voice.pop_commands()
        fallback_case: Optional[int] = self._dds.pop_grasp_case_id()
        if not cmds and fallback_case is not None:
            self.start_grasp_demo(ctrl_state, fallback_case)
            return

        for cmd in cmds:
            if cmd.kind == "disarm":
                ctrl_state.grasp_active = False
                ctrl_state.grasp_stage = "voice_disarm"
                ctrl_state.v_lin = 0.0
                ctrl_state.v_ang = 0.0
                ctrl_state.mirror_arm_pending = False
                self._dds.set_mirror_armed(False)
            elif cmd.kind == "stop":
                ctrl_state.grasp_active = False
                ctrl_state.grasp_stage = "voice_stop"
                ctrl_state.v_lin = 0.0
                ctrl_state.v_ang = 0.0
            elif cmd.kind == "reset":
                self.reset(ctrl_state)
            elif cmd.kind == "gripper":
                ctrl_state.gripper_close = cmd.arg_str == "close"
            elif cmd.kind == "lift":
                ctrl_state.lift_each_m = float(np.clip(ctrl_state.lift_each_m + float(cmd.arg_str), 0.0, 0.21))
            elif cmd.kind == "preset" and cmd.case_id is not None:
                ctrl_state.grasp_active = False
                ctrl_state.arm_preset = cmd.case_id
            elif cmd.kind == "grasp" and cmd.case_id is not None:
                self.start_grasp_demo(ctrl_state, cmd.case_id)

    def step_and_capture(self, ctrl_state: LiveControlState) -> Tuple[np.ndarray, Dict[str, float]]:
        self._process_voice_inputs(ctrl_state)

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
            cmd_q_l: np.ndarray = self._cmd_q_l.copy()
            cmd_q_r: np.ndarray = self._cmd_q_r.copy()
            cmd_grip_l: float = float(self._cmd_grip_l)
            cmd_grip_r: float = float(self._cmd_grip_r)

        now_ts: float = time.monotonic()
        dt_tick: float = max(1e-3, now_ts - self._last_frame_ts)
        self._last_frame_ts = now_ts
        inst_fps: float = 1.0 / dt_tick
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else 0.85 * self._fps_ema + 0.15 * inst_fps

        if self._cfg.mirror_real:
            if ctrl_state.mirror_arm_pending:
                armed_ok, _ = self._dds.set_mirror_armed(True)
                if armed_ok:
                    ctrl_state.mirror_arm_pending = False
            self._dds.send_mirror_command(cmd_q_l, cmd_q_r, cmd_grip_l, cmd_grip_r, dt_tick)
        else:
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
        real_fb: RealRobotFeedback = self._dds.read_real_feedback()

        fovy_deg: float = float(self._model.cam_fovy[self._cam_ids["torso_stereo_left"]])
        fy: float = 0.5 * float(self._cfg.tile_h) / math.tan(0.5 * math.radians(fovy_deg))

        real_rgb, real_depth = self._real_cam.read()
        real_wl_rgb, real_wl_depth = self._real_wrist_l.read()
        real_wr_rgb, real_wr_depth = self._real_wrist_r.read()
        tm_frames: TeleimagerFrameSet = self._teleimager.read_frames()

        head_rgb_override: Optional[np.ndarray] = real_rgb if real_rgb is not None else tm_frames.head_rgb
        head_depth_override: Optional[np.ndarray] = real_depth if real_depth is not None else tm_frames.head_depth_m
        using_real_head: bool = head_rgb_override is not None
        det_rgb_in: np.ndarray = head_rgb_override if head_rgb_override is not None else rgb_torso_l
        det_depth_in: np.ndarray = head_depth_override if head_depth_override is not None else depth_torso
        has_real_stereo: bool = (real_rgb is None) and (tm_frames.head_rgb is not None) and (tm_frames.head_right_rgb is not None)
        stereo_r_in: np.ndarray = tm_frames.head_right_rgb if has_real_stereo and tm_frames.head_right_rgb is not None else rgb_torso_r
        use_sgbm_now: bool = (ctrl_state.use_sgbm_stereo and (not using_real_head or has_real_stereo)) or (
            has_real_stereo and head_depth_override is None
        )

        det_rgb, detected_cnt, vision_world = self._annotate_tray_rgb(
            det_rgb_in,
            det_depth_in,
            cam_pos,
            cam_rot,
            torso_pos,
            torso_rot,
            fy,
            use_sim_seeds=not using_real_head,
        )
        if vision_world and not using_real_head:
            self._last_vision_world.update(vision_world)

        stereo_heat, min_stereo_m = self._render_stereo_proximity_heatmap(
            det_rgb_in,
            stereo_r_in,
            det_depth_in,
            fy,
            use_sgbm_now,
        )

        wl_rgb_override: Optional[np.ndarray] = real_wl_rgb if real_wl_rgb is not None else tm_frames.wrist_l_rgb
        wl_depth_override: Optional[np.ndarray] = real_wl_depth if real_wl_depth is not None else tm_frames.wrist_l_depth_m
        using_real_wl: bool = wl_rgb_override is not None
        wl_rgb_in: np.ndarray = wl_rgb_override if wl_rgb_override is not None else rgb_wrist_l
        wl_depth_in: Optional[np.ndarray] = wl_depth_override if using_real_wl else depth_wrist_l

        wr_rgb_override: Optional[np.ndarray] = real_wr_rgb if real_wr_rgb is not None else tm_frames.wrist_r_rgb
        wr_depth_override: Optional[np.ndarray] = real_wr_depth if real_wr_depth is not None else tm_frames.wrist_r_depth_m
        using_real_wr: bool = wr_rgb_override is not None
        wr_rgb_in: np.ndarray = wr_rgb_override if wr_rgb_override is not None else rgb_wrist_r
        wr_depth_in: Optional[np.ndarray] = wr_depth_override if using_real_wr else depth_wrist_r

        wrist_l_hud, wrist_l_cm = self._annotate_wrist(wl_rgb_in, wl_depth_in, "Left Wrist Dex1", is_real=using_real_wl)
        wrist_r_hud, wrist_r_cm = self._annotate_wrist(wr_rgb_in, wr_depth_in, "Right Wrist Dex1", is_real=using_real_wr)
        lidar_hud, min_lidar_m, min_lidar_deg, agv_min_m, lidar_source = self._render_lidar_heatmap(
            ray_dists, ray_geoms, depth_agv, real_fb
        )

        cam_parts: List[str] = []
        if using_real_head:
            cam_parts.append("H")
        if using_real_wl:
            cam_parts.append("WL")
        if using_real_wr:
            cam_parts.append("WR")
        cam_source_tag: str = f"REAL({'+'.join(cam_parts)})" if cam_parts else "MUJOCO"

        vis_tag: str = "Team YOLO+ORB" if self._team_vision.yolo_active else "Team tracking.py"
        dds_stats: DdsSnapshotStats = self._dds.stats()
        voice_snap: VoiceSnapshot = self._voice.snapshot()
        self._dds.publish_vision_payload(
            {
                "backend": vis_tag,
                "yolo": self._team_vision.yolo_status,
                "yolo_raw": [{"cls": c, "conf": round(s, 3)} for c, s in self._team_vision.raw_yolo],
                "fps": round(self._fps_ema, 1),
                "mirror_real": self._cfg.mirror_real,
                "armed": real_fb.armed,
                "cam_source": cam_source_tag,
                "wrist_l_source": "real" if using_real_wl else "mujoco",
                "wrist_r_source": "real" if using_real_wr else "mujoco",
                "lidar_source": lidar_source,
                "lidar_min_m": round(min_lidar_m, 3),
                "lidar_min_deg": round(min_lidar_deg, 1),
                "grasp_stage": ctrl_state.grasp_stage,
                "voice": {
                    "vosk_ready": voice_snap.vosk_ready,
                    "model": voice_snap.model_label,
                    "last_transcript": voice_snap.last_transcript,
                    "last_action": voice_snap.last_action,
                    "cmd_count": voice_snap.cmd_count,
                },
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
        if using_real_head:
            det_hud: np.ndarray = self._label_tile(det_rgb, f"RealHead [{vis_tag}] | {detected_cnt}", (25, 65, 38))
        else:
            det_hud = self._label_tile(det_rgb, f"Torso [{vis_tag}] | {detected_cnt}/9")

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
            "sim_elb_l": float(q_l[3]),
            "sim_elb_r": float(q_r[3]),
            "fps": self._fps_ema,
            "dds_tx": float(dds_stats.tx_lowstate),
            "dds_tx_cmd": float(dds_stats.tx_arm_cmd),
            "dds_rx": float(dds_stats.rx_arm_cmd + dds_stats.rx_grasp_cmd),
            "dds_rx_ls": float(dds_stats.rx_lowstate),
            "dds_rx_ld": float(dds_stats.rx_lidar),
            "dds_armed": 1.0 if real_fb.armed else 0.0,
            "using_real_cam": 1.0 if (using_real_head or using_real_wl or using_real_wr) else 0.0,
            "using_real_wl": 1.0 if using_real_wl else 0.0,
            "using_real_wr": 1.0 if using_real_wr else 0.0,
            "using_real_lidar": 1.0 if lidar_source == "real" else 0.0,
            "voice_cmds": float(voice_snap.cmd_count),
            "vosk_ready": 1.0 if voice_snap.vosk_ready else 0.0,
        }
        panel: np.ndarray = self._render_telemetry_panel(
            ctrl_state, metrics, vis_tag, dds_stats, real_fb, lidar_source, cam_source_tag, voice_snap
        )
        grid: np.ndarray = np.hstack([cam_grid, panel])
        return grid, metrics

    def _render_telemetry_panel(
        self,
        ctrl_state: LiveControlState,
        metrics: Dict[str, float],
        vis_tag: str,
        dds_stats: DdsSnapshotStats,
        real_fb: RealRobotFeedback,
        lidar_source: str,
        cam_source_tag: str,
        voice_snap: VoiceSnapshot,
    ) -> np.ndarray:
        panel_h: int = self._cfg.tile_h * 2
        panel_w: int = self._cfg.panel_w
        bgr: np.ndarray = np.full((panel_h, panel_w, 3), (32, 22, 16), dtype=np.uint8)
        hdr_bg: Tuple[int, int, int] = (28, 30, 120) if real_fb.armed else (48, 32, 20)
        cv2.rectangle(bgr, (0, 0), (panel_w, 24), hdr_bg, -1)
        hdr_tag: str = "REAL ARMED" if real_fb.armed else "MIRROR" if dds_stats.mirror_real else "FEEDBACK"
        cv2.putText(
            bgr,
            f"{hdr_tag} TEMPS REEL | {metrics['fps']:4.1f} FPS",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 242, 225),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(bgr, f"Vision: {vis_tag} (ESME)", (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 240, 140), 1, cv2.LINE_AA)
        yolo_txt: str = f"YOLO26: {self._team_vision.yolo_status}"
        if self._team_vision.yolo_active:
            raw_y: List[Tuple[str, float]] = self._team_vision.raw_yolo
            raw_lbl: str = ", ".join(f"{c}:{s:.2f}" for c, s in raw_y[:2]) if raw_y else "0 classe COCO tray"
            yolo_txt = f"YOLO26 [{self._team_vision.yolo_status}]: {raw_lbl}"
        cv2.putText(bgr, yolo_txt[:46], (8, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (90, 220, 255), 1, cv2.LINE_AA)

        if dds_stats.connected:
            if dds_stats.mirror_real:
                dds_txt: str = f"DDS REAL [{dds_stats.iface} D{dds_stats.domain_id}] RX:{dds_stats.rx_lowstate} TX:{dds_stats.tx_arm_cmd}"
                dds_col: Tuple[int, int, int] = (100, 235, 130) if real_fb.has_lowstate else (70, 175, 255)
            else:
                ext_lbl: str = " [EXT]" if dds_stats.ext_arm_active else ""
                dds_txt = f"CycloneDDS [{dds_stats.iface} D{dds_stats.domain_id}] TX:{dds_stats.tx_lowstate} RX:{dds_stats.rx_arm_cmd}{ext_lbl}"
                dds_col = (110, 255, 160) if dds_stats.ext_arm_active else (140, 220, 255)
        else:
            dds_txt = f"CycloneDDS OFF ({dds_stats.last_error[:24]})"
            dds_col = (120, 130, 245)
        cv2.putText(bgr, dds_txt[:48], (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.33, dds_col, 1, cv2.LINE_AA)

        act_color: Tuple[int, int, int] = (80, 175, 255) if ctrl_state.grasp_active else (210, 210, 210)
        act_str: str = (
            f"SAISIE #{ctrl_state.grasp_case_id} ({ctrl_state.grasp_side.upper()}) -> {ctrl_state.grasp_stage}"
            if ctrl_state.grasp_active
            else f"ACTION : {ARM_PRESETS[ctrl_state.arm_preset][2]}"
        )
        cv2.putText(bgr, act_str[:46], (8, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.35, act_color, 1, cv2.LINE_AA)

        gl_mm: float = metrics["grip_l_mm"]
        gr_mm: float = metrics["grip_r_mm"]
        dz_cm: float = metrics["obj_dz_cm"]
        wl_cm: float = metrics["wrist_l_cm"]
        wr_cm: float = metrics["wrist_r_cm"]
        grip_lbl: str = "HOLD" if (ctrl_state.gripper_close or (ctrl_state.grasp_active and ctrl_state.grasp_stage in ("4:Close Dex1", "5:Lift +20cm", "6:Hold Show", "7:Lower Back"))) else "OPEN"
        cv2.putText(
            bgr,
            f"Dex1 {grip_lbl} ({gl_mm:4.1f}/{gr_mm:4.1f}mm) dZ:{dz_cm:+5.1f}cm",
            (8, 101),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (110, 235, 255) if grip_lbl == "HOLD" else (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        valid_wrist: List[float] = [v for v in (wl_cm, wr_cm) if v >= 0.0]
        wr_col: Tuple[int, int, int] = (70, 100, 255) if (valid_wrist and min(valid_wrist) < 22.0) else (200, 220, 230)
        wl_str: str = f"{wl_cm:5.1f}" if wl_cm >= 0.0 else " RGB "
        wr_str: str = f"{wr_cm:5.1f}" if wr_cm >= 0.0 else " RGB "
        cv2.putText(
            bgr,
            f"Poignet L/R: {wl_str} / {wr_str} cm | AGV:{metrics['agv_min_m']:.2f}m",
            (8, 117),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            wr_col,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr,
            f"LiDAR Min [{lidar_source}]: {metrics['min_lidar_m']:.2f}m ({metrics['min_lidar_deg']:+.0f}deg)",
            (8, 133),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (255, 200, 110),
            1,
            cv2.LINE_AA,
        )
        cv2.line(bgr, (6, 141), (panel_w - 6, 141), (75, 65, 55), 1)
        cv2.putText(bgr, "ID", (6, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "OBJET", (28, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "SRC", (112, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "ANG", (158, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 195, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, "TORSE X,Y,Z (cm)", (198, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 195, 210), 1, cv2.LINE_AA)

        rows_by_id: Dict[int, TrackedTelemetry] = {t.case_id: t for t in self._team_vision.telemetry}
        y0: int = 175
        for idx, spec in enumerate(self._tray_cases):
            row_y: int = y0 + idx * 24
            t: Optional[TrackedTelemetry] = rows_by_id.get(spec.case_id)
            is_tgt: bool = ctrl_state.grasp_active and ctrl_state.grasp_case_id == spec.case_id
            if is_tgt:
                cv2.rectangle(bgr, (4, row_y - 12), (panel_w - 4, row_y + 9), (36, 62, 95), -1)
            mark: str = ">" if is_tgt else ""
            if t is None:
                col: Tuple[int, int, int] = (140, 140, 145)
                src_s: str = "--"
                ang_s: str = "--"
                xyz_s: str = "(real/attente)" if cam_source_tag != "MUJOCO" else "(attente)"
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
            cv2.putText(bgr, f"{mark}{spec.case_id}", (6, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, spec.short_name[:10], (28, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, src_s, (112, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, ang_s, (158, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
            cv2.putText(bgr, xyz_s, (198, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)

        cv2.line(bgr, (6, 381), (panel_w - 6, 381), (75, 65, 55), 1)
        cam_tag: str = cam_source_tag
        ld_tag: str = real_fb.lidar_topic.split("/")[-1] if real_fb.has_real_lidar else "sim_ray"
        if self._cfg.mirror_real:
            if real_fb.has_lowstate:
                arm_lbl: str = f"ARMED w={real_fb.arm_weight:.2f}" if real_fb.armed else "DISARMED"
                st_col: Tuple[int, int, int] = (90, 240, 120) if real_fb.armed else (70, 200, 255)
                cv2.putText(
                    bgr,
                    f"REAL {arm_lbl} | age:{real_fb.state_age_s:.2f}s | FLT:{real_fb.fault_count}",
                    (8, 396),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    st_col,
                    1,
                    cv2.LINE_AA,
                )
                r_deg, p_deg, y_deg = real_fb.imu_rpy_deg
                cv2.putText(
                    bgr,
                    f"Real Elb:{real_fb.q_left[3]:+.2f}/{real_fb.q_right[3]:+.2f} IMU:{r_deg:+.0f}/{p_deg:+.0f}/{y_deg:+.0f}",
                    (8, 411),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.33,
                    (225, 235, 245),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    bgr,
                    f"Real Dex1:{real_fb.dex1_l_mm:.0f}/{real_fb.dex1_r_mm:.0f}mm | SimElb:{metrics['sim_elb_l']:+.2f}/{metrics['sim_elb_r']:+.2f}",
                    (8, 426),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (195, 215, 230),
                    1,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    bgr,
                    f"ATTENTE rt/lowstate sur {dds_stats.iface} (RX:{dds_stats.rx_lowstate})",
                    (8, 396),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.33,
                    (80, 110, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    bgr,
                    f"Sim Elb L/R:{metrics['sim_elb_l']:+.2f}/{metrics['sim_elb_r']:+.2f} | Dex1:{gl_mm:.0f}/{gr_mm:.0f}mm",
                    (8, 411),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.33,
                    (190, 200, 215),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    bgr,
                    "Branchez RJ45 + activez Arm SDK sur G1-D",
                    (8, 426),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (150, 175, 210),
                    1,
                    cv2.LINE_AA,
                )
            cv2.putText(
                bgr,
                f"Cam:{cam_tag} | LiDAR:{ld_tag} ({dds_stats.rx_lidar}) | TX:{dds_stats.tx_arm_cmd}",
                (8, 441),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (140, 225, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                bgr,
                f"Mode SIM2SIM [rt/lowstate TX:{dds_stats.tx_lowstate}]",
                (8, 396),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (160, 215, 240),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                bgr,
                f"Sim Elb L/R:{metrics['sim_elb_l']:+.2f}/{metrics['sim_elb_r']:+.2f} | RX cmd:{dds_stats.rx_arm_cmd}",
                (8, 413),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (195, 215, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                bgr,
                f"Cam:{cam_tag} | LiDAR:{ld_tag} | (--mirror-real pour reel)",
                (8, 430),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (145, 170, 195),
                1,
                cv2.LINE_AA,
            )

        if voice_snap.last_transcript:
            v_col: Tuple[int, int, int] = (95, 240, 140) if voice_snap.last_action else (90, 200, 255)
            v_txt: str = f"Voix: '{voice_snap.last_transcript[:17]}' -> {voice_snap.last_action or '?'}"
        elif voice_snap.vosk_ready:
            v_col = (110, 220, 255)
            src_mode: str = "mic+mcast" if (voice_snap.mic_active and voice_snap.mcast_active) else "mic" if voice_snap.mic_active else "mcast" if voice_snap.mcast_active else "dds/wav"
            v_txt = f"Vosk FR [{voice_snap.model_label[:16]}] ({src_mode})"
        else:
            v_col = (145, 165, 185)
            v_txt = "Voix DDS [rt/audio_msg + grasp_cmd] (--voice)"
        cv2.putText(bgr, v_txt[:48], (8, 457), cv2.FONT_HERSHEY_SIMPLEX, 0.32, v_col, 1, cv2.LINE_AA)

        cv2.putText(
            bgr,
            "[P/T/O]=Grasp [K]=Arm [M]=SGBM [V]=MP4 [G]=Dex1 [X]=Reset",
            (6, panel_h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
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
        use_sim_seeds: bool = True,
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

        if use_sim_seeds and not self._team_vision.initialized:
            seeds: Dict[int, Tuple[Tuple[int, int, int, int], str]] = self._seed_rects_from_plateau_json(
                cam_pos, cam_rot, torso_pos, torso_rot, fy
            )
            self._team_vision.register_from_seeds(bgr, seeds)
        elif not use_sim_seeds and self._team_vision.initialized:
            self._team_vision.reset_references()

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

    def _annotate_wrist(
        self,
        rgb: np.ndarray,
        depth_m: Optional[np.ndarray],
        title: str,
        is_real: bool = False,
    ) -> Tuple[np.ndarray, float]:
        h, w = rgb.shape[:2]
        cy: int = h // 2
        cx: int = w // 2
        if depth_m is not None:
            patch: np.ndarray = depth_m[cy - 10:cy + 10, cx - 10:cx + 10]
            valid_p: np.ndarray = patch[patch > 0.02]
            dist_cm: float = float(np.median(valid_p) * 100.0) if valid_p.size > 0 else 99.9
            inv_prox: np.ndarray = np.clip((0.70 - np.clip(depth_m, 0.06, 0.70)) / 0.64, 0.0, 1.0)
            heat_bgr: np.ndarray = cv2.applyColorMap((inv_prox * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
            heat_rgb: np.ndarray = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            blend: np.ndarray = cv2.addWeighted(rgb, 0.76, heat_rgb, 0.24, 0.0)
            hdr: str = f"{'REAL ' if is_real else ''}{title} | Cible={dist_cm:.1f}cm"
            badge_col: Tuple[int, int, int] = (170, 35, 35) if dist_cm < 18.0 else (25, 65, 38) if is_real else (20, 26, 36)
        else:
            dist_cm = -1.0
            blend = rgb.copy()
            hdr = f"REAL {title} | LIVE RGB"
            badge_col = (25, 65, 38)

        cv2.circle(blend, (cx, cy), 14, (80, 255, 130), 1)
        cv2.line(blend, (cx - 18, cy), (cx + 18, cy), (80, 255, 130), 1)
        cv2.line(blend, (cx, cy - 18), (cx, cy + 18), (80, 255, 130), 1)
        return self._label_tile(blend, hdr, badge_col), dist_cm

    def _render_lidar_heatmap(
        self,
        ray_dists: np.ndarray,
        ray_geoms: np.ndarray,
        depth_agv: np.ndarray,
        real_fb: Optional[RealRobotFeedback] = None,
    ) -> Tuple[np.ndarray, float, float, float, str]:
        w: int = self._cfg.tile_w
        h: int = self._cfg.tile_h
        canvas: np.ndarray = np.full((h, w, 3), (14, 18, 26), dtype=np.uint8)
        cx: int = w // 2
        cy: int = h // 2 + 12
        max_r: float = self._cfg.lidar_max_range_m
        scale: float = float(min(w, h) * 0.42) / max_r

        agv_valid: np.ndarray = depth_agv[(depth_agv > 0.25) & (depth_agv < 3.0)]
        agv_min_m: float = float(np.percentile(agv_valid, 2)) if agv_valid.size > 0 else 3.0

        use_real_pts: bool = (
            self._cfg.mirror_real
            and real_fb is not None
            and real_fb.has_real_lidar
            and real_fb.lidar_pts_xy.shape[0] > 0
        )
        heat_polar: np.ndarray = np.zeros((h, w), dtype=np.float32)

        if use_real_pts and real_fb is not None:
            pts: np.ndarray = real_fb.lidar_pts_xy
            radii: np.ndarray = np.hypot(pts[:, 0], pts[:, 1])
            keep: np.ndarray = (radii >= 0.22) & (radii <= max_r - 0.05)
            pts_k: np.ndarray = pts[keep]
            rad_k: np.ndarray = radii[keep]
            dot_pts: List[Tuple[int, int]] = []
            step: int = max(1, pts_k.shape[0] // 600)
            for idx in range(0, pts_k.shape[0], step):
                x_m: float = float(pts_k[idx, 0])
                y_m: float = float(pts_k[idx, 1])
                d_m: float = float(rad_k[idx])
                px: int = int(round(cx - y_m * scale))
                py: int = int(round(cy - x_m * scale))
                if 0 <= px < w and 0 <= py < h:
                    intensity: float = float(np.clip((max_r - d_m) / (max_r - 0.22), 0.15, 1.0))
                    cv2.circle(heat_polar, (px, py), 5, intensity, -1)
                    dot_pts.append((px, py))
            if rad_k.size > 0:
                min_i: int = int(np.argmin(rad_k))
                min_lidar_m: float = float(rad_k[min_i])
                min_az_deg: float = float(math.degrees(math.atan2(float(pts_k[min_i, 1]), float(pts_k[min_i, 0]))))
            else:
                min_lidar_m = max_r
                min_az_deg = 0.0
            lidar_src: str = "real"
        else:
            n_az: int = self._cfg.lidar_n_az
            is_env: np.ndarray = np.isin(ray_geoms, list(self._env_geom_ids)) if self._env_geom_ids else (ray_geoms >= 0)
            valid_mask: np.ndarray = is_env & (ray_dists > 0.28)
            dists_2d: np.ndarray = np.where(valid_mask, ray_dists, max_r).reshape(-1, n_az)
            min_per_az: np.ndarray = np.min(dists_2d, axis=0)
            az_vals: np.ndarray = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
            dot_pts = []
            for i in range(n_az):
                d_m = float(min_per_az[i])
                if d_m >= max_r - 0.05:
                    continue
                ang: float = float(az_vals[i])
                px = int(round(cx - d_m * math.sin(ang) * scale))
                py = int(round(cy - d_m * math.cos(ang) * scale))
                intensity = float(np.clip((max_r - d_m) / (max_r - 0.25), 0.15, 1.0))
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(heat_polar, (px, py), 6, intensity, -1)
                    dot_pts.append((px, py))
            min_idx: int = int(np.argmin(min_per_az))
            min_lidar_m = float(min_per_az[min_idx])
            min_az_deg = float(math.degrees((az_vals[min_idx] + math.pi) % (2.0 * math.pi) - math.pi))
            lidar_src = "sim"

        heat_blur: np.ndarray = cv2.GaussianBlur(heat_polar, (15, 15), 4.0)
        heat_norm: np.ndarray = np.clip(heat_blur * 255.0, 0.0, 255.0).astype(np.uint8)
        heat_rgb: np.ndarray = cv2.cvtColor(cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        canvas = np.where((heat_norm > 12)[:, :, None], heat_rgb, canvas)

        for ring_m in (0.5, 1.0, 2.0, 3.0):
            rr: int = int(round(ring_m * scale))
            cv2.circle(canvas, (cx, cy), rr, (55, 68, 86), 1)
            cv2.putText(canvas, f"{ring_m:.1f}m", (cx + 3, max(26, cy - rr + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 150, 175), 1)

        for px, py in dot_pts:
            cv2.circle(canvas, (px, py), 2, (255, 255, 255), -1)

        cv2.circle(canvas, (cx, cy), 6, (80, 220, 255), -1)
        cv2.arrowedLine(canvas, (cx, cy), (cx, cy - 18), (80, 220, 255), 2, tipLength=0.35)

        badge_col: Tuple[int, int, int] = (
            (170, 35, 35)
            if min_lidar_m < 0.60
            else (22, 72, 42)
            if lidar_src == "real"
            else (20, 26, 36)
        )
        if lidar_src == "real" and real_fb is not None:
            topic_tag: str = real_fb.lidar_topic.split("/")[-1]
            title: str = f"LiDAR REAL [{topic_tag}] | Min={min_lidar_m:.2f}m"
            foot: str = f"Pts={real_fb.lidar_pts_xy.shape[0]} age={real_fb.lidar_age_s:.2f}s | AGV={agv_min_m:.2f}m"
        else:
            title = f"LiDAR 360 Heat | Min={min_lidar_m:.2f}m ({min_az_deg:+.0f}deg)"
            foot = (
                f"Sim Radar (attente LiDAR reel) | {agv_min_m:.2f}m"
                if self._cfg.mirror_real
                else f"AGV Depth Min: {agv_min_m:.2f}m"
            )
        out: np.ndarray = self._label_tile(canvas, title, badge_col)
        cv2.putText(out, foot[:44], (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (210, 235, 255), 1, cv2.LINE_AA)
        return out, min_lidar_m, min_az_deg, agv_min_m, lidar_src

    def close(self) -> None:
        self._voice.close()
        self._teleimager.close()
        self._real_wrist_l.close()
        self._real_wrist_r.close()
        self._real_cam.close()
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
    state: LiveControlState = LiveControlState(mirror_arm_pending=cfg.arm_on_start)
    writer: Optional[cv2.VideoWriter] = None
    try:
        sim.reset(state)
        if cfg.mirror_real:
            for _ in range(25):
                sim.step_and_capture(state)
                if not state.mirror_arm_pending:
                    break
                time.sleep(0.025)

        grid0, m0 = sim.step_and_capture(state)
        for _ in range(15):
            grid0, m0 = sim.step_and_capture(state)
        z_start: float = m0["obj_z_m"]
        real_lidar_seen: bool = bool(m0.get("using_real_lidar", 0.0))
        real_wl_seen: bool = bool(m0.get("using_real_wl", 0.0))
        real_wr_seen: bool = bool(m0.get("using_real_wr", 0.0))
        h, w, _ = grid0.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 24.0, (w, h))

        sim.start_grasp_demo(state, case_id=case_id)
        max_z: float = z_start
        stage_snaps: Dict[str, np.ndarray] = {}
        while state.grasp_active:
            grid, metrics = sim.step_and_capture(state)
            max_z = max(max_z, metrics["obj_z_m"])
            real_lidar_seen = real_lidar_seen or bool(metrics.get("using_real_lidar", 0.0))
            real_wl_seen = real_wl_seen or bool(metrics.get("using_real_wl", 0.0))
            real_wr_seen = real_wr_seen or bool(metrics.get("using_real_wr", 0.0))
            writer.write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            if state.grasp_stage in ("2:Above", "4:Close Dex1", "5:Lift +20cm", "8:Release"):
                stage_snaps[state.grasp_stage] = grid.copy()
            if cfg.mirror_real:
                time.sleep(0.015)

        frames: List[np.ndarray] = [
            stage_snaps.get(k, grid0) for k in ("2:Above", "4:Close Dex1", "5:Lift +20cm", "8:Release")
        ]
        mosaic: np.ndarray = np.vstack([np.hstack([frames[0], frames[1]]), np.hstack([frames[2], frames[3]])])
        cv2.imwrite(str(seq_png_path), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))
        delta_cm: float = (max_z - z_start) * 100.0
        dds_st: DdsSnapshotStats = sim._dds.stats()
        print(
            f"GRASP_VIDEO_OK case={case_id} lift_delta_cm={delta_cm:+.1f} "
            f"vision={sim._team_vision.backend_label} mirror_real={cfg.mirror_real} "
            f"dds_tx={dds_st.tx_lowstate} dds_tx_cmd={dds_st.tx_arm_cmd} "
            f"rx_ls={dds_st.rx_lowstate} rx_ld={dds_st.rx_lidar} "
            f"armed={dds_st.armed} real_lidar={real_lidar_seen} "
            f"real_wl={real_wl_seen} real_wr={real_wr_seen} "
            f"mp4={mp4_path} sequence_png={seq_png_path}"
        )
        return 0 if delta_cm >= 12.0 else 2
    finally:
        if writer is not None:
            writer.release()
        sim.close()


def run_snapshot(xml_path: pathlib.Path, out_path: pathlib.Path, cfg: LiveSensorConfig) -> int:
    sim: G1DLiveSensors = G1DLiveSensors(xml_path, cfg)
    state: LiveControlState = LiveControlState(mirror_arm_pending=cfg.arm_on_start)
    try:
        sim.reset(state)
        if cfg.teleimager_host:
            time.sleep(0.45)
        if cfg.voice_wav_path:
            time.sleep(0.85)
        grid, metrics = sim.step_and_capture(state)
        cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        dds_st: DdsSnapshotStats = sim._dds.stats()
        v_st: VoiceSnapshot = sim._voice.snapshot()
        print(
            f"LIVE_SENSORS_SNAPSHOT_OK vision={sim._team_vision.backend_label} detected={int(metrics['detected'])}/9 "
            f"dds={'ON' if dds_st.connected else 'OFF'} mirror={cfg.mirror_real} tx={dds_st.tx_lowstate} "
            f"rx_ls={dds_st.rx_lowstate} rx_ld={dds_st.rx_lidar} real_cam={bool(metrics['using_real_cam'])} "
            f"real_wl={bool(metrics['using_real_wl'])} real_wr={bool(metrics['using_real_wr'])} "
            f"vosk={v_st.vosk_ready} voice_cmds={v_st.cmd_count} "
            f"min_stereo={metrics['min_stereo_m']:.2f}m min_lidar={metrics['min_lidar_m']:.2f}m "
            f"agv_min={metrics['agv_min_m']:.2f}m out={out_path}"
        )
        return 0
    finally:
        sim.close()


def run_live_gui(xml_path: pathlib.Path, mp4_path: pathlib.Path, cfg: LiveSensorConfig) -> int:
    sim: G1DLiveSensors = G1DLiveSensors(xml_path, cfg)
    state: LiveControlState = LiveControlState(mirror_arm_pending=cfg.arm_on_start)
    sim.reset(state)

    root: tk.Tk = tk.Tk()
    mode_title: str = "SIM -> REAL MIRROR" if cfg.mirror_real else "SIM2SIM"
    root.title(f"T.A.R.S.-Med G1-D ({mode_title}) — ESME visual-recognition + CycloneDDS + Dex1")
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
    arm_msg_ref: List[str] = [""]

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

    def toggle_arm_real() -> None:
        if not cfg.mirror_real:
            arm_msg_ref[0] = "Lancez avec --mirror-real pour armer le G1-D"
            return
        if sim._dds.stats().armed:
            _, msg = sim._dds.set_mirror_armed(False)
            state.mirror_arm_pending = False
            arm_msg_ref[0] = msg
        else:
            _, msg = sim._dds.set_mirror_armed(True)
            arm_msg_ref[0] = msg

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

    arm_btn: Optional[tk.Button] = None
    if cfg.mirror_real:
        arm_btn = tk.Button(
            bar2,
            text="ARM REAL (K)",
            command=toggle_arm_real,
            bg="#6b4c14",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=7,
            pady=3,
        )
        arm_btn.pack(side=tk.LEFT, padx=4)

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
        elif k == "k":
            toggle_arm_real()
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
            armed_now: bool = bool(metrics.get("dds_armed", 0.0))
            if arm_btn is not None:
                arm_btn.configure(
                    text="DISARM REAL (K)" if armed_now else "ARM REAL (K)",
                    bg="#b02020" if armed_now else "#6b4c14",
                )
            if cfg.mirror_real:
                dds_lbl: str = (
                    f"MIRROR:{'ARMED' if armed_now else 'DISARMED'} RXls:{int(metrics['dds_rx_ls'])} "
                    f"TXcmd:{int(metrics['dds_tx_cmd'])} RXld:{int(metrics['dds_rx_ld'])}"
                )
            else:
                dds_lbl = f"DDS TX:{int(metrics['dds_tx'])} RX:{int(metrics['dds_rx'])}"
            extra_msg: str = f" | {arm_msg_ref[0]}" if arm_msg_ref[0] else ""
            status_var.set(
                f"[{rec_lbl} | {vis_lbl} | {dds_lbl}] "
                f"Det={int(metrics['detected'])} | {mode_lbl}={metrics['min_stereo_m']:.2f}m | "
                f"LiDAR={metrics['min_lidar_m']:.2f}m | Grasp={state.grasp_stage}{extra_msg}"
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
    dds_domain: int = int(_parse_arg("--domain", "1"))
    mirror_real: bool = "--mirror-real" in sys.argv
    arm_now: bool = ("--arm-now" in sys.argv) and mirror_real
    real_cam_source: str = _parse_arg("--real-cam", "")
    real_wrist_l_source: str = _parse_arg("--real-wrist-l", "")
    real_wrist_r_source: str = _parse_arg("--real-wrist-r", "")
    teleimager_host: str = _parse_arg("--teleimager-host", "")
    teleimager_port: int = int(_parse_arg("--teleimager-port", "60000"))
    voice_enabled: bool = "--voice" in sys.argv
    voice_mic: bool = "--voice-mic" in sys.argv
    voice_robot: bool = ("--voice-robot" in sys.argv) or (voice_enabled and mirror_real)
    voice_wav_path: str = _parse_arg("--voice-wav", "")
    vosk_model_hint: Optional[str] = _parse_arg("--vosk-model", "") or None
    voice_grammar: bool = "--voice-grammar" in sys.argv
    voice_tts: bool = "--voice-tts" in sys.argv
    enable_yolo: Optional[bool] = True if "--yolo" in sys.argv else False if "--no-yolo" in sys.argv else None

    if mirror_real and dds_iface != "lo" and "--yes" not in sys.argv and "--snapshot" not in sys.argv:
        print(
            f"[SAFETY] --mirror-real sur interface physique '{dds_iface}' (domain {dds_domain}). "
            f"Le robot demarre DESARME (weight=0.0, vitesses bras clamp 0.7 rad/s). "
            f"Tapez OUI pour ouvrir le bridge DDS reel : ",
            end="",
            flush=True,
        )
        ans: str = input().strip().lower()
        if ans not in ("oui", "yes", "o", "y"):
            print("Annule par l'utilisateur.")
            return 1

    cfg: LiveSensorConfig = LiveSensorConfig(
        vision_repo=vision_repo,
        enable_yolo=enable_yolo,
        dds_enabled="--no-dds" not in sys.argv,
        dds_domain=dds_domain,
        dds_iface=dds_iface,
        mirror_real=mirror_real,
        arm_on_start=arm_now,
        real_cam_source=real_cam_source,
        real_wrist_l_source=real_wrist_l_source,
        real_wrist_r_source=real_wrist_r_source,
        teleimager_host=teleimager_host,
        teleimager_port=teleimager_port,
        voice_enabled=voice_enabled,
        voice_mic=voice_mic,
        voice_robot_mcast=voice_robot,
        voice_wav_path=voice_wav_path,
        vosk_model_hint=vosk_model_hint,
        voice_grammar=voice_grammar,
        voice_tts=voice_tts,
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

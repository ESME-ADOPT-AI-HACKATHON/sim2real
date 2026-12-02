from dataclasses import dataclass
import math
import pathlib
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple
import cv2
import matplotlib
if "--plot" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np


@dataclass(frozen=True)
class VisionConfig:
    width: int = 640
    height: int = 480
    stereo_baseline_m: float = 0.055
    settle_steps: int = 400
    min_contour_px: int = 60
    dt_sim: float = 0.002


@dataclass(frozen=True)
class InstrumentTarget:
    case_id: int
    name: str
    hsv_ranges: Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...]
    use_white_rule: bool = False


TARGET_CATALOG: Tuple[InstrumentTarget, ...] = (
    InstrumentTarget(1, "seringue", (((86, 120, 90), (102, 255, 255)),)),
    InstrumentTarget(2, "gaz", (), use_white_rule=True),
    InstrumentTarget(3, "gants", (((106, 130, 80), (123, 255, 255)),)),
    InstrumentTarget(4, "pansement_comp", (((0, 130, 80), (6, 255, 255)), ((174, 130, 80), (179, 255, 255)))),
    InstrumentTarget(5, "pansement_thor", (((50, 110, 70), (80, 255, 255)),)),
    InstrumentTarget(6, "aiguille_decomp", (((10, 140, 100), (22, 255, 255)),)),
    InstrumentTarget(7, "pince_stylo", (((24, 130, 100), (36, 255, 255)),)),
    InstrumentTarget(8, "rouleau", (((126, 100, 70), (146, 255, 255)),)),
    InstrumentTarget(9, "ciseaux", (((155, 110, 80), (172, 255, 255)),)),
)


class G1DVisionHarness:
    def __init__(self, xml_path: pathlib.Path, cfg: VisionConfig) -> None:
        self._model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(xml_path))
        self._cfg: VisionConfig = cfg
        self._lock: threading.Lock = threading.Lock()
        self._torso_id: int = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._act: Dict[str, int] = {
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self._model.nu)
        }
        self._cam_ids: Dict[str, int] = {
            name: mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            for name in (
                "torso_stereo_left",
                "torso_stereo_right",
                "left_wrist_cam",
                "right_wrist_cam",
                "agv_depth_cam",
            )
        }
        self._inst_bodies: Dict[int, int] = {}
        for bid in range(self._model.nbody):
            bname: str = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname.startswith("inst_"):
                cid: int = int(bname.split("_")[1])
                self._inst_bodies[cid] = bid

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    def acquire_lock(self) -> threading.Lock:
        return self._lock

    def apply_tray_view_posture_unlocked(self, data: mujoco.MjData, phase_rad: float = 0.0) -> None:
        s: float = 0.06 * math.sin(phase_rad)
        data.ctrl[self._act["Left_Wheel_vel"]] = 0.0
        data.ctrl[self._act["Right_Wheel_vel"]] = 0.0
        data.ctrl[self._act["LZ_mt_pos"]] = 0.05
        data.ctrl[self._act["LZ_it_pos"]] = 0.05
        data.ctrl[self._act["Yaw_pos"]] = 0.0
        data.ctrl[self._act["torso_pos"]] = 0.0

        left_arm: Tuple[float, ...] = (0.15 + s, 0.42, -0.20, -0.85, 0.0, 1.25, -0.20)
        right_arm: Tuple[float, ...] = (0.15 - s, -0.42, 0.20, -0.85, 0.0, 1.25, 0.20)
        suffixes: Tuple[str, ...] = (
            "shoulder_pitch_joint_pos",
            "shoulder_roll_joint_pos",
            "shoulder_yaw_joint_pos",
            "elbow_joint_pos",
            "wrist_roll_joint_pos",
            "wrist_pitch_joint_pos",
            "wrist_yaw_joint_pos",
        )
        for idx, suf in enumerate(suffixes):
            data.ctrl[self._act[f"left_{suf}"]] = left_arm[idx]
            data.ctrl[self._act[f"right_{suf}"]] = right_arm[idx]

        for act_name in (
            "left_dex1_finger_1_pos",
            "left_dex1_finger_2_pos",
            "right_dex1_finger_1_pos",
            "right_dex1_finger_2_pos",
        ):
            data.ctrl[self._act[act_name]] = 0.041

    def render_all_cameras_unlocked(
        self,
        data: mujoco.MjData,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        renderer: mujoco.Renderer = mujoco.Renderer(
            self._model,
            height=self._cfg.height,
            width=self._cfg.width,
        )
        try:
            rgb_frames: Dict[str, np.ndarray] = {}
            for cname in self._cam_ids:
                renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=cname)
                rgb_frames[cname] = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera="torso_stereo_left")
            depth_m: np.ndarray = renderer.render().copy()
            cam_pos: np.ndarray = data.cam_xpos[self._cam_ids["torso_stereo_left"]].copy()
            cam_rot: np.ndarray = data.cam_xmat[self._cam_ids["torso_stereo_left"]].reshape(3, 3).copy()
            return rgb_frames, depth_m, np.vstack([cam_pos, cam_rot])
        finally:
            renderer.close()

    def focal_px(self, cam_name: str) -> float:
        cid: int = self._cam_ids[cam_name]
        fovy_deg: float = float(self._model.cam_fovy[cid])
        return 0.5 * float(self._cfg.height) / math.tan(0.5 * math.radians(fovy_deg))

    def detect_instruments(
        self,
        rgb_left: np.ndarray,
        rgb_right: np.ndarray,
        depth_m: np.ndarray,
        cam_pose: np.ndarray,
        data: mujoco.MjData,
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, str, float, np.ndarray, np.ndarray]]]:
        bgr_l: np.ndarray = cv2.cvtColor(rgb_left, cv2.COLOR_RGB2BGR)
        bgr_r: np.ndarray = cv2.cvtColor(rgb_right, cv2.COLOR_RGB2BGR)
        gray_l: np.ndarray = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2GRAY)
        gray_r: np.ndarray = cv2.cvtColor(bgr_r, cv2.COLOR_BGR2GRAY)

        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=7,
            P1=8 * 7 * 7,
            P2=32 * 7 * 7,
            disp12MaxDiff=2,
            uniquenessRatio=8,
            speckleWindowSize=50,
            speckleRange=2,
        )
        disp: np.ndarray = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
        fy: float = self.focal_px("torso_stereo_left")
        fx: float = fy
        cx: float = 0.5 * float(self._cfg.width)
        cy: float = 0.5 * float(self._cfg.height)

        cam_world_pos: np.ndarray = cam_pose[0]
        cam_world_rot: np.ndarray = cam_pose[1:4]
        torso_pos: np.ndarray = data.xpos[self._torso_id].copy()
        torso_rot: np.ndarray = data.xmat[self._torso_id].reshape(3, 3).copy()

        hsv: np.ndarray = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2HSV)
        annotated: np.ndarray = bgr_l.copy()
        detections: List[Tuple[int, str, float, np.ndarray, np.ndarray]] = []

        uu: np.ndarray
        vv: np.ndarray
        uu, vv = np.meshgrid(np.arange(self._cfg.width, dtype=float), np.arange(self._cfg.height, dtype=float))
        p_cam_grid: np.ndarray = np.stack(
            [(uu - cx) * depth_m / fx, -(vv - cy) * depth_m / fy, -depth_m],
            axis=-1,
        )
        p_world_grid: np.ndarray = cam_world_pos + np.einsum("ij,hwj->hwi", cam_world_rot, p_cam_grid)
        p_torso_grid: np.ndarray = np.einsum("ji,hwj->hwi", torso_rot, p_world_grid - torso_pos)
        tray_valid: np.ndarray = (
            (depth_m > 0.36)
            & (depth_m < 0.72)
            & (p_torso_grid[:, :, 0] > 0.065)
            & (p_torso_grid[:, :, 0] < 0.380)
            & (p_torso_grid[:, :, 1] > -0.255)
            & (p_torso_grid[:, :, 1] < 0.205)
            & (p_torso_grid[:, :, 2] > -0.106)
            & (p_torso_grid[:, :, 2] < -0.032)
        ).astype(np.uint8) * 255

        for target in TARGET_CATALOG:
            if target.use_white_rule:
                mask: np.ndarray = cv2.inRange(hsv, np.array([0, 0, 190]), np.array([179, 45, 255]))
            else:
                mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
                for lo, hi in target.hsv_ranges:
                    mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
            mask = cv2.bitwise_and(mask, tray_valid)
            kernel: np.ndarray = np.ones((3, 3), dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            best = max(contours, key=cv2.contourArea)
            if cv2.contourArea(best) < max(20, self._cfg.min_contour_px // 2):
                continue

            x, y, w, h = cv2.boundingRect(best)
            u: int = int(x + w // 2)
            v: int = int(y + h // 2)
            z_depth: float = float(depth_m[v, u])
            d_patch: np.ndarray = disp[max(0, v - 3):min(self._cfg.height, v + 4), max(0, u - 3):min(self._cfg.width, u + 4)]
            valid_disp: np.ndarray = d_patch[d_patch > 4.0]
            z_stereo: float = float(fx * self._cfg.stereo_baseline_m / np.median(valid_disp)) if valid_disp.size > 0 else z_depth

            p_cam: np.ndarray = np.array(
                [(u - cx) * z_depth / fx, -(v - cy) * z_depth / fy, -z_depth],
                dtype=float,
            )
            p_world: np.ndarray = cam_world_pos + cam_world_rot @ p_cam
            p_torso: np.ndarray = torso_rot.T @ (p_world - torso_pos)

            gt_world: np.ndarray = data.xpos[self._inst_bodies[target.case_id]].copy()
            gt_torso: np.ndarray = torso_rot.T @ (gt_world - torso_pos)
            err_mm: float = float(np.linalg.norm(p_torso[:2] - gt_torso[:2]) * 1000.0)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 100), 2)
            cv2.circle(annotated, (u, v), 3, (0, 0, 255), -1)
            cv2.putText(
                annotated,
                f"{target.case_id}:{target.name} ({err_mm:.0f}mm)",
                (max(4, x - 18), max(16, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            detections.append((target.case_id, target.name, err_mm, p_torso, np.array([z_depth, z_stereo], dtype=float)))

        annotated_rgb: np.ndarray = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return annotated_rgb, disp, detections


def save_camera_mosaic(
    out_path: pathlib.Path,
    annotated_stereo_left: np.ndarray,
    rgb_frames: Dict[str, np.ndarray],
    depth_m: np.ndarray,
    disp: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    axes[0, 0].imshow(annotated_stereo_left)
    axes[0, 0].set_title("Torso Stereo Left + OpenCV Detection (9 cases)")

    axes[0, 1].imshow(rgb_frames["torso_stereo_right"])
    axes[0, 1].set_title("Torso Stereo Right (baseline 55 mm)")

    depth_vis: np.ndarray = np.clip(depth_m, 0.3, 1.4)
    im = axes[0, 2].imshow(depth_vis, cmap="turbo")
    axes[0, 2].set_title("Torso Depth Map (0.3 .. 1.4 m)")
    fig.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.04)

    axes[1, 0].imshow(rgb_frames["left_wrist_cam"])
    axes[1, 0].set_title("Left Wrist Camera (Dex1 Left)")

    axes[1, 1].imshow(rgb_frames["right_wrist_cam"])
    axes[1, 1].set_title("Right Wrist Camera (Dex1 Right)")

    disp_vis: np.ndarray = np.clip(disp, 0.0, 96.0)
    axes[1, 2].imshow(disp_vis, cmap="viridis")
    axes[1, 2].set_title("StereoSGBM Disparity (px)")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)


def run_vision_test(xml_path: pathlib.Path, out_path: pathlib.Path, use_viewer: bool) -> int:
    cfg: VisionConfig = VisionConfig()
    harness: G1DVisionHarness = G1DVisionHarness(xml_path, cfg)
    data: mujoco.MjData = mujoco.MjData(harness.model)
    with harness.acquire_lock():
        mujoco.mj_resetDataKeyframe(harness.model, data, 0)
        harness.apply_tray_view_posture_unlocked(data, 0.0)
        for _ in range(cfg.settle_steps):
            mujoco.mj_step(harness.model, data)
        rgb_frames, depth_m, cam_pose = harness.render_all_cameras_unlocked(data)
        annotated_l, disp, detections = harness.detect_instruments(
            rgb_frames["torso_stereo_left"],
            rgb_frames["torso_stereo_right"],
            depth_m,
            cam_pose,
            data,
        )

    save_camera_mosaic(out_path, annotated_l, rgb_frames, depth_m, disp)
    for cid, name, err_mm, p_torso, depths in detections:
        print(
            f"DETECT case={cid} {name:16s} torso_xyz={np.round(p_torso, 3).tolist()} "
            f"depth_m={depths[0]:.3f} stereo_z={depths[1]:.3f} xy_err={err_mm:.1f}mm"
        )
    mean_err: float = float(np.mean([d[2] for d in detections])) if detections else -1.0
    print(f"VISION_TEST_OK detected={len(detections)}/9 mean_xy_err={mean_err:.1f}mm mosaic={out_path}")

    if use_viewer:
        stop_ev: threading.Event = threading.Event()
        prev_sig = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda _s, _f: stop_ev.set())
        try:
            with mujoco.viewer.launch_passive(harness.model, data) as viewer:
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -24.0
                viewer.cam.distance = 1.75
                viewer.cam.lookat[:] = [0.22, 0.0, 0.90]
                t_sim: float = 0.0
                while viewer.is_running() and not stop_ev.is_set():
                    t0: float = time.monotonic()
                    with harness.acquire_lock():
                        with viewer.lock():
                            for _ in range(10):
                                harness.apply_tray_view_posture_unlocked(data, t_sim)
                                mujoco.mj_step(harness.model, data)
                                t_sim += cfg.dt_sim
                    viewer.sync()
                    wait_s: float = 0.02 - (time.monotonic() - t0)
                    if wait_s > 0.0:
                        time.sleep(wait_s)
        finally:
            signal.signal(signal.SIGINT, prev_sig)
    return 0


def main() -> int:
    base_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    xml_path: pathlib.Path = base_dir / "unitree_G1_D_plateau.xml"
    out_path: pathlib.Path = base_dir / "g1_d_vision_cameras.png"
    use_viewer: bool = "--vue" in sys.argv
    return run_vision_test(xml_path, out_path, use_viewer)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyboardInterrupt) as exc:
        print(f"G1D_VISION_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

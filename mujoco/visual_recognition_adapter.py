from dataclasses import dataclass
import importlib.util
import math
import os
import pathlib
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass(frozen=True)
class TrackedTelemetry:
    case_id: int
    name: str
    visible: bool
    src: str
    angle_deg: Optional[float]
    yolo_cls: Optional[str]
    torso_xyz_cm: Optional[Tuple[float, float, float]]


@dataclass(frozen=True)
class VisualRecognitionConfig:
    repo_hint: Optional[str] = None
    yolo_model: str = "yolo26n-seg"
    yolo_conf: float = 0.4
    yolo_imgsz: int = 320
    smooth_alpha: float = 0.4
    enable_yolo: Optional[bool] = None


class VisualRecognitionBridge:
    """Adapter running ESME-ADOPT-AI-HACKATHON/visual-recognition on MuJoCo frames."""

    def __init__(self, cfg: VisualRecognitionConfig) -> None:
        self._cfg: VisualRecognitionConfig = cfg
        self._repo_dir: Optional[pathlib.Path] = self._find_repo_dir(cfg.repo_hint)
        self._tracking: Optional[ModuleType] = None
        self._yolo: Any = None
        self._device: Any = "cpu"
        self._yolo_status: str = "disabled"
        self._tracked: Dict[int, Any] = {}
        self._names: Dict[int, str] = {}
        self._last_sources: Dict[int, str] = {}
        self._last_telemetry: Dict[int, TrackedTelemetry] = {}
        self._last_yolo_raw: List[Tuple[str, float]] = []
        if self._repo_dir is not None:
            self._tracking = self._load_tracking_module(self._repo_dir)
            if cfg.enable_yolo is not False:
                self._yolo, self._device, self._yolo_status = self._try_load_yolo(
                    self._repo_dir, cfg.yolo_model, bool(cfg.enable_yolo)
                )

    @property
    def available(self) -> bool:
        return self._tracking is not None and self._repo_dir is not None

    @property
    def initialized(self) -> bool:
        return len(self._tracked) > 0

    @property
    def repo_dir(self) -> Optional[pathlib.Path]:
        return self._repo_dir

    @property
    def yolo_active(self) -> bool:
        return self._yolo is not None

    @property
    def yolo_status(self) -> str:
        return self._yolo_status

    @property
    def telemetry(self) -> List[TrackedTelemetry]:
        return [self._last_telemetry[k] for k in sorted(self._last_telemetry)]

    @property
    def raw_yolo(self) -> List[Tuple[str, float]]:
        return list(self._last_yolo_raw)

    @property
    def backend_label(self) -> str:
        if not self.available:
            return "unavailable"
        return "tracking.py+YOLO" if self._yolo is not None else "tracking.py (GrabCut+ORB+CamShift)"

    def reset_references(self) -> None:
        self._tracked.clear()
        self._names.clear()
        self._last_sources.clear()
        self._last_telemetry.clear()
        self._last_yolo_raw.clear()

    def _find_repo_dir(self, explicit_hint: Optional[str]) -> Optional[pathlib.Path]:
        here: pathlib.Path = pathlib.Path(__file__).resolve().parent
        sim2real_root: pathlib.Path = here.parent
        env_hint: Optional[str] = os.environ.get("VISUAL_RECOGNITION_REPO")
        candidates: List[pathlib.Path] = []
        if explicit_hint:
            candidates.append(pathlib.Path(explicit_hint).expanduser())
        if env_hint:
            candidates.append(pathlib.Path(env_hint).expanduser())
        candidates.extend(
            [
                sim2real_root.parent / "visual-recognition",
                sim2real_root / "visual-recognition",
                pathlib.Path.home() / "visual-recognition",
                pathlib.Path.home() / "ESME-ADOPT-AI-HACKATHON" / "visual-recognition",
            ]
        )
        for cand in candidates:
            if (cand / "tracking.py").is_file():
                return cand.resolve()
        return None

    def _load_tracking_module(self, repo_dir: pathlib.Path) -> Optional[ModuleType]:
        tracking_path: pathlib.Path = repo_dir / "tracking.py"
        try:
            spec = importlib.util.spec_from_file_location("esme_visual_recognition_tracking", str(tracking_path))
            if spec is None or spec.loader is None:
                return None
            mod: ModuleType = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        except (ImportError, OSError, SyntaxError, RuntimeError):
            return None

    def _try_load_yolo(self, repo_dir: pathlib.Path, model_name: str, allow_download: bool) -> Tuple[Any, Any, str]:
        weights_path: pathlib.Path = repo_dir / "models" / f"{model_name}.pt"
        if not allow_download and not weights_path.is_file():
            return None, "cpu", f"no {model_name}.pt"
        try:
            import torch
            from ultralytics import YOLO

            weights_path.parent.mkdir(parents=True, exist_ok=True)
            device: Any = 0 if torch.cuda.is_available() else "cpu"
            model: Any = YOLO(str(weights_path))
            dev_label: str = "cuda:0" if device == 0 else "cpu"
            return model, device, f"{model_name} ({dev_label})"
        except (ImportError, OSError, RuntimeError):
            return None, "cpu", "no torch/ultralytics"

    def register_from_seeds(self, bgr: np.ndarray, seeds: Dict[int, Tuple[Tuple[int, int, int, int], str]]) -> int:
        if self._tracking is None:
            return 0
        self.reset_references()
        h, w = bgr.shape[:2]
        for case_id in sorted(seeds):
            rect_in, name = seeds[case_id]
            x1: int = max(0, int(rect_in[0]))
            y1: int = max(0, int(rect_in[1]))
            x2: int = min(w - 1, int(rect_in[2]))
            y2: int = min(h - 1, int(rect_in[3]))
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            rect: List[int] = [x1, y1, x2, y2]
            mask: Optional[np.ndarray] = self._tracking.grabcut_mask(bgr, rect)
            if mask is None:
                mask = np.zeros((h, w), dtype=np.uint8)
                mask[y1:y2, x1:x2] = 1
            yolo_cls: Optional[str] = "scissors" if "ciseaux" in name else None
            ref = self._tracking.make_reference(bgr, mask, self._tracking.box_corners(rect))
            obj = self._tracking.Tracked(f"{case_id}:{name}", yolo_cls, ref)
            obj.reset()
            self._tracked[case_id] = obj
            self._names[case_id] = name
        return len(self._tracked)

    def track_and_annotate(
        self,
        bgr: np.ndarray,
        depth_m: np.ndarray,
        p_world: np.ndarray,
        p_torso: np.ndarray,
    ) -> Tuple[np.ndarray, int, Dict[int, np.ndarray]]:
        if self._tracking is None:
            return bgr, 0, {}
        vis: np.ndarray = bgr.copy()
        h, w = bgr.shape[:2]

        dets: List[Any] = []
        if self._yolo is not None:
            try:
                dets = self._tracking.detect(
                    self._yolo,
                    bgr,
                    self._cfg.yolo_conf,
                    self._device,
                    self._cfg.yolo_imgsz,
                )
            except (RuntimeError, ValueError, OSError):
                dets = []
        self._last_yolo_raw = [(str(d.cls), float(d.conf)) for d in dets]
        for det in dets:
            x1d, y1d, x2d, y2d = det.box
            cv2.rectangle(vis, (int(x1d), int(y1d)), (int(x2d), int(y2d)), (255, 220, 40), 1)
            cv2.putText(
                vis,
                f"YOLO:{det.cls} {det.conf:.2f}",
                (int(x1d), min(h - 6, int(y2d) + 11)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.29,
                (255, 220, 40),
                1,
                cv2.LINE_AA,
            )
        if not self._tracked:
            return vis, len(dets), {}

        gray: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ordered_ids: List[int] = sorted(self._tracked)
        objs: List[Any] = [self._tracked[cid] for cid in ordered_ids]
        assigned: List[Any] = self._tracking.assign_detections(objs, dets) if dets else [None] * len(objs)

        tray_valid: np.ndarray = (
            (depth_m > 0.25)
            & (depth_m < 0.72)
            & (p_torso[:, :, 0] > 0.065)
            & (p_torso[:, :, 0] < 0.440)
            & (p_torso[:, :, 1] > -0.255)
            & (p_torso[:, :, 1] < 0.205)
            & (p_torso[:, :, 2] > -0.108)
            & (p_torso[:, :, 2] < 0.220)
        )

        visible_cnt: int = 0
        vision_world: Dict[int, np.ndarray] = {}
        self._last_telemetry.clear()
        for case_id, obj, det in zip(ordered_ids, objs, assigned):
            obj.update(gray, hsv, det, self._cfg.smooth_alpha)
            src_str: str = str(obj.src)
            self._last_sources[case_id] = src_str
            ang_val: Optional[float] = None if obj.angle is None else float(obj.angle)
            det_cls: Optional[str] = None if det is None else str(det.cls)
            if not obj.visible or obj.box is None or obj.poly is None:
                self._last_telemetry[case_id] = TrackedTelemetry(
                    case_id=case_id,
                    name=self._names[case_id],
                    visible=False,
                    src=src_str,
                    angle_deg=ang_val,
                    yolo_cls=det_cls,
                    torso_xyz_cm=None,
                )
                continue
            visible_cnt += 1

            bx1, by1, bx2, by2 = obj.box
            x1c: int = max(0, int(bx1))
            y1c: int = max(0, int(by1))
            x2c: int = min(w, int(bx2))
            y2c: int = min(h, int(by2))

            mask_region: np.ndarray
            if obj.mask is not None:
                mask_region = (obj.mask > 0) & tray_valid
            else:
                mask_region = np.zeros((h, w), dtype=bool)
                mask_region[y1c:y2c, x1c:x2c] = True
                mask_region &= tray_valid

            torso_cm: Optional[Tuple[float, float, float]] = None
            if np.any(mask_region):
                pts_z: np.ndarray = p_torso[:, :, 2][mask_region]
                z_top: float = float(np.percentile(pts_z, 92))
                top_cap: np.ndarray = mask_region & (p_torso[:, :, 2] >= z_top - 0.006)
                pts_use: np.ndarray = p_world[top_cap] if np.any(top_cap) else p_world[mask_region]
                pts_t_use: np.ndarray = p_torso[top_cap] if np.any(top_cap) else p_torso[mask_region]
                vision_world[case_id] = np.array(
                    [
                        0.5 * (float(np.min(pts_use[:, 0])) + float(np.max(pts_use[:, 0]))),
                        0.5 * (float(np.min(pts_use[:, 1])) + float(np.max(pts_use[:, 1]))),
                        float(np.median(pts_use[:, 2])),
                    ],
                    dtype=float,
                )
                torso_cm = (
                    float(np.median(pts_t_use[:, 0])) * 100.0,
                    float(np.median(pts_t_use[:, 1])) * 100.0,
                    float(np.median(pts_t_use[:, 2])) * 100.0,
                )
            else:
                cy_i: int = min(h - 1, max(0, (y1c + y2c) // 2))
                cx_i: int = min(w - 1, max(0, (x1c + x2c) // 2))
                vision_world[case_id] = p_world[cy_i, cx_i].copy()
                torso_cm = (
                    float(p_torso[cy_i, cx_i, 0]) * 100.0,
                    float(p_torso[cy_i, cx_i, 1]) * 100.0,
                    float(p_torso[cy_i, cx_i, 2]) * 100.0,
                )

            self._last_telemetry[case_id] = TrackedTelemetry(
                case_id=case_id,
                name=self._names[case_id],
                visible=True,
                src=src_str,
                angle_deg=ang_val,
                yolo_cls=det_cls,
                torso_xyz_cm=torso_cm,
            )

            color: Tuple[int, int, int] = (
                (0, 230, 120) if obj.src == "ORB" else (0, 220, 255) if obj.src == "forme" else (255, 190, 0)
            )
            cv2.polylines(vis, [obj.poly], True, color, 1, cv2.LINE_AA)
            if obj.angle is not None:
                poly_f: np.ndarray = obj.poly.astype(float)
                ctr: np.ndarray = poly_f.mean(axis=0)
                a_rad: float = math.radians(float(obj.angle))
                tip: Tuple[int, int] = (
                    int(ctr[0] - 12.0 * math.sin(a_rad)),
                    int(ctr[1] - 12.0 * math.cos(a_rad)),
                )
                cv2.arrowedLine(vis, (int(ctr[0]), int(ctr[1])), tip, color, 1, tipLength=0.3)
            label: str = f"{case_id}:{self._names[case_id]} ({obj.src})"
            cv2.putText(vis, label, (x1c, max(28, y1c - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1, cv2.LINE_AA)
        return vis, visible_cnt, vision_world

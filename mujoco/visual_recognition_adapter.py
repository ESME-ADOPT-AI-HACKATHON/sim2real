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
class VisualRecognitionConfig:
    repo_hint: Optional[str] = None
    yolo_model: str = "yolo26n-seg"
    yolo_conf: float = 0.4
    yolo_imgsz: int = 320
    smooth_alpha: float = 0.4
    enable_yolo: bool = False


class VisualRecognitionBridge:
    """Adapter running ESME-ADOPT-AI-HACKATHON/visual-recognition on MuJoCo frames."""

    def __init__(self, cfg: VisualRecognitionConfig) -> None:
        self._cfg: VisualRecognitionConfig = cfg
        self._repo_dir: Optional[pathlib.Path] = self._find_repo_dir(cfg.repo_hint)
        self._tracking: Optional[ModuleType] = None
        self._yolo: Any = None
        self._device: Any = "cpu"
        self._tracked: Dict[int, Any] = {}
        self._names: Dict[int, str] = {}
        self._last_sources: Dict[int, str] = {}
        if self._repo_dir is not None:
            self._tracking = self._load_tracking_module(self._repo_dir)
            if cfg.enable_yolo:
                self._yolo, self._device = self._try_load_yolo(self._repo_dir, cfg.yolo_model)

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
    def backend_label(self) -> str:
        if not self.available:
            return "unavailable"
        return "tracking.py+YOLO" if self._yolo is not None else "tracking.py (GrabCut+ORB+CamShift)"

    def reset_references(self) -> None:
        self._tracked.clear()
        self._names.clear()
        self._last_sources.clear()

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

    def _try_load_yolo(self, repo_dir: pathlib.Path, model_name: str) -> Tuple[Any, Any]:
        weights_path: pathlib.Path = repo_dir / "models" / f"{model_name}.pt"
        if not weights_path.is_file():
            return None, "cpu"
        try:
            import torch
            from ultralytics import YOLO

            device: Any = 0 if torch.cuda.is_available() else "cpu"
            return YOLO(str(weights_path)), device
        except (ImportError, OSError, RuntimeError):
            return None, "cpu"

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
        if self._tracking is None or not self._tracked:
            return bgr, 0, {}
        vis: np.ndarray = bgr.copy()
        gray: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, w = bgr.shape[:2]
        ordered_ids: List[int] = sorted(self._tracked)
        objs: List[Any] = [self._tracked[cid] for cid in ordered_ids]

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
        for case_id, obj, det in zip(ordered_ids, objs, assigned):
            obj.update(gray, hsv, det, self._cfg.smooth_alpha)
            self._last_sources[case_id] = str(obj.src)
            if not obj.visible or obj.box is None or obj.poly is None:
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

            if np.any(mask_region):
                pts_z: np.ndarray = p_torso[:, :, 2][mask_region]
                z_top: float = float(np.percentile(pts_z, 92))
                top_cap: np.ndarray = mask_region & (p_torso[:, :, 2] >= z_top - 0.006)
                pts_use: np.ndarray = p_world[top_cap] if np.any(top_cap) else p_world[mask_region]
                vision_world[case_id] = np.array(
                    [
                        0.5 * (float(np.min(pts_use[:, 0])) + float(np.max(pts_use[:, 0]))),
                        0.5 * (float(np.min(pts_use[:, 1])) + float(np.max(pts_use[:, 1]))),
                        float(np.median(pts_use[:, 2])),
                    ],
                    dtype=float,
                )
            else:
                cy_i: int = min(h - 1, max(0, (y1c + y2c) // 2))
                cx_i: int = min(w - 1, max(0, (x1c + x2c) // 2))
                vision_world[case_id] = p_world[cy_i, cx_i].copy()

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

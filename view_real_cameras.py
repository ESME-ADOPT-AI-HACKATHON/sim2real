from __future__ import annotations

import argparse
import pathlib
import sys
import time

import cv2
import numpy as np

if str(pathlib.Path(__file__).resolve().parent / "mujoco") not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "mujoco"))

from teleimager_bridge import TeleimagerBridge, TeleimagerConfig


def _fit_tile(rgb: np.ndarray | None, label: str, w: int = 480, h: int = 360) -> np.ndarray:
    """Resize an RGB frame to a labeled BGR tile or return a dark placeholder."""
    if rgb is None or rgb.size == 0:
        tile: np.ndarray = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(tile, f"{label}: NO SIGNAL", (16, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
        return tile
    bgr: np.ndarray = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    resized: np.ndarray = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (w, 28), (20, 26, 36), -1)
    cv2.putText(resized, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 240, 140), 2)
    return resized


def main() -> int:
    """Display live TeleImager head and wrist cameras from the G1-D (pure ZMQ, zero DDS)."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Lightweight pure-ZMQ live viewer for real G1-D TeleImager cameras (zero DDS)"
    )
    parser.add_argument("--host", default="192.168.123.164", help="TeleImager server IP")
    parser.add_argument("--record", type=str, default="", help="Optional MP4 output path")
    args = parser.parse_args()

    bridge: TeleimagerBridge = TeleimagerBridge(TeleimagerConfig(host=str(args.host)))
    writer: cv2.VideoWriter | None = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.record), fourcc, 24.0, (1440, 360))

    print(f"[CAM] Connected to {args.host} ({bridge.status}) — press 'q' to quit", flush=True)
    try:
        while True:
            fs = bridge.read_frames()
            t_head: np.ndarray = _fit_tile(fs.head_rgb, "HEAD (Real)")
            t_wl: np.ndarray = _fit_tile(fs.wrist_l_rgb, "LEFT WRIST (Real)")
            t_wr: np.ndarray = _fit_tile(fs.wrist_r_rgb, "RIGHT WRIST (Real)")
            grid: np.ndarray = np.hstack((t_head, t_wl, t_wr))
            if writer is not None:
                writer.write(grid)
            cv2.imshow("G1-D Real Cameras (Pure ZMQ - Zero DDS)", grid)
            key: int = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            time.sleep(0.01)
    finally:
        if writer is not None:
            writer.release()
        bridge.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

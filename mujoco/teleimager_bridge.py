from dataclasses import dataclass
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass(frozen=True)
class TeleimagerConfig:
    host: str = ""
    config_port: int = 60000
    head_color_port: int = 55555
    head_depth_port: Optional[int] = None
    wrist_l_color_port: int = 55556
    wrist_l_depth_port: Optional[int] = None
    wrist_r_color_port: int = 55557
    wrist_r_depth_port: Optional[int] = None
    tile_w: int = 320
    tile_h: int = 240
    stale_s: float = 1.5
    req_timeout_ms: int = 750


@dataclass(frozen=True)
class TeleimagerFrameSet:
    config_from_server: bool
    head_rgb: Optional[np.ndarray]
    head_right_rgb: Optional[np.ndarray]
    head_depth_m: Optional[np.ndarray]
    wrist_l_rgb: Optional[np.ndarray]
    wrist_l_depth_m: Optional[np.ndarray]
    wrist_r_rgb: Optional[np.ndarray]
    wrist_r_depth_m: Optional[np.ndarray]
    active_streams: Tuple[str, ...]
    status: str


def _decode_depth_packet(packet: bytes) -> Optional[np.ndarray]:
    header: struct.Struct = struct.Struct("<HHf")
    if len(packet) <= header.size:
        return None
    try:
        import zstandard as zstd
        width, height, scale = header.unpack_from(packet)
        if width == 0 or height == 0 or scale <= 0.0:
            return None
        raw: bytes = zstd.ZstdDecompressor().decompress(packet[header.size:])
        depth_u16: np.ndarray = np.frombuffer(raw, dtype=np.uint16)
        if depth_u16.size != int(width) * int(height):
            return None
        return depth_u16.reshape(int(height), int(width)).astype(np.float32) * float(scale)
    except (ImportError, struct.error, ValueError, RuntimeError, OSError):
        return None


def _decode_jpeg_rgb(packet: bytes) -> Optional[np.ndarray]:
    if not packet:
        return None
    try:
        buf: np.ndarray = np.frombuffer(packet, dtype=np.uint8)
        bgr: Optional[np.ndarray] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except (cv2.error, ValueError, TypeError):
        return None


class _ZmqSubWorker:
    def __init__(self, context: Any, host: str, port: int, is_depth: bool) -> None:
        self._context: Any = context
        self._host: str = host
        self._port: int = port
        self._is_depth: bool = is_depth
        self._lock: threading.Lock = threading.Lock()
        self._stop: threading.Event = threading.Event()
        self._latest: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._rx_count: int = 0
        self._thread: threading.Thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import zmq
        socket: Any = None
        try:
            socket = self._context.socket(zmq.SUB)
            socket.setsockopt(zmq.CONFLATE, 1)
            socket.setsockopt(zmq.RCVHWM, 1)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.HEARTBEAT_IVL, 5000)
            socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, 15000)
            socket.connect(f"tcp://{self._host}:{self._port}")
            socket.setsockopt_string(zmq.SUBSCRIBE, "")
            poller: Any = zmq.Poller()
            poller.register(socket, zmq.POLLIN)
            while not self._stop.is_set():
                events: Dict[Any, int] = dict(poller.poll(timeout=100))
                if socket not in events:
                    continue
                payload: bytes = socket.recv()
                arr: Optional[np.ndarray] = (
                    _decode_depth_packet(payload) if self._is_depth else _decode_jpeg_rgb(payload)
                )
                if arr is not None:
                    now: float = time.monotonic()
                    with self._lock:
                        self._latest = arr
                        self._latest_ts = now
                        self._rx_count += 1
        except (zmq.ZMQError, OSError, RuntimeError, ValueError):
            return
        finally:
            if socket is not None:
                try:
                    socket.close()
                except (zmq.ZMQError, OSError):
                    pass

    def read_latest(self, stale_s: float) -> Tuple[Optional[np.ndarray], int]:
        now: float = time.monotonic()
        with self._lock:
            if self._latest is None or (now - self._latest_ts) > stale_s:
                return None, self._rx_count
            return self._latest.copy(), self._rx_count

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def _match_camera_role(topic_name: str) -> Optional[str]:
    low: str = topic_name.lower()
    if "head" in low or "torso" in low or "front" in low or "chest" in low:
        return "head"
    if "left" in low and ("wrist" in low or "hand" in low or "dex" in low):
        return "wrist_l"
    if "right" in low and ("wrist" in low or "hand" in low or "dex" in low):
        return "wrist_r"
    return None


class TeleimagerBridge:
    """ZeroMQ client compatible with unitreerobotics/teleimager head and wrist feeds."""

    def __init__(self, cfg: TeleimagerConfig) -> None:
        self._cfg: TeleimagerConfig = cfg
        self._host: str = cfg.host.strip()
        self._ctx: Any = None
        self._config_from_server: bool = False
        self._status: str = "off"
        self._head_binocular: bool = False
        self._workers: Dict[str, _ZmqSubWorker] = {}
        if self._host:
            self._start()

    def _query_server_config(self) -> Optional[Dict[str, Any]]:
        import zmq
        req: Any = None
        try:
            req = self._ctx.socket(zmq.REQ)
            req.setsockopt(zmq.LINGER, 0)
            req.connect(f"tcp://{self._host}:{self._cfg.config_port}")
            poller: Any = zmq.Poller()
            poller.register(req, zmq.POLLIN)
            req.send(b"GET_DATA")
            events: Dict[Any, int] = dict(poller.poll(timeout=self._cfg.req_timeout_ms))
            if req in events:
                data: Any = req.recv_json()
                if isinstance(data, dict) and isinstance(data.get("camera"), dict):
                    return dict(data["camera"])
                if isinstance(data, dict):
                    return data
        except (zmq.ZMQError, OSError, RuntimeError, ValueError, TypeError):
            return None
        finally:
            if req is not None:
                try:
                    req.close()
                except (zmq.ZMQError, OSError):
                    pass
        return None

    def _start(self) -> None:
        try:
            import zmq
            self._ctx = zmq.Context()
        except (ImportError, OSError, RuntimeError) as exc:
            self._status = f"zmq_err:{type(exc).__name__}"
            return

        ports: Dict[str, Tuple[Optional[int], Optional[int]]] = {
            "head": (self._cfg.head_color_port, self._cfg.head_depth_port),
            "wrist_l": (self._cfg.wrist_l_color_port, self._cfg.wrist_l_depth_port),
            "wrist_r": (self._cfg.wrist_r_color_port, self._cfg.wrist_r_depth_port),
        }

        server_cams: Optional[Dict[str, Any]] = self._query_server_config()
        if server_cams is not None:
            self._config_from_server = True
            for role in ("head", "wrist_l", "wrist_r"):
                ports[role] = (None, None)
            for name, cam_cfg in server_cams.items():
                if not isinstance(cam_cfg, dict):
                    continue
                role = _match_camera_role(str(name))
                if role is None:
                    continue
                raw_c_port: Any = cam_cfg.get("color_zmq_port") or cam_cfg.get("zmq_port")
                raw_c_en: bool = bool(cam_cfg.get("enable_color_zmq") or cam_cfg.get("enable_zmq"))
                c_port: Optional[int] = int(raw_c_port) if raw_c_en and raw_c_port else None
                d_port: Optional[int] = (
                    int(cam_cfg["depth_zmq_port"])
                    if cam_cfg.get("enable_depth_zmq") and cam_cfg.get("depth_zmq_port")
                    else None
                )
                ports[role] = (c_port, d_port)
                if role == "head":
                    self._head_binocular = bool(cam_cfg.get("binocular", False))

        for role, (c_port, d_port) in ports.items():
            if c_port is not None and c_port > 0:
                self._workers[f"{role}_color"] = _ZmqSubWorker(self._ctx, self._host, c_port, is_depth=False)
            if d_port is not None and d_port > 0:
                self._workers[f"{role}_depth"] = _ZmqSubWorker(self._ctx, self._host, d_port, is_depth=True)

        self._status = f"zmq:{self._host}" + ("(cfg)" if self._config_from_server else "(default)")

    @property
    def enabled(self) -> bool:
        return bool(self._host)

    @property
    def status(self) -> str:
        return self._status

    def _resize_rgb(self, rgb: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if rgb is None:
            return None
        if rgb.shape[1] == self._cfg.tile_w and rgb.shape[0] == self._cfg.tile_h:
            return rgb
        return cv2.resize(rgb, (self._cfg.tile_w, self._cfg.tile_h), interpolation=cv2.INTER_AREA)

    def _resize_depth(self, depth_m: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if depth_m is None:
            return None
        if depth_m.shape[1] == self._cfg.tile_w and depth_m.shape[0] == self._cfg.tile_h:
            return depth_m
        return cv2.resize(depth_m, (self._cfg.tile_w, self._cfg.tile_h), interpolation=cv2.INTER_NEAREST)

    def read_frames(self) -> TeleimagerFrameSet:
        if not self._workers:
            return TeleimagerFrameSet(
                config_from_server=self._config_from_server,
                head_rgb=None,
                head_right_rgb=None,
                head_depth_m=None,
                wrist_l_rgb=None,
                wrist_l_depth_m=None,
                wrist_r_rgb=None,
                wrist_r_depth_m=None,
                active_streams=(),
                status=self._status,
            )

        stale: float = self._cfg.stale_s
        active: List[str] = []

        def read_key(key: str) -> Optional[np.ndarray]:
            w: Optional[_ZmqSubWorker] = self._workers.get(key)
            if w is None:
                return None
            arr, _ = w.read_latest(stale)
            return arr

        head_raw: Optional[np.ndarray] = read_key("head_color")
        head_rgb: Optional[np.ndarray] = None
        head_right_rgb: Optional[np.ndarray] = None
        if head_raw is not None:
            is_stereo: bool = self._head_binocular or (
                head_raw.shape[1] >= 2 * head_raw.shape[0] and head_raw.shape[1] >= 640
            )
            if is_stereo:
                mid: int = head_raw.shape[1] // 2
                head_rgb = self._resize_rgb(head_raw[:, :mid])
                head_right_rgb = self._resize_rgb(head_raw[:, mid:])
            else:
                head_rgb = self._resize_rgb(head_raw)
            active.append("head")

        head_depth_m: Optional[np.ndarray] = self._resize_depth(read_key("head_depth"))
        wrist_l_rgb: Optional[np.ndarray] = self._resize_rgb(read_key("wrist_l_color"))
        if wrist_l_rgb is not None:
            active.append("wrist_l")
        wrist_l_depth_m: Optional[np.ndarray] = self._resize_depth(read_key("wrist_l_depth"))
        wrist_r_rgb: Optional[np.ndarray] = self._resize_rgb(read_key("wrist_r_color"))
        if wrist_r_rgb is not None:
            active.append("wrist_r")
        wrist_r_depth_m: Optional[np.ndarray] = self._resize_depth(read_key("wrist_r_depth"))

        return TeleimagerFrameSet(
            config_from_server=self._config_from_server,
            head_rgb=head_rgb,
            head_right_rgb=head_right_rgb,
            head_depth_m=head_depth_m,
            wrist_l_rgb=wrist_l_rgb,
            wrist_l_depth_m=wrist_l_depth_m,
            wrist_r_rgb=wrist_r_rgb,
            wrist_r_depth_m=wrist_r_depth_m,
            active_streams=tuple(active),
            status=self._status,
        )

    def close(self) -> None:
        for worker in self._workers.values():
            worker.close()
        self._workers.clear()
        if self._ctx is not None:
            try:
                import zmq
                self._ctx.term()
            except (ImportError, zmq.ZMQError, OSError, RuntimeError):
                pass
            self._ctx = None

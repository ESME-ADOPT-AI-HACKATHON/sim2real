from collections import deque
from dataclasses import dataclass
import fcntl
import json
import os
import pathlib
import queue
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import unicodedata
import wave


@dataclass(frozen=True)
class VoiceConfig:
    enabled: bool = False
    mic_local: bool = False
    robot_mcast: bool = False
    wav_path: str = ""
    vosk_model_hint: Optional[str] = None
    use_grammar: bool = False
    tts_enabled: bool = False
    iface: str = "lo"
    domain_id: int = 0
    mcast_group: str = "239.168.123.161"
    mcast_port: int = 5555
    sample_rate: int = 16000


@dataclass(frozen=True)
class VoiceCommand:
    kind: str
    case_id: Optional[int]
    arg_str: str
    transcript: str
    source: str
    timestamp: float


@dataclass(frozen=True)
class VoiceSnapshot:
    enabled: bool
    vosk_ready: bool
    mic_active: bool
    mcast_active: bool
    model_label: str
    last_transcript: str
    last_action: str
    last_source: str
    rx_count: int
    cmd_count: int
    status: str


INSTRUMENT_GRAMMAR: Tuple[str, ...] = (
    "seringue",
    "gaz",
    "gaze",
    "compresse de gaz",
    "gants",
    "compresse",
    "pansement",
    "pansement compresse",
    "pansement thoracique",
    "thoracique",
    "aiguille",
    "boite",
    "aiguilles",
    "pince",
    "pince stylo",
    "stylo",
    "rouleau",
    "bande",
    "ciseaux",
    "donne",
    "passe",
    "prends",
    "saisis",
    "attrape",
    "case",
    "numéro",
    "un",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "ouvre",
    "ferme",
    "stop",
    "arrêter",
    "désarmer",
    "urgence",
    "reset",
    "repos",
    "monte",
    "baisse",
    "[unk]",
)

FRENCH_NUMBER_WORDS: Dict[str, int] = {
    "un": 1,
    "une": 1,
    "one": 1,
    "deux": 2,
    "two": 2,
    "trois": 3,
    "three": 3,
    "quatre": 4,
    "four": 4,
    "cinq": 5,
    "five": 5,
    "six": 6,
    "sept": 7,
    "seven": 7,
    "huit": 8,
    "eight": 8,
    "neuf": 9,
    "nine": 9,
}


def normalize_spoken_text(raw: str) -> str:
    decomposed: str = unicodedata.normalize("NFKD", raw.strip().lower())
    ascii_str: str = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned: str = re.sub(r"[^a-z0-9_{}\":,.\- ]+", " ", ascii_str)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_json_text_or_id(raw: str) -> Tuple[Optional[int], str]:
    stripped: str = raw.strip()
    if not stripped.startswith("{"):
        return None, stripped
    try:
        parsed: Any = json.loads(stripped)
        if not isinstance(parsed, dict):
            return None, stripped
        cid: Optional[int] = None
        if "case_id" in parsed:
            cid = int(parsed["case_id"])
        for key in ("text", "asr", "transcript", "command", "name", "action"):
            val: Any = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return cid, val.strip()
        return cid, stripped
    except (ValueError, TypeError, json.JSONDecodeError):
        return None, stripped


def parse_voice_intent(
    raw_text: str,
    source: str = "voice",
    extra_aliases: Optional[Dict[str, int]] = None,
) -> Optional[VoiceCommand]:
    json_cid, candidate = _extract_json_text_or_id(raw_text)
    now: float = time.monotonic()
    if json_cid is not None and 1 <= json_cid <= 9:
        return VoiceCommand("grasp", json_cid, f"case:{json_cid}", candidate, source, now)

    norm: str = normalize_spoken_text(candidate)
    if not norm:
        return None

    tokens: List[str] = norm.split()
    token_set = set(tokens)

    if any(k in norm for k in ("desarme", "disarm", "urgence", "emergency")):
        return VoiceCommand("disarm", None, "disarm", candidate, source, now)
    if token_set & {"stop", "arrete", "arret", "halte"}:
        return VoiceCommand("stop", None, "stop", candidate, source, now)
    if token_set & {"reset", "reinitialise", "repos", "accueil"}:
        return VoiceCommand("reset", None, "reset", candidate, source, now)
    if token_set & {"ouvre", "ouvrir", "open"}:
        return VoiceCommand("gripper", None, "open", candidate, source, now)
    if token_set & {"ferme", "fermer", "close"}:
        return VoiceCommand("gripper", None, "close", candidate, source, now)
    if "monte" in token_set or "leve" in token_set or "plus haut" in norm:
        return VoiceCommand("lift", None, "+0.03", candidate, source, now)
    if "baisse" in token_set or "descends" in token_set or "plus bas" in norm:
        return VoiceCommand("lift", None, "-0.03", candidate, source, now)

    for pose_i in (1, 2, 3, 4):
        if f"pose {pose_i}" in norm:
            return VoiceCommand("preset", pose_i, f"pose:{pose_i}", candidate, source, now)

    if extra_aliases:
        for alias, cid in extra_aliases.items():
            alias_norm: str = normalize_spoken_text(alias)
            if alias_norm and alias_norm in norm and 1 <= cid <= 9:
                return VoiceCommand("grasp", cid, f"case:{cid}", candidate, source, now)

    if "thorac" in norm or "pans_thor" in norm or "thorax" in norm:
        return VoiceCommand("grasp", 5, "case:5", candidate, source, now)
    if "pans_comp" in norm or "compression" in norm:
        return VoiceCommand("grasp", 4, "case:4", candidate, source, now)
    if "gaz" in token_set or "gaze" in token_set:
        return VoiceCommand("grasp", 2, "case:2", candidate, source, now)
    if "compresse" in token_set or "pansement" in token_set:
        if "gaz" in token_set:
            return VoiceCommand("grasp", 2, "case:2", candidate, source, now)
        if "pansement" in token_set and "compresse" not in token_set:
            return VoiceCommand("grasp", 5, "case:5", candidate, source, now)
        return VoiceCommand("grasp", 4, "case:4", candidate, source, now)

    keyword_cases: Tuple[Tuple[int, Tuple[str, ...]], ...] = (
        (1, ("seringue", "syringe")),
        (3, ("gants", "gant", "gloves", "glove")),
        (6, ("aiguille", "aiguilles", "needle", "collecteur", "boite")),
        (7, ("pince", "stylo", "tweezers", "forceps")),
        (8, ("rouleau", "bande", "bandage", "roll")),
        (9, ("ciseaux", "ciseau", "scissors")),
    )
    for cid, words in keyword_cases:
        if any(w in norm for w in words):
            return VoiceCommand("grasp", cid, f"case:{cid}", candidate, source, now)

    match_num = re.search(r"(?:case|numero)?\s*([1-9])\b", norm)
    if match_num:
        cid = int(match_num.group(1))
        return VoiceCommand("grasp", cid, f"case:{cid}", candidate, source, now)

    if "case" in token_set or "numero" in token_set:
        for word, val in FRENCH_NUMBER_WORDS.items():
            if word in token_set:
                return VoiceCommand("grasp", val, f"case:{val}", candidate, source, now)

    return None


def _get_ipv4_for_iface(iface: str) -> str:
    if not iface or iface == "lo":
        return "127.0.0.1"
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        packed = fcntl.ioctl(
            sock.fileno(),
            0x8915,
            struct.pack("256s", iface[:15].encode("utf-8")),
        )
        sock.close()
        return socket.inet_ntoa(packed[20:24])
    except (OSError, ValueError, struct.error):
        return "0.0.0.0"


def _find_vosk_model_dir(explicit_hint: Optional[str]) -> Optional[pathlib.Path]:
    here: pathlib.Path = pathlib.Path(__file__).resolve().parent
    repo_root: pathlib.Path = here.parent
    ws_root: pathlib.Path = repo_root.parent
    env_hint: Optional[str] = os.environ.get("VOSK_MODEL_PATH")

    candidates: List[pathlib.Path] = []
    for raw in (explicit_hint, env_hint):
        if raw:
            p = pathlib.Path(raw).expanduser()
            candidates.append(p)
            if p.is_dir():
                for child in sorted(p.glob("vosk-model*")):
                    candidates.append(child)
                if (p / "models").is_dir():
                    for child in sorted((p / "models").glob("vosk-model*")):
                        candidates.append(child)

    for folder in (
        repo_root / "models",
        ws_root / "models",
        ws_root / "voice-recognition" / "models",
        ws_root / "speech-recognition" / "models",
        ws_root / "vocal-recognition" / "models",
        pathlib.Path.home() / ".cache" / "vosk",
    ):
        if folder.is_dir():
            for child in sorted(folder.glob("vosk-model*")):
                candidates.append(child)

    for c in candidates:
        if c.is_dir() and ((c / "am").is_dir() or (c / "conf").is_dir()):
            return c.resolve()
    return None


class _UnitreeAudioFeedback:
    def __init__(self, iface: str, domain_id: int, enabled: bool) -> None:
        self._iface: str = iface
        self._domain_id: int = domain_id
        self._enabled: bool = enabled and bool(iface) and iface != "lo"
        self._queue: queue.Queue[Tuple[str, Any]] = queue.Queue(maxsize=8)
        self._stop: threading.Event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if self._enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        client: Any = None
        try:
            from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
            client = AudioClient()
            client.SetTimeout(2.0)
            client.Init()
            client.LedControl(0, 120, 255)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError):
            client = None

        while not self._stop.is_set():
            try:
                kind, payload = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if client is None:
                continue
            try:
                if kind == "led":
                    r, g, b = payload
                    client.LedControl(int(r), int(g), int(b))
                elif kind == "tts":
                    client.TtsMaker(str(payload), 1)
            except (OSError, RuntimeError, ValueError, TypeError):
                continue

    def emit_led(self, r: int, g: int, b: int) -> None:
        if not self._enabled:
            return
        try:
            self._queue.put_nowait(("led", (r, g, b)))
        except queue.Full:
            return

    def emit_tts(self, text: str) -> None:
        if not self._enabled:
            return
        try:
            self._queue.put_nowait(("tts", text))
        except queue.Full:
            return

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class VoiceBridge:
    """Offline Vosk + Unitree G1 audio bridge feeding DDS and robot commands."""

    def __init__(self, cfg: VoiceConfig, name_to_case: Dict[str, int]) -> None:
        self._cfg: VoiceConfig = cfg
        self._aliases: Dict[str, int] = dict(name_to_case)
        self._lock: threading.Lock = threading.Lock()
        self._stop: threading.Event = threading.Event()
        self._cmd_queue: Deque[VoiceCommand] = deque(maxlen=32)

        self._vosk_model: Any = None
        self._recognizer: Any = None
        self._vosk_ready: bool = False
        self._model_label: str = "off"
        self._status: str = "parser_only"
        self._last_transcript: str = ""
        self._last_action: str = ""
        self._last_source: str = ""
        self._rx_count: int = 0
        self._cmd_count: int = 0

        self._mic_active: bool = False
        self._mcast_active: bool = False
        self._mic_proc: Optional[subprocess.Popen[bytes]] = None
        self._threads: List[threading.Thread] = []
        self._audio_out: _UnitreeAudioFeedback = _UnitreeAudioFeedback(
            cfg.iface, cfg.domain_id, cfg.tts_enabled
        )

        need_vosk: bool = cfg.enabled or cfg.mic_local or cfg.robot_mcast or bool(cfg.wav_path)
        if need_vosk:
            self._init_vosk()
            if self._vosk_ready:
                if cfg.wav_path:
                    t = threading.Thread(target=self._run_wav_replay, daemon=True)
                    t.start()
                    self._threads.append(t)
                if cfg.robot_mcast:
                    t = threading.Thread(target=self._run_multicast_loop, daemon=True)
                    t.start()
                    self._threads.append(t)
                if cfg.mic_local:
                    t = threading.Thread(target=self._run_local_mic_loop, daemon=True)
                    t.start()
                    self._threads.append(t)

    def _init_vosk(self) -> None:
        model_dir: Optional[pathlib.Path] = _find_vosk_model_dir(self._cfg.vosk_model_hint)
        if model_dir is None:
            self._status = "no_vosk_model"
            return
        try:
            import vosk
            vosk.SetLogLevel(-1)
            self._vosk_model = vosk.Model(str(model_dir))
            if self._cfg.use_grammar:
                grammar_json: str = json.dumps(list(INSTRUMENT_GRAMMAR), ensure_ascii=False)
                self._recognizer = vosk.KaldiRecognizer(
                    self._vosk_model, float(self._cfg.sample_rate), grammar_json
                )
            else:
                self._recognizer = vosk.KaldiRecognizer(
                    self._vosk_model, float(self._cfg.sample_rate)
                )
            self._vosk_ready = True
            self._model_label = model_dir.name
            self._status = "ready"
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self._vosk_ready = False
            self._status = f"vosk_err:{type(exc).__name__}"

    def _handle_pcm_chunk(self, pcm_bytes: bytes, source: str) -> None:
        if not self._vosk_ready or self._recognizer is None or not pcm_bytes:
            return
        try:
            accepted: bool = bool(self._recognizer.AcceptWaveform(pcm_bytes))
            raw_json: str = self._recognizer.Result() if accepted else ""
            if not raw_json:
                return
            data: Dict[str, Any] = json.loads(raw_json)
            text: str = str(data.get("text", "")).strip()
            if text:
                self.submit_text(text, source)
        except (ValueError, RuntimeError, json.JSONDecodeError):
            return

    def submit_text(self, raw_text: str, source: str) -> Optional[VoiceCommand]:
        clean_raw: str = raw_text.strip()
        if not clean_raw:
            return None
        cmd: Optional[VoiceCommand] = parse_voice_intent(clean_raw, source=source, extra_aliases=self._aliases)
        with self._lock:
            self._rx_count += 1
            self._last_transcript = clean_raw[:42]
            self._last_source = source
            if cmd is not None:
                self._cmd_count += 1
                self._last_action = f"{cmd.kind}:{cmd.arg_str}"
                self._cmd_queue.append(cmd)
        if cmd is not None:
            if cmd.kind in ("stop", "disarm"):
                self._audio_out.emit_led(255, 30, 30)
            elif cmd.kind == "grasp":
                self._audio_out.emit_led(0, 240, 80)
                if cmd.case_id is not None:
                    self._audio_out.emit_tts(f"Grasping item {cmd.case_id}")
        return cmd

    def pop_commands(self) -> List[VoiceCommand]:
        with self._lock:
            items: List[VoiceCommand] = list(self._cmd_queue)
            self._cmd_queue.clear()
            return items

    def _run_wav_replay(self) -> None:
        wav_p: pathlib.Path = pathlib.Path(self._cfg.wav_path)
        if not wav_p.is_file():
            with self._lock:
                self._status = "wav_not_found"
            return
        try:
            time.sleep(0.35)
            with wave.open(str(wav_p), "rb") as wf:
                chunk_frames: int = 1600
                while not self._stop.is_set():
                    pcm: bytes = wf.readframes(chunk_frames)
                    if not pcm:
                        break
                    self._handle_pcm_chunk(pcm, "vosk_wav")
                    time.sleep(0.03)
            if self._vosk_ready and self._recognizer is not None:
                final_raw: str = self._recognizer.FinalResult()
                final_txt: str = str(json.loads(final_raw).get("text", "")).strip()
                if final_txt:
                    self.submit_text(final_txt, "vosk_wav")
        except (OSError, wave.Error, ValueError, RuntimeError):
            return

    def _run_multicast_loop(self) -> None:
        sock: Optional[socket.socket] = None
        try:
            local_ip: str = _get_ipv4_for_iface(self._cfg.iface)
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(0.25)
            sock.bind(("", self._cfg.mcast_port))
            mreq: bytes = struct.pack(
                "4s4s",
                socket.inet_aton(self._cfg.mcast_group),
                socket.inet_aton(local_ip),
            )
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            with self._lock:
                self._mcast_active = True
            while not self._stop.is_set():
                try:
                    data, _ = sock.recvfrom(5120)
                except socket.timeout:
                    continue
                self._handle_pcm_chunk(data, "vosk_robot")
        except (OSError, ValueError, struct.error):
            with self._lock:
                self._mcast_active = False
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def _run_local_mic_loop(self) -> None:
        cmd: Optional[List[str]] = None
        if shutil.which("pw-record"):
            cmd = [
                "pw-record",
                "--rate",
                str(self._cfg.sample_rate),
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ]
        elif shutil.which("arecord"):
            cmd = [
                "arecord",
                "-q",
                "-r",
                str(self._cfg.sample_rate),
                "-c",
                "1",
                "-f",
                "S16_LE",
                "-t",
                "raw",
                "-",
            ]
        if cmd is None:
            with self._lock:
                self._status = "no_mic_cmd"
            return

        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._mic_proc = proc
            with self._lock:
                self._mic_active = True
            assert proc.stdout is not None
            while not self._stop.is_set() and proc.poll() is None:
                chunk: bytes = proc.stdout.read(3200)
                if not chunk:
                    time.sleep(0.02)
                    continue
                self._handle_pcm_chunk(chunk, "vosk_mic")
        except (OSError, ValueError, subprocess.SubprocessError):
            with self._lock:
                self._mic_active = False

    def snapshot(self) -> VoiceSnapshot:
        with self._lock:
            is_enabled: bool = (
                self._cfg.enabled
                or self._cfg.mic_local
                or self._cfg.robot_mcast
                or bool(self._cfg.wav_path)
            )
            return VoiceSnapshot(
                enabled=is_enabled,
                vosk_ready=self._vosk_ready,
                mic_active=self._mic_active,
                mcast_active=self._mcast_active,
                model_label=self._model_label,
                last_transcript=self._last_transcript,
                last_action=self._last_action,
                last_source=self._last_source,
                rx_count=self._rx_count,
                cmd_count=self._cmd_count,
                status=self._status,
            )

    def close(self) -> None:
        self._stop.set()
        if self._mic_proc is not None and self._mic_proc.poll() is None:
            try:
                self._mic_proc.terminate()
                self._mic_proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self._mic_proc.kill()
                except OSError:
                    pass
        for t in self._threads:
            t.join(timeout=1.0)
        self._audio_out.close()

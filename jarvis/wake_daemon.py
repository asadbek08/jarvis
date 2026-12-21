"""Always-on OS background wake daemon for JARVIS OS.

Listens directly to the system microphone (via PipeWire pw-record / parec / arecord
on Linux, or sounddevice on Windows/macOS) even when no browser window is open:
  - Trigger 1: Double-Clap (👏 👏) via raw time-domain peak + crest-factor detector
  - Trigger 2: Spoken wake phrase ("Hey Jarvis" / "Jarvis") via local Parakeet v3 / Whisper

When triggered, automatically ensures the local JARVIS backend is online and opens
the borderless JARVIS Tactical HUD straight into Hands-Free Live Voice (`?autolive=1`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import numpy as np

from jarvis.audio.sound_profile import SoundProfileManager
from jarvis.audio.yamnet_classifier import YamnetAudioClassifier, YamnetDecision
from jarvis.config import JarvisSettings

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # int16 mono = 960 bytes

# Strictly require an explicit wake greeting ("Hey Jarvis", "Okay Jarvis", "Wake up Jarvis")
# at the start of the utterance so casual conversation never wakes the app.
WAKE_WORD_RE = re.compile(
    r"^\s*(?:hey|ok|okay|wake\s+up|hi)[,.\s]+(?:jarvis|jarvus|jarvix|jervis|jarves)\b",
    re.IGNORECASE,
)


class DoubleClapDetector:
    """Pure time-domain impulse detector for crisp double-claps (👏 👏)."""

    def __init__(
        self,
        min_peak: float = 0.24,
        min_crest: float = 2.2,
        max_clap_ms: float = 240.0,
        min_gap_ms: float = 130.0,
        max_gap_ms: float = 950.0,
        sound_profile: SoundProfileManager | None = None,
        yamnet: YamnetAudioClassifier | None = None,
    ) -> None:
        self.min_peak = min_peak
        self.min_crest = min_crest
        self.max_clap_ms = max_clap_ms
        self.min_gap_ms = min_gap_ms
        self.max_gap_ms = max_gap_ms
        self.sound_profile = sound_profile
        self.yamnet = yamnet
        self.last_decision: YamnetDecision | None = None

        self.room_floor: float = 0.015
        self._in_peak: bool = False
        self._peak_start_ms: float = 0.0
        self._current_peak_max: float = 0.0
        self._current_crest_max: float = 1.0
        self._peak_frames: list[np.ndarray] = []
        self._recent_frames: deque[np.ndarray] = deque(maxlen=34)  # ~1.02s context for YAMNet
        self._last_clap_ms: float = 0.0
        self._last_clap_peak: float = 0.0

    def process_frame(
        self,
        samples_f32: np.ndarray,
        now_ms: float,
        sensitivity_mult: float = 1.0,
    ) -> str | None:
        """Feed a 30ms float32 [-1, 1] frame. Returns 'clap1', 'double_clap', or None."""
        if samples_f32.size == 0:
            return None
        self._recent_frames.append(samples_f32)
        peak = float(np.max(np.abs(samples_f32)))
        rms = float(np.sqrt(np.mean(samples_f32 * samples_f32)))
        crest = (peak / rms) if rms > 1e-4 else 1.0

        prof_clap = self.sound_profile._data.get("clap") if self.sound_profile else None
        has_yamnet = bool(self.yamnet is not None and self.yamnet.available)
        # Note: prof_clap min_crest/max_dur_ms are measured over a 400ms enrollment window;
        # a single 30ms live frame filled by a clap has crest ~2.0-4.5 and lasts 1-4 frames (30-120ms).
        # When YAMNet Stage-2 verifier is active, Stage-1 can safely trigger on soft/low claps (>= 0.065)!
        if has_yamnet:
            base_peak = 0.065
            base_crest = 2.0
            thresh = max(base_peak, self.room_floor * 3.0 + 0.032) * sensitivity_mult
        else:
            base_peak = (
                min(0.18, float(prof_clap["min_peak"]) * 0.65)
                if prof_clap and prof_clap.get("min_peak")
                else self.min_peak
            )
            base_crest = (
                min(2.4, float(prof_clap["min_crest"]) * 0.45)
                if prof_clap and prof_clap.get("min_crest")
                else self.min_crest
            )
            thresh = max(base_peak, self.room_floor * 3.4 + (0.05 if prof_clap else 0.14)) * sensitivity_mult

        if peak >= thresh and crest >= base_crest:
            if not self._in_peak:
                self._in_peak = True
                self._peak_start_ms = now_ms
                self._current_peak_max = peak
                self._current_crest_max = crest
                self._peak_frames = list(self._recent_frames)[-5:]
            else:
                self._current_peak_max = max(self._current_peak_max, peak)
                self._current_crest_max = max(self._current_crest_max, crest)
                if len(self._peak_frames) < 10:
                    self._peak_frames.append(samples_f32)
            return None

        if self._in_peak:
            dur = now_ms - self._peak_start_ms
            c_peak = self._current_peak_max
            c_crest = self._current_crest_max
            ctx_frames = self._peak_frames + [samples_f32]
            buf = np.concatenate(ctx_frames) if ctx_frames else samples_f32
            self._in_peak = False
            self._current_peak_max = 0.0
            self._current_crest_max = 1.0
            self._peak_frames = []

            personal_matched: bool | None = None
            personal_sim = 0.0
            if self.sound_profile is not None:
                personal_matched, personal_sim = self.sound_profile.match_transient(
                    "clap", buf, c_peak, c_crest, dur, sensitivity_mult=sensitivity_mult
                )

            if self.yamnet is not None and self.yamnet.available:
                full_ctx = np.concatenate(list(self._recent_frames)) if self._recent_frames else buf
                decision = self.yamnet.verify_gesture(
                    "clap", full_ctx, personal_matched=personal_matched, personal_sim=personal_sim
                )
                self.last_decision = decision
                if not decision.accepted:
                    return None
            elif personal_matched is False:
                return None

            max_dur = max(150.0, float(prof_clap.get("max_dur_ms", self.max_clap_ms))) if prof_clap else self.max_clap_ms
            min_gap = min(150.0, float(prof_clap.get("gap_min_ms", self.min_gap_ms))) if prof_clap else self.min_gap_ms
            max_gap = max(1050.0, float(prof_clap.get("gap_max_ms", self.max_gap_ms))) if prof_clap else self.max_gap_ms
            if dur <= max_dur:
                gap = now_ms - self._last_clap_ms
                ratio = (c_peak / self._last_clap_peak) if self._last_clap_peak > 1e-4 else 1.0
                if (
                    self._last_clap_ms > 0
                    and min_gap <= gap <= max_gap
                    and 0.20 <= ratio <= 5.0
                ):
                    self._last_clap_ms = 0.0
                    self._last_clap_peak = 0.0
                    return "double_clap"
                self._last_clap_ms = now_ms
                self._last_clap_peak = c_peak
                return "clap1"
        else:
            self.room_floor = self.room_floor * 0.96 + rms * 0.04
        return None


class FingerSnapDetector:
    """High-precision single finger-snap (🫰) impulse + spectral ratio detector.

    Distinguishes a crisp finger snap from speech, desk thumps, and keyboard clatter by
    requiring ALL FOUR physical snap properties simultaneously:
      1. High peak amplitude above dynamic ambient floor
      2. High crest factor (peak / rms >= 3.1) — ultra-spiky transient
      3. High-frequency spectral ratio (2.2kHz-7kHz >> 150Hz-1kHz) — bright snap crack
      4. Short impulse duration (<= 130ms) with clean trailing decay
    """

    def __init__(
        self,
        min_peak: float = 0.22,
        min_crest: float = 3.1,
        min_hf_ratio: float = 1.55,
        max_snap_ms: float = 135.0,
        cooldown_ms: float = 1800.0,
        sound_profile: SoundProfileManager | None = None,
        yamnet: YamnetAudioClassifier | None = None,
    ) -> None:
        self.min_peak = min_peak
        self.min_crest = min_crest
        self.min_hf_ratio = min_hf_ratio
        self.max_snap_ms = max_snap_ms
        self.cooldown_ms = cooldown_ms
        self.sound_profile = sound_profile
        self.yamnet = yamnet
        self.last_decision: YamnetDecision | None = None

        self.room_floor: float = 0.015
        self._in_snap: bool = False
        self._snap_start_ms: float = 0.0
        self._snap_peak_max: float = 0.0
        self._snap_crest_max: float = 1.0
        self._snap_dur_ms: float = 0.0
        self._tail_frames_left: int = 0
        self._snap_frames: list[np.ndarray] = []
        self._recent_frames: deque[np.ndarray] = deque(maxlen=34)  # ~1.02s context for YAMNet
        self._last_trigger_ms: float = -1e9

    def _reset_snap_state(self) -> None:
        self._in_snap = False
        self._snap_peak_max = 0.0
        self._snap_crest_max = 1.0
        self._snap_dur_ms = 0.0
        self._tail_frames_left = 0
        self._snap_frames = []

    def process_frame(
        self,
        samples_f32: np.ndarray,
        now_ms: float,
        sensitivity_mult: float = 1.0,
    ) -> bool:
        """Feed a 30ms float32 frame at 16kHz. Returns True when a crisp finger snap completes."""
        if samples_f32.size < 64:
            return False
        self._recent_frames.append(samples_f32)
        peak = float(np.max(np.abs(samples_f32)))
        rms = float(np.sqrt(np.mean(samples_f32 * samples_f32)))
        crest = (peak / rms) if rms > 1e-4 else 1.0

        prof_snap = self.sound_profile._data.get("snap") if self.sound_profile else None
        base_peak = (
            min(0.32, max(0.14, float(prof_snap["min_peak"]) * 0.90))
            if prof_snap and prof_snap.get("min_peak")
            else self.min_peak
        )
        base_crest = (
            min(7.2, max(4.2, float(prof_snap["min_crest"]) * 0.68))
            if prof_snap and prof_snap.get("min_crest")
            else self.min_crest
        )
        base_hf = (
            min(2.4, max(1.2, float(prof_snap["hf_ratio_min"]) * 0.90))
            if prof_snap and prof_snap.get("hf_ratio_min")
            else self.min_hf_ratio
        )
        thresh = max(base_peak, self.room_floor * 2.8 + (0.045 if prof_snap else 0.09)) * sensitivity_mult

        # Wait up to 90ms (3 trailing frames) after peak decay when calibrated so match_transient
        # can inspect post-snap silence and reject multi-crackle paper/plastic friction bursts!
        if self._tail_frames_left > 0:
            self._snap_frames.append(samples_f32)
            self._tail_frames_left -= 1
            if self._tail_frames_left > 0:
                return False
            dur = self._snap_dur_ms
            s_peak = self._snap_peak_max
            s_crest = self._snap_crest_max
            buf = np.concatenate(self._snap_frames) if self._snap_frames else samples_f32
            self._reset_snap_state()

            personal_matched: bool | None = None
            personal_sim = 0.0
            if self.sound_profile is not None:
                personal_matched, personal_sim = self.sound_profile.match_transient(
                    "snap", buf, s_peak, s_crest, dur, sensitivity_mult=sensitivity_mult
                )

            if self.yamnet is not None and self.yamnet.available:
                full_ctx = np.concatenate(list(self._recent_frames)) if self._recent_frames else buf
                decision = self.yamnet.verify_gesture(
                    "snap", full_ctx, personal_matched=personal_matched, personal_sim=personal_sim
                )
                self.last_decision = decision
                if not decision.accepted:
                    return False
            elif personal_matched is False:
                return False

            max_dur = max(62.0, float(prof_snap.get("max_dur_ms", self.max_snap_ms))) if prof_snap else self.max_snap_ms
            if dur <= max_dur and (now_ms - self._last_trigger_ms) >= self.cooldown_ms:
                self._last_trigger_ms = now_ms
                return True
            return False

        if peak >= thresh and crest >= base_crest:
            # Verify bright high-frequency snap crack via real FFT
            spec = np.abs(np.fft.rfft(samples_f32))
            freqs = np.fft.rfftfreq(samples_f32.size, d=1.0 / SAMPLE_RATE)
            low_e = float(np.mean(spec[(freqs >= 150) & (freqs <= 1000)])) + 1e-6
            hi_e = float(np.mean(spec[(freqs >= 2200) & (freqs <= 7200)]))
            if (hi_e / low_e) >= base_hf:
                if not self._in_snap:
                    self._in_snap = True
                    self._snap_start_ms = now_ms
                    self._snap_peak_max = peak
                    self._snap_crest_max = crest
                    self._snap_frames = list(self._recent_frames)[-5:]
                else:
                    self._snap_peak_max = max(self._snap_peak_max, peak)
                    self._snap_crest_max = max(self._snap_crest_max, crest)
                    if len(self._snap_frames) < 10:
                        self._snap_frames.append(samples_f32)
                return False

        if self._in_snap:
            dur = now_ms - self._snap_start_ms
            self._snap_dur_ms = dur
            self._snap_frames.append(samples_f32)
            # Capture 3 more frames (90ms post-snap lookahead) when personal profile OR YAMNet verifier is active
            if (prof_snap is not None and self.sound_profile is not None) or (self.yamnet is not None and self.yamnet.available):
                self._tail_frames_left = 3
                return False

            s_peak = self._snap_peak_max
            s_crest = self._snap_crest_max
            buf = np.concatenate(self._snap_frames) if self._snap_frames else samples_f32
            self._reset_snap_state()

            max_dur = self.max_snap_ms
            if dur <= max_dur and (now_ms - self._last_trigger_ms) >= self.cooldown_ms:
                self._last_trigger_ms = now_ms
                return True
        else:
            self.room_floor = self.room_floor * 0.96 + rms * 0.04
        return False


def matches_wake_word(transcript: str) -> bool:
    return bool(WAKE_WORD_RE.search(transcript or ""))


def iter_mic_frames_f32(os_name: str) -> Iterator[np.ndarray]:
    """Yield continuous 30ms mono 16kHz float32 microphone frames cross-platform."""
    if os_name == "linux":
        cmd: list[str] | None = None
        if shutil.which("pw-record"):
            cmd = ["pw-record", f"--rate={SAMPLE_RATE}", "--channels=1", "--format=s16", "-"]
        elif shutil.which("parec"):
            cmd = ["parec", f"--rate={SAMPLE_RATE}", "--channels=1", "--format=s16le"]
        elif shutil.which("arecord"):
            cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1"]

        if cmd is not None:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            assert proc.stdout is not None
            try:
                while True:
                    raw = proc.stdout.read(FRAME_BYTES)
                    if not raw or len(raw) < FRAME_BYTES:
                        break
                    pcm = np.frombuffer(raw, dtype=np.int16)
                    yield pcm.astype(np.float32) / 32768.0
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()
            return

    # Windows / macOS / Linux fallback via sounddevice
    try:
        import sounddevice as sd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "No microphone capture backend found. On Linux ensure pipewire/pulseaudio/alsa "
            "(pw-record/parec/arecord) is available; on Windows/macOS run: pip install sounddevice"
        ) from exc

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SAMPLES,
    ) as stream:
        while True:
            data, _overflow = stream.read(FRAME_SAMPLES)
            yield data[:, 0].copy()


def _is_media_playing(os_name: str) -> bool:
    """Detect if external media (Spotify/VLC/video) is actively RUNNING on speakers."""
    if os_name != "linux" or not shutil.which("pactl"):
        return False
    try:
        res = subprocess.run(
            ["pactl", "list", "sink-inputs"],
            capture_output=True,
            text=True,
            timeout=0.5,
        )
        # Only suppress if a non-corked RUNNING audio stream is actively playing
        blocks = res.stdout.split("Sink Input #")[1:]
        for blk in blocks:
            if "Corked: no" in blk and "State: RUNNING" in blk:
                return True
        return False
    except Exception:
        return False


def _is_jarvis_health(body: Any) -> bool:
    return (
        isinstance(body, dict)
        and body.get("status") == "ok"
        and "tools_count" in body
        and "sound_profile" in body
    )


def _is_backend_calibrating(settings: JarvisSettings) -> bool:
    """Return True if ANY JARVIS instance or the shared lock file currently has calibration lock active."""
    lock_file = settings.data_dir / "sound_calibrating.until"
    try:
        if lock_file.exists():
            until = float(lock_file.read_text(encoding="utf-8").strip() or "0")
            if time.time() < until:
                return True
    except Exception:
        pass

    for port in range(settings.port, settings.port + 10):
        url = f"http://{settings.host}:{port}"
        try:
            r = httpx.get(f"{url}/api/health", timeout=0.35)
            if r.status_code == 200:
                body = r.json()
                if _is_jarvis_health(body) and body.get("sound_calibrating"):
                    return True
        except Exception:
            continue
    return False


def _find_running_jarvis(settings: JarvisSettings) -> tuple[str | None, int]:
    """Return (base_url, active_hud_clients) for an active JARVIS backend (preferring active HUD clients)."""
    fallback: tuple[str | None, int] = (None, 0)
    for port in range(settings.port, settings.port + 10):
        url = f"http://{settings.host}:{port}"
        try:
            r = httpx.get(f"{url}/api/health", timeout=0.4)
            if r.status_code == 200:
                body = r.json()
                if _is_jarvis_health(body):
                    clients = int(body.get("active_hud_clients") or 0)
                    if clients > 0:
                        return url, clients
                    if fallback[0] is None:
                        fallback = (url, 0)
        except Exception:
            continue
    return fallback


def _find_running_jarvis_url(settings: JarvisSettings) -> str | None:
    url, _ = _find_running_jarvis(settings)
    return url


def _resolve_gui_env(os_name: str) -> dict[str, str]:
    """Fetch fresh desktop GUI environment vars (especially XAUTHORITY / WAYLAND_DISPLAY after reboot)."""
    import glob

    env = dict(os.environ)
    if os_name != "linux":
        return env

    uid = os.getuid() if hasattr(os, "getuid") else 1000
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{uid}/bus")

    gui_keys = (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_SESSION_TYPE",
        "XDG_CURRENT_DESKTOP",
        "XDG_SESSION_DESKTOP",
        "GNOME_SETUP_DISPLAY",
    )
    if shutil.which("systemctl"):
        try:
            out = subprocess.check_output(
                ["systemctl", "--user", "show-environment"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            for line in out.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k in gui_keys and v:
                        env[k] = v
        except Exception:
            pass

    env.setdefault("DISPLAY", ":0")
    env.setdefault("WAYLAND_DISPLAY", "wayland-0")
    xauth = env.get("XAUTHORITY", "")
    if not xauth or not Path(xauth).exists():
        rt_dir = env["XDG_RUNTIME_DIR"]
        cands = sorted(
            glob.glob(f"{rt_dir}/.mutter-Xwaylandauth.*"),
            key=os.path.getmtime,
            reverse=True,
        )
        if cands:
            env["XAUTHORITY"] = cands[0]
        elif (Path.home() / ".Xauthority").exists():
            env["XAUTHORITY"] = str(Path.home() / ".Xauthority")
    return env


def _open_hud_window(url: str, settings: JarvisSettings, compact: bool = False) -> None:
    candidates = [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "brave-browser",
        "microsoft-edge",
        "msedge",
        "chrome",
    ]
    resolved_bins: list[str] = []
    for bin_name in candidates:
        p = shutil.which(bin_name)
        if p:
            resolved_bins.append(p)
    if settings.os_name == "macos":
        for mp in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ):
            if Path(mp).exists():
                resolved_bins.append(mp)
    elif settings.os_name == "windows":
        for ek in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(ek, "")
            if not base:
                continue
            for rel in (
                r"Google\Chrome\Application\chrome.exe",
                r"Microsoft\Edge\Application\msedge.exe",
                r"BraveSoftware\Brave-Browser\Application\brave.exe",
            ):
                wp = Path(base) / rel
                if wp.exists():
                    resolved_bins.append(str(wp))

    hud_profile = settings.data_dir / "hud_app_profile"
    hud_profile.mkdir(parents=True, exist_ok=True)
    gui_env = _resolve_gui_env(settings.os_name)

    for path in resolved_bins:
        # Dedicated --user-data-dir keeps JARVIS isolated, suppresses Chrome nag popups,
        # and --start-maximized preserves native OS Minimize / Maximize / Close titlebar buttons!
        args = [
            path,
            f"--user-data-dir={hud_profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--noerrdialogs",
            "--disable-infobars",
            "--disable-component-update",
            "--check-for-update-interval=31536000",
            "--simulate-outdated-no-au=Tue, 31 Dec 2099 23:59:59 GMT",
            "--autoplay-policy=no-user-gesture-required",
            "--class=jarvis-os",
            f"--app={url}",
        ]
        if settings.os_name == "linux":
            args.append("--ozone-platform-hint=auto")
        if compact:
            args.append("--window-size=760,640")
        else:
            args.append("--start-maximized")
        popen_kw: dict[str, Any] = {
            "env": gui_env,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            popen_kw["start_new_session"] = True
        else:
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(args, **popen_kw)
        time.sleep(0.35)
        if proc.poll() is None or proc.returncode == 0:
            return
    if settings.os_name == "linux" and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", url], env=gui_env, start_new_session=True)
        return
    webbrowser.open(url)


def summon_jarvis_hud(
    settings: JarvisSettings,
    compact: bool = False,
    autolive: bool = True,
) -> str:
    """Ensure the JARVIS backend is running; wake existing HUD or open a new fullscreen HUD."""
    base_url, active_clients = _find_running_jarvis(settings)
    # Already-open HUD guard: wake existing HUD via /api/wake instead of opening a duplicate window!
    if base_url and active_clients > 0:
        try:
            r = httpx.post(f"{base_url}/api/wake", timeout=1.0)
            if r.status_code == 200:
                body = r.json()
                if body.get("suppressed"):
                    return f"{base_url} (suppressed: {body['suppressed']})"
                if body.get("notified", 0) > 0:
                    return f"{base_url} (woke existing HUD)"
        except Exception:
            pass

    if base_url is None:
        jarvis_bin = Path(sys.executable).parent / ("jarvis.exe" if settings.os_name == "windows" else "jarvis")
        cmd = (
            [str(jarvis_bin), "ui", "--no-open"]
            if jarvis_bin.exists()
            else [sys.executable, "-m", "jarvis.cli", "ui", "--no-open"]
        )
        popen_kw2: dict[str, Any] = {
            "env": _resolve_gui_env(settings.os_name),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            popen_kw2["start_new_session"] = True
        else:
            popen_kw2["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(cmd, **popen_kw2)
        deadline = time.time() + 14.0
        while time.time() < deadline:
            base_url = _find_running_jarvis_url(settings)
            if base_url:
                break
            time.sleep(0.35)
        if base_url is None:
            base_url = f"http://{settings.host}:{settings.port}"

    qs_parts = []
    if compact:
        qs_parts.append("compact=1")
    if autolive:
        qs_parts.append("autolive=1")
    target = f"{base_url}/?{'&'.join(qs_parts)}" if qs_parts else base_url
    _open_hud_window(target, settings=settings, compact=compact)
    return target


def _systemd_service_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / "jarvis-wake.service"


def install_autostart(settings: JarvisSettings, claps_only: bool = False, start_now: bool = True) -> Path:
    """Register `jarvis wake-daemon` as a persistent systemd --user service on Linux (or Startup on Windows)."""
    jarvis_bin = Path(sys.executable).parent / ("jarvis.exe" if settings.os_name == "windows" else "jarvis")
    exec_cmd = f'"{jarvis_bin}" wake-daemon' if jarvis_bin.exists() else f'"{sys.executable}" -m jarvis.cli wake-daemon'
    if claps_only:
        exec_cmd += " --claps-only"

    if settings.os_name == "windows":
        startup_dir = Path(os.environ.get("APPDATA", str(Path.home()))) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        startup_dir.mkdir(parents=True, exist_ok=True)
        bat = startup_dir / "jarvis-wake-daemon.bat"
        bat.write_text(f'@echo off\nstart "" /B {exec_cmd}\n', encoding="utf-8")
        return bat

    # Linux: prefer systemd --user service (true always-on background daemon with auto-restart)
    if shutil.which("systemctl"):
        service_path = _systemd_service_path()
        service_path.parent.mkdir(parents=True, exist_ok=True)
        project_dir = Path(__file__).resolve().parent.parent
        exec_start = f"{jarvis_bin} wake-daemon" if jarvis_bin.exists() else f"{sys.executable} -m jarvis.cli wake-daemon"
        if claps_only:
            exec_start += " --claps-only"

        env_lines = []
        for var in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
            val = os.environ.get(var)
            if val:
                env_lines.append(f'Environment="{var}={val}"')
        env_block = "\n".join(env_lines)

        service_path.write_text(
            "[Unit]\n"
            "Description=JARVIS OS Always-On Wake Daemon (Double-Clap, Hey Jarvis & Finger-Snap)\n"
            "After=graphical-session.target pipewire.service pulseaudio.service\n\n"
            "[Service]\n"
            "Type=simple\n"
            f"WorkingDirectory={project_dir}\n"
            f"{env_block}\n"
            f"ExecStart={exec_start}\n"
            "Restart=on-failure\n"
            "RestartSec=3\n\n"
            "[Install]\n"
            "WantedBy=default.target\n",
            encoding="utf-8",
        )
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "--user", "enable", "jarvis-wake.service"], check=False)
        if start_now:
            subprocess.run(["systemctl", "--user", "restart", "jarvis-wake.service"], check=False)
        return service_path

    # Fallback XDG desktop autostart
    autostart_dir = Path.home() / ".config" / "autostart"
    autostart_dir.mkdir(parents=True, exist_ok=True)
    desktop_file = autostart_dir / "jarvis-wake-daemon.desktop"
    desktop_file.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=JARVIS OS Wake Daemon\n"
        "Comment=Hands-free double-clap and Hey Jarvis wake launcher\n"
        f"Exec={exec_cmd}\n"
        "Terminal=false\n"
        "X-GNOME-Autostart-enabled=true\n",
        encoding="utf-8",
    )
    return desktop_file


def uninstall_autostart(settings: JarvisSettings) -> bool:
    removed = False
    if settings.os_name == "windows":
        target = Path(os.environ.get("APPDATA", str(Path.home()))) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "jarvis-wake-daemon.bat"
        if target.exists():
            target.unlink()
            removed = True
        return removed

    service_path = _systemd_service_path()
    if service_path.exists():
        if shutil.which("systemctl"):
            subprocess.run(["systemctl", "--user", "disable", "--now", "jarvis-wake.service"], check=False)
        service_path.unlink()
        if shutil.which("systemctl"):
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        removed = True

    desktop = Path.home() / ".config" / "autostart" / "jarvis-wake-daemon.desktop"
    if desktop.exists():
        desktop.unlink()
        removed = True
    return removed


def service_status() -> str:
    if not shutil.which("systemctl"):
        return "systemctl unavailable on this OS."
    res = subprocess.run(
        ["systemctl", "--user", "status", "jarvis-wake.service", "--no-pager", "-n", "12"],
        capture_output=True,
        text=True,
    )
    return (res.stdout or res.stderr).strip()


def run_wake_daemon(
    settings: JarvisSettings,
    claps_only: bool = False,
    compact: bool = False,
    cooldown_s: float = 8.0,
    on_status: Callable[[str], None] | None = None,
) -> None:
    """Run the always-on Double-Clap + 'Hey Jarvis' OS wake listener loop."""
    log = on_status or print
    sound_profile = SoundProfileManager(settings)
    yamnet = YamnetAudioClassifier(settings, auto_download=True)
    clap_detector = DoubleClapDetector(sound_profile=sound_profile, yamnet=yamnet)
    snap_detector = FingerSnapDetector(sound_profile=sound_profile, yamnet=yamnet)
    if sound_profile.status()["calibrated"]:
        log("Loaded personalized acoustic profile (~/.jarvis-os/sound_profile.json).")
    if yamnet.available:
        log("Loaded 3-class Stage-2 audio verifier (CLAP / SNAP / NOISE, ~5.5ms CPU).")
    else:
        log("YAMNet ONNX unavailable — running personal DSP profile + spectral gates.")

    # Load local English-only Parakeet v2 / Whisper for wake-word detection unless --claps-only
    stt_engine = None
    filter_en = None
    if not claps_only:
        from jarvis.server import LocalWhisperSTT, filter_english_only

        filter_en = filter_english_only
        stt = LocalWhisperSTT(settings)
        if stt.is_available:
            log(f"Loading local wake-word engine ({stt.active_model_label})...")
            stt.warmup()
            stt_engine = stt
            log(f"Ready ({stt.active_model_label}): Double-Clap / 'Hey Jarvis' to wake • Finger Snap to sleep!")
        else:
            log("Local STT unavailable — running Double-Clap & Finger-Snap triggers.")
    else:
        log("Claps/Snap mode active (ultra-low memory): Double-Clap to wake • Finger Snap to sleep!")

    last_summon_at = 0.0
    last_sleep_at = 0.0
    last_media_check = 0.0
    stt_suppress_until_ms = 0.0
    media_playing = False
    is_calibrating = False
    pre_roll: deque[np.ndarray] = deque(maxlen=10)  # 300ms pre-roll so first syllable is never clipped!
    speech_frames: list[np.ndarray] = []
    voiced_frame_count = 0
    in_speech = False
    speech_start_ms = 0.0
    last_voice_ms = 0.0
    pad_zeros = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)

    for frame in iter_mic_frames_f32(settings.os_name):
        now_s = time.monotonic()
        now_ms = now_s * 1000.0

        # Refresh speaker media check, calibration lock & hot-reload sound profile every 2.0s
        if (now_s - last_media_check) >= 2.0:
            last_media_check = now_s
            media_playing = _is_media_playing(settings.os_name)
            is_calibrating = _is_backend_calibrating(settings)
            if sound_profile.reload_if_changed():
                log("Hot-reloaded updated personal sound profile!")
        if is_calibrating:
            # Complete silence during Personal Acoustic Calibration — never wake, sleep, or dismiss!
            speech_frames.clear()
            in_speech = False
            continue
        sens_mult = 1.65 if media_playing else 1.0

        # 1. Double-Clap check (wakes & opens JARVIS HUD)
        clap_event = clap_detector.process_frame(frame, now_ms, sensitivity_mult=sens_mult)
        if clap_detector._in_peak or clap_event == "clap1":
            # A clap is a percussive transient, never speech — clear any buffered audio so STT doesn't hear "AAA"/"Uh"!
            speech_frames.clear()
            voiced_frame_count = 0
            in_speech = False
            stt_suppress_until_ms = now_ms + 750.0
        if clap_event == "clap1":
            extra = f" ({clap_detector.last_decision.summary()})" if clap_detector.last_decision else ""
            log(f"Clap 1/2 heard...{extra}")
        elif clap_event == "double_clap":
            stt_suppress_until_ms = now_ms + 1200.0
            voiced_frame_count = 0
            if (now_s - last_summon_at) >= cooldown_s and not _is_backend_calibrating(settings):
                last_summon_at = now_s
                speech_frames.clear()
                in_speech = False
                extra = f" [{clap_detector.last_decision.summary()}]" if clap_detector.last_decision else ""
                log(f"DOUBLE-CLAP DETECTED — Summoning JARVIS HUD (Live Voice)!{extra}")
                url = summon_jarvis_hud(settings, compact=compact, autolive=True)
                log(f"Launched: {url}")
            continue

        # 2. Single Finger-Snap check (puts active JARVIS HUD to sleep & dismisses fullscreen window)
        if clap_event != "clap1" and (now_s - last_summon_at) >= 2.0 and (now_s - last_sleep_at) >= 2.5:
            snapped = snap_detector.process_frame(frame, now_ms, sensitivity_mult=sens_mult)
            if snap_detector._in_snap or snapped:
                speech_frames.clear()
                voiced_frame_count = 0
                in_speech = False
                stt_suppress_until_ms = now_ms + 700.0
            if snapped:
                if _is_backend_calibrating(settings):
                    is_calibrating = True
                    log("Finger snap ignored (sound calibration active).")
                    continue
                running_url = _find_running_jarvis_url(settings)
                if running_url:
                    try:
                        r = httpx.post(f"{running_url}/api/sleep", timeout=1.0)
                        body = r.json() if r.status_code == 200 else {}
                        if body.get("suppressed"):
                            is_calibrating = True
                            log("Finger snap ignored (sound calibration active).")
                            continue
                        notified = int(body.get("notified", 0) or 0)
                        if notified > 0:
                            last_sleep_at = now_s
                            extra = f" [{snap_detector.last_decision.summary()}]" if snap_detector.last_decision else ""
                            log(f"FINGER SNAP DETECTED — Putting JARVIS to sleep & dismissing HUD.{extra}")
                            continue
                        # Fallback: only dismiss window if NOT calibrating and no active WS client
                        d = httpx.post(f"{running_url}/api/hud/dismiss", timeout=1.0)
                        if d.status_code == 200:
                            d_body = d.json()
                            if d_body.get("suppressed"):
                                is_calibrating = True
                                continue
                            if d_body.get("closed", 0) > 0:
                                last_sleep_at = now_s
                                log("FINGER SNAP DETECTED — Closed JARVIS HUD window.")
                                continue
                    except Exception:
                        pass

        # 3. Energy-gated Wake-Word check ("Hey Jarvis") with 300ms pre-roll & silence padding
        if stt_engine is None:
            continue
        if now_ms < stt_suppress_until_ms:
            pre_roll.clear()
            continue

        rms = float(np.sqrt(np.mean(frame * frame)))
        peak_f = float(np.max(np.abs(frame)))
        crest_f = (peak_f / rms) if rms > 1e-4 else 1.0
        voice_thresh = max(0.014, clap_detector.room_floor * 2.1 + 0.008)

        # Ignore sharp percussive spikes (claps/snaps/desk taps have high crest factor >= 2.8)
        is_percussive = crest_f >= 2.8 and peak_f >= 0.14
        if is_percussive:
            if not in_speech or voiced_frame_count < 4:
                speech_frames.clear()
                voiced_frame_count = 0
                in_speech = False
                stt_suppress_until_ms = now_ms + 350.0
                continue

        if rms >= voice_thresh:
            last_voice_ms = now_ms
            voiced_frame_count += 1
            if not in_speech:
                in_speech = True
                speech_start_ms = now_ms
                speech_frames = list(pre_roll) + [frame]
            else:
                speech_frames.append(frame)
                if (now_ms - speech_start_ms) > 3600:
                    in_speech = False
                    voiced_frame_count = 0
                    speech_frames.clear()
        else:
            pre_roll.append(frame)
            if in_speech:
                speech_frames.append(frame)
                if (now_ms - last_voice_ms) >= 420:
                    in_speech = False
                    dur_ms = now_ms - speech_start_ms
                    n_voiced = voiced_frame_count
                    voiced_frame_count = 0
                    # Require >= 350ms total AND >= 6 voiced 30ms frames (180ms real speech) so claps/coughs never hit STT
                    if 350 <= dur_ms <= 3600 and n_voiced >= 6 and (now_s - last_summon_at) >= cooldown_s:
                        # Pad 250ms silence on both ends — dramatically boosts Parakeet accuracy on short wake words!
                        audio_np = np.concatenate([pad_zeros, *speech_frames, pad_zeros])
                        speech_frames.clear()
                        try:
                            if stt_engine.settings.stt_backend == "parakeet" and stt_engine.has_parakeet:
                                raw_out = stt_engine._ensure_parakeet().recognize(audio_np, sample_rate=SAMPLE_RATE)
                                heard = (raw_out if isinstance(raw_out, str) else " ".join(raw_out)).strip()
                            else:
                                segs, _ = stt_engine._ensure_whisper().transcribe(
                                    audio_np,
                                    language=stt_engine.settings.whisper_language or "en",
                                    beam_size=1,
                                    initial_prompt="Hey Jarvis",
                                )
                                heard = " ".join(s.text.strip() for s in segs).strip()
                            if filter_en is not None:
                                heard = filter_en(heard)
                            # Drop clap/breath hallucinations ("A", "AAA", "Uh", "Ha", "Oh", "Hm")
                            if heard and not re.match(r"^(?:a+|u+h+|h+a+|e+r+|h+m+|o+h+|m+m+|u+m+)[.!?, ]*$", heard, re.I):
                                log(f'[heard] "{heard}"')
                                if matches_wake_word(heard) and not _is_backend_calibrating(settings):
                                    last_summon_at = now_s
                                    log(f'WAKE WORD DETECTED ("{heard}") — Summoning JARVIS HUD!')
                                    url = summon_jarvis_hud(settings, compact=compact, autolive=True)
                                    log(f"Launched: {url}")
                        except Exception as exc:
                            log(f"Wake STT error: {exc}")
                    else:
                        speech_frames.clear()

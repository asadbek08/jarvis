"""FastAPI + WebSocket local backend serving the Jarvis HUD, REST API, and live agent stream."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import psutil
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from jarvis.audio import SoundProfileManager
from jarvis.config import JarvisSettings, _PROJECT_ENV_FILE, default_data_dir, load_settings
from jarvis.core.agent import JarvisAgent
from jarvis.core.memory import MemoryStore
from jarvis.core.scheduler import AutomationScheduler, register_scheduler_tools
from jarvis.core.skills import SkillManager
from jarvis.llm.brain_router import SubscriptionBrainManager
from jarvis.llm.openrouter_pool import OpenRouterFreePool, parse_provider_and_model, route_for_model
from jarvis.security import FaceAuthManager
from jarvis.tools import BrowserSessionManager, build_default_registry
from jarvis.tools.gmail_oauth import GmailOAuthManager
from jarvis.tools.system_tools import read_hardware_sensors


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    pinned_model: str | None = None
    speed_mode: str | None = None
    brain_mode: str | None = None


class MemoryRequest(BaseModel):
    key: str
    value: str


class ScheduleCreateRequest(BaseModel):
    name: str
    prompt: str
    cron_expression: str = ""
    delay_seconds: int = 0
    interval_minutes: int = 0
    max_runs: int = 0


class InternalToolRequest(BaseModel):
    tool: str
    arguments: dict[str, Any] = {}
    session_id: str = "default"


class SessionCreateRequest(BaseModel):
    title: str = "New Session"
    session_id: str | None = None


class SessionRenameRequest(BaseModel):
    title: str


class ModeRequest(BaseModel):
    execution_mode: str


class BudgetModeRequest(BaseModel):
    budget_mode: str
    daily_budget_usd: float | None = None


class TTSRequest(BaseModel):
    text: str
    voice: str | None = None


class FaceEnrollRequest(BaseModel):
    images: list[str]
    owner_name: str = "Sir"
    pin: str = ""


class FaceVerifyRequest(BaseModel):
    image: str


class PinVerifyRequest(BaseModel):
    pin: str


class SkillToggleRequest(BaseModel):
    name: str
    enabled: bool


class SkillInstallRequest(BaseModel):
    repo: str
    subpath: str
    name: str | None = None
    category: str = "general"


class BrainConfigRequest(BaseModel):
    brain_mode: str | None = None
    preferred_deep_provider: str | None = None
    provider_models: dict[str, str] | None = None


class BrainProviderRequest(BaseModel):
    provider: str


class ApiKeysSetupRequest(BaseModel):
    openrouter_api_key: str | None = None
    groq_api_key: str | None = None
    cerebras_api_key: str | None = None
    ollama_base_url: str | None = None
    verify: bool = True


class SetupOpenUrlRequest(BaseModel):
    url: str


_SETUP_URL_ALLOWLIST = {
    "https://openrouter.ai/keys",
    "https://console.groq.com/keys",
    "https://cloud.cerebras.ai",
    "https://ollama.com/download",
}


class EmailConfigRequest(BaseModel):
    email_address: str
    email_password: str
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587


class GmailOAuthClientRequest(BaseModel):
    raw_json: str = ""
    client_id: str = ""
    client_secret: str = ""


class EmailNormalBrowserRequest(BaseModel):
    target: str = "apppasswords"


class TelegramBotConfigRequest(BaseModel):
    bot_token: str
    chat_id: str = ""


class PortalConnectRequest(BaseModel):
    url: str


_NORMAL_BROWSER_TARGETS: dict[str, str] = {
    "apppasswords": "https://myaccount.google.com/apppasswords",
    "gcosc": "https://g.co/sc",
    "security": "https://myaccount.google.com/security",
}


def _close_external_profile_browsers(profile_dir: Path) -> int:
    """Gracefully close external Chrome windows using JARVIS's browser_profile so cookies flush and Playwright can attach."""
    import time as _time
    import psutil

    target_arg = f"--user-data-dir={profile_dir}"
    procs: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = proc.info.get("cmdline") or []
            if any(target_arg == a or a.startswith(target_arg) for a in cmd) and not any(
                a.startswith("--type=") for a in cmd
            ):
                procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    for proc in procs:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if procs:
        psutil.wait_procs(procs, timeout=2.5)
        _time.sleep(0.25)
    return len(procs)


def _open_url_in_personal_browser(url: str, os_name: str) -> str:
    """Open a URL in the user's real personal browser (never inside JARVIS's isolated hud_app_profile)."""
    import shutil
    import subprocess
    import webbrowser

    clean_env = {k: v for k, v in os.environ.items() if k != "CHROME_USER_DATA_DIR"}
    if os_name == "linux":
        default_desktop = ""
        try:
            res = subprocess.run(
                ["xdg-settings", "get", "default-web-browser"],
                capture_output=True,
                text=True,
                timeout=2.0,
                env=clean_env,
            )
            default_desktop = (res.stdout or "").strip().lower()
        except Exception:
            pass

        # If default browser is Chrome/Brave/Edge, launch with --new-window and NO --user-data-dir
        # so it opens in the user's real personal profile (~/.config/google-chrome) right above the HUD.
        preferred_bins: list[str] = []
        if "brave" in default_desktop:
            preferred_bins.append("brave-browser")
        elif "firefox" in default_desktop:
            preferred_bins.append("firefox")
        elif "edge" in default_desktop:
            preferred_bins.extend(["microsoft-edge", "msedge"])
        else:
            preferred_bins.extend(["google-chrome", "google-chrome-stable"])

        for bname in preferred_bins:
            bpath = shutil.which(bname)
            if bpath:
                args = [bpath, "--new-window", url] if "firefox" not in bname else [bpath, "-new-window", url]
                subprocess.Popen(
                    args,
                    start_new_session=True,
                    env=clean_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return bname

        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen(
                [opener, url],
                start_new_session=True,
                env=clean_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return "xdg-open"

    webbrowser.open(url)
    return "webbrowser"


def _upsert_env_vars(env_path: Path, updates: dict[str, str]) -> None:
    """Safely update or append KEY=VALUE pairs in the project .env file without disturbing other settings."""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    written: set[str] = set()
    new_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if "=" in stripped and not stripped.startswith("#"):
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                written.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in written:
            new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")


def _mask_key(val: str) -> str:
    v = (val or "").strip()
    if not v or v == "sk-or-v1-your-key-here":
        return ""
    if len(v) > 14:
        return f"{v[:8]}...{v[-4:]}"
    return "configured"


def _target_env_file(settings: JarvisSettings) -> Path:
    if getattr(sys, "frozen", False):
        return settings.data_dir / ".env"
    if settings.data_dir.resolve() == default_data_dir().resolve():
        return _PROJECT_ENV_FILE
    return settings.data_dir / ".env"


def _clean_text_for_speech(text: str) -> str:
    """Strip Markdown, tables, code blocks, and HUD directives so JARVIS speaks crisp natural English."""
    s = re.sub(r"::jarvis-(?:study|visual)\{[^\n]*\}", "", text)
    s = re.sub(r"```[\s\S]*?```", " I have placed the code in the workspace. ", s)
    # Remove Markdown tables & horizontal rules (keep the concise prose lead-in for voice!)
    had_table = bool(re.search(r"(?m)^\s*\|.*\|\s*$", s))
    s = re.sub(r"(?m)^\s*\|.*\|\s*$", "", s)
    s = re.sub(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", "", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\((?:https?|file)://[^\s)]+\)", r"\1", s)
    s = re.sub(r"(?:https?|file)://\S+", "", s)
    s = re.sub(r"[#*_>~|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if had_table and not s:
        return "Details are on the HUD, sir."
    # Cap spoken summary cleanly at a natural sentence boundary (~380 chars) so TTS never drones on
    if len(s) > 380:
        cut = s[:380]
        last_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        if last_end >= 100:
            s = cut[: last_end + 1].strip()
        else:
            s = cut.rstrip(" ,;:-") + "."
    return s


_WHISPER_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks for watching", "thanks for watching.",
    "you", "bye", "bye.", "subtitles by", "amara.org",
}


_NON_ENGLISH_SCRIPT_RE = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0600-\u06FF"
    r"\u0900-\u097F\u0E00-\u0E7F\u10A0-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)


def filter_english_only(text: str) -> str:
    """Keep strictly English Latin-script speech transcripts; drop non-English scripts and noise."""
    s = (text or "").strip()
    if not s:
        return ""
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2026", "...")
    )
    # Reject any transcript containing Cyrillic, Arabic, CJK, Korean, Greek, Hebrew, Hindi, Thai, etc.
    if _NON_ENGLISH_SCRIPT_RE.search(s):
        return ""
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return ""
    ascii_letters = sum(1 for ch in letters if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    # Reject transcripts dominated by non-English accented letters
    if (ascii_letters / len(letters)) < 0.9:
        return ""
    return s


class LocalWhisperSTT:
    """Fast English-only local Speech-to-Text: NVIDIA Parakeet TDT v2 (primary) + faster-whisper (fallback)."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self._parakeet: Any = None
        self._whisper: Any = None
        self._loaded_whisper_name: str = ""
        self._project_vocab_cache: str | None = None

    def _get_project_vocab(self) -> str:
        if self._project_vocab_cache is not None:
            return self._project_vocab_cache
        names: list[str] = []
        root = Path.home() / "Projects"
        if root.exists():
            try:
                seen: set[str] = set()
                for dirpath, dirnames, _ in os.walk(root):
                    rel_depth = Path(dirpath).relative_to(root).parts
                    if len(rel_depth) >= 3:
                        dirnames[:] = []
                        continue
                    dirnames[:] = [
                        d for d in dirnames
                        if not d.startswith(".") and d not in ("node_modules", ".venv", "venv", "__pycache__", "dist", "build")
                    ]
                    for d in dirnames:
                        if d not in seen:
                            seen.add(d)
                            names.append(d)
                            if len(names) >= 24:
                                break
                    if len(names) >= 24:
                        break
            except OSError:
                pass
        self._project_vocab_cache = ", ".join(names)
        return self._project_vocab_cache

    @property
    def has_parakeet(self) -> bool:
        try:
            import onnx_asr  # noqa: F401

            return True
        except ImportError:
            return False

    @property
    def has_whisper(self) -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False

    @property
    def is_available(self) -> bool:
        return self.has_parakeet or self.has_whisper

    @property
    def active_model_label(self) -> str:
        if self.settings.stt_backend == "parakeet" and self.has_parakeet:
            return "Parakeet v2 (EN)" if "v2" in self.settings.parakeet_model else "Parakeet v3"
        if self.has_whisper:
            return f"Whisper {self.settings.whisper_model} (EN)"
        return "Parakeet v2 (EN)" if self.has_parakeet else "Unavailable"

    def _ensure_parakeet(self) -> Any:
        if self._parakeet is not None:
            return self._parakeet
        import onnx_asr  # type: ignore
        import onnxruntime as ort  # type: ignore

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, max(2, (os.cpu_count() or 4) // 2))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._parakeet = onnx_asr.load_model(
            self.settings.parakeet_model or "nemo-parakeet-tdt-0.6b-v2",
            quantization="int8",
            sess_options=opts,
        )
        return self._parakeet

    def _ensure_whisper(self, model_name: str | None = None) -> Any:
        target = (model_name or self.settings.whisper_model or "small").strip()
        if self._whisper is not None and self._loaded_whisper_name == target:
            return self._whisper
        from faster_whisper import WhisperModel  # type: ignore

        threads = min(8, max(2, (os.cpu_count() or 4) // 2))
        try:
            self._whisper = WhisperModel(
                target,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                local_files_only=True,
            )
        except Exception:
            self._whisper = WhisperModel(
                target,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
            )
        self._loaded_whisper_name = target
        return self._whisper

    def warmup(self) -> None:
        try:
            if self.settings.stt_backend == "parakeet" and self.has_parakeet:
                self._ensure_parakeet()
            elif self.has_whisper:
                self._ensure_whisper()
        except Exception:
            pass

    def _decode_to_16k_float32(self, path: str) -> Any:
        """Decode WebM/Opus/MP3/WAV to 16kHz mono float32 numpy array (compatible with all PyAV versions)."""
        import numpy as np  # type: ignore

        try:
            import av  # type: ignore

            resampler = av.audio.resampler.AudioResampler(
                format="s16", layout="mono", rate=16000
            )
            chunks: list[bytes] = []
            with av.open(path, mode="r") as container:
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        chunks.append(resampled.to_ndarray().tobytes())
                for resampled in resampler.resample(None):
                    chunks.append(resampled.to_ndarray().tobytes())
            pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)
            return pcm.astype(np.float32) / 32768.0
        except Exception:
            import shutil
            import subprocess

            ff = shutil.which("ffmpeg")
            if not ff:
                raise
            out = subprocess.check_output(
                [ff, "-nostdin", "-i", path, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                stderr=subprocess.DEVNULL,
            )
            return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        suffix: str = ".webm",
        extra_vocab: str = "",
        model_name: str | None = None,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            audio_np = self._decode_to_16k_float32(tmp_path)
            if len(audio_np) < 1600:
                return "", round((time.perf_counter() - t0) * 1000.0, 1)

            use_parakeet = (
                (model_name is None or "parakeet" in model_name.lower())
                and self.settings.stt_backend == "parakeet"
                and self.has_parakeet
            )
            if use_parakeet:
                model = self._ensure_parakeet()
                raw_out = model.recognize(audio_np, sample_rate=16000)
                text = (raw_out if isinstance(raw_out, str) else " ".join(raw_out)).strip()
            else:
                model = self._ensure_whisper(model_name)
                base_vocab = (
                    "JARVIS, NVIDIA, NVDA, GitHub, Telegram, Gmail, Anki, flashcards, MCQs, "
                    "OpenRouter, Ollama, Claude, ChatGPT, Gemini, Python, FastAPI, Docker, Linux"
                )
                proj_vocab = self._get_project_vocab()
                merged_extra = ", ".join(p for p in (proj_vocab, extra_vocab) if p)
                prompt = f"{base_vocab}, {merged_extra}"[:480] if merged_extra else base_vocab
                segments, _info = model.transcribe(
                    audio_np,
                    language=self.settings.whisper_language or "en",
                    beam_size=1,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                    condition_on_previous_text=False,
                    initial_prompt=prompt,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        text = filter_english_only(text)
        low = text.lower().strip()
        if (
            low in _WHISPER_HALLUCINATIONS
            or (len(low) <= 2 and low not in ("hi", "no", "ok"))
            or re.match(r"^(?:a+|u+h+|h+a+|e+r+|h+m+|o+h+|m+m+|u+m+)[.!?, ]*$", low)
        ):
            text = ""
        elif text:
            # Clean up common voice-STT phonetic slips for tech/brand names (Parakeet EN)
            for pat, repl in (
                (r"\b(nvdia|navidia|envidia|in media)\b(?=\s+(stock|share|price|right now|today|usd))", "NVIDIA"),
                (r"(?<=how much is )\bin media\b", "NVIDIA"),
                (r"\b(jamie knight|gemina|jemini)\b", "Gemini"),
                (r"\b(jarways|jarvix|jarvus|charvis)\b", "Jarvis"),
            ):
                text = re.sub(pat, repl, text, flags=re.IGNORECASE)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return text, latency_ms


class JarvisRuntime:
    def __init__(self, settings: JarvisSettings | None = None) -> None:
        self.settings = settings or load_settings()
        self.started_at = time.time()
        self.llm_pool = OpenRouterFreePool(self.settings)
        self.memory = MemoryStore(self.settings.db_path)
        self.stt = LocalWhisperSTT(self.settings)
        self.face_auth = FaceAuthManager(self.settings)
        self.skill_manager = SkillManager(self.settings)
        self.sound_profile = SoundProfileManager(self.settings)
        self.brain_manager = SubscriptionBrainManager(self.settings)
        self.gmail_oauth = GmailOAuthManager(self.settings)
        self.registry, self.browser_manager, self.app_manager = build_default_registry(
            self.settings, self.llm_pool, memory=self.memory, gmail_oauth=self.gmail_oauth
        )
        self.bridge_token = secrets.token_urlsafe(32)
        self.bridge_url = f"http://127.0.0.1:{self.settings.port}"
        try:
            self.settings.data_dir.mkdir(parents=True, exist_ok=True)
            bridge_auth_path = self.settings.data_dir / ".bridge_auth.json"
            bridge_auth_path.write_text(
                json.dumps({"url": self.bridge_url, "token": self.bridge_token}),
                encoding="utf-8",
            )
            os.chmod(bridge_auth_path, 0o600)
        except OSError:
            pass
        self.agent = JarvisAgent(
            settings=self.settings,
            llm_pool=self.llm_pool,
            registry=self.registry,
            memory=self.memory,
            browser_manager=self.browser_manager,
            face_auth=self.face_auth,
            skill_manager=self.skill_manager,
            brain_manager=self.brain_manager,
            bridge_url=self.bridge_url,
            bridge_token=self.bridge_token,
        )

        async def _run_scheduled_prompt(job_id: str, prompt: str) -> dict[str, Any]:
            turn = await self.agent.run_turn(
                prompt,
                session_id=f"schedule:{job_id}",
                stream=False,
            )
            return {"ok": True, "reply": turn.reply, "model": turn.model_used, "steps": turn.steps_taken}

        self.scheduler = AutomationScheduler(
            settings=self.settings,
            runner=_run_scheduled_prompt,
        )
        register_scheduler_tools(self.registry, self.scheduler)

    async def startup(self) -> None:
        await self.llm_pool.refresh_models(force=False)
        await self.llm_pool.refresh_ollama_models(force=True)
        await self.llm_pool.refresh_billing(force=True)
        self.scheduler.start()
        # Pre-warm local STT in a background thread so first voice turn is instant
        if self.stt.is_available:
            asyncio.create_task(asyncio.to_thread(self.stt.warmup))

    async def shutdown(self) -> None:
        await self.scheduler.stop()
        await self.browser_manager.close()


def create_app(settings: JarvisSettings | None = None) -> FastAPI:
    import sys as _sys

    runtime = JarvisRuntime(settings=settings)
    base_ui = Path(__file__).parent / "ui"
    if not (base_ui / "index.html").exists() and getattr(_sys, "_MEIPASS", None):
        base_ui = Path(getattr(_sys, "_MEIPASS")) / "jarvis" / "ui"
    ui_html_path = base_ui / "index.html"
    ui_assets_dir = base_ui / "assets"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title="Jarvis OS API", version="0.1.0", lifespan=lifespan)
    app.state.runtime = runtime
    ws_broadcasters: set[Any] = set()

    async def _broadcast_schedule_event(ev: dict[str, Any]) -> None:
        for ws_conn in list(ws_broadcasters):
            try:
                await ws_conn.send_json(ev)
            except Exception:
                ws_broadcasters.discard(ws_conn)

    runtime.scheduler.on_notify = _broadcast_schedule_event
    cal_lock_file = runtime.settings.data_dir / "sound_calibrating.until"
    sound_calibrating_until: float = 0.0

    def _set_calibrating_until(seconds: float) -> float:
        nonlocal sound_calibrating_until
        until = time.time() + max(0.0, min(300.0, float(seconds)))
        sound_calibrating_until = until
        try:
            cal_lock_file.parent.mkdir(parents=True, exist_ok=True)
            cal_lock_file.write_text(f"{until:.3f}", encoding="utf-8")
        except OSError:
            pass
        return until

    def _is_sound_calibrating() -> bool:
        now = time.time()
        if now < sound_calibrating_until:
            return True
        try:
            if cal_lock_file.exists():
                until = float(cal_lock_file.read_text(encoding="utf-8").strip() or "0")
                return now < until
        except Exception:
            pass
        return False
    runtime.settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/outputs",
        StaticFiles(directory=str(runtime.settings.outputs_dir)),
        name="outputs",
    )

    def _require_unlocked() -> None:
        """Strictly block all private APIs & commands whenever Face ID is enrolled and locked."""
        if runtime.face_auth.is_enrolled and not runtime.face_auth.is_unlocked:
            raise HTTPException(
                status_code=403,
                detail="LOCKED: Biometric Face ID verification required.",
            )

    def _connected_subscription_models() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        brains = runtime.brain_manager.status()
        for p in brains.get("providers", {}).values():
            if not p.get("connected"):
                continue
            mid = f"subscription/{p['id']}"
            prov_label, _ = parse_provider_and_model(mid)
            route_label, route_kind = route_for_model(mid)
            short_name = p.get("selected_model_label") or "Auto (Default)"
            out.append(
                {
                    "id": mid,
                    "name": p["name"],
                    "provider": prov_label,
                    "route": route_label,
                    "route_kind": route_kind,
                    "short_name": short_name,
                    "tier": "subscription",
                    "available_models": p.get("available_models") or [],
                    "selected_model": p.get("selected_model") or "",
                    "context_length": 1000000 if p["id"] == "gemini" else 200000,
                    "supports_tools": True,
                    "supports_vision": False,
                    "supports_reasoning": True,
                    "quality_score": 120,
                    "is_free": True,
                    "prompt_price_per_m": 0.0,
                    "completion_price_per_m": 0.0,
                    "available": True,
                    "cooldown_remaining_s": 0,
                    "successes": 0,
                    "failures": 0,
                    "avg_latency_ms": 0.0,
                    "last_error": "",
                }
            )
        return out

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        # Every new HUD window / page load ALWAYS starts locked when Face ID is enrolled!
        if runtime.face_auth.is_enrolled:
            runtime.face_auth.lock()
        return ui_html_path.read_text(encoding="utf-8")

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        ico = ui_assets_dir / "favicon.ico"
        if ico.exists():
            return FileResponse(str(ico), media_type="image/x-icon")
        raise HTTPException(status_code=404, detail="favicon not found")

    @app.get("/icon-192.png")
    async def icon_192() -> Response:
        p = ui_assets_dir / "jarvis-icon-192.png"
        if p.exists():
            return FileResponse(str(p), media_type="image/png")
        raise HTTPException(status_code=404, detail="icon not found")

    @app.get("/icon-512.png")
    async def icon_512() -> Response:
        p = ui_assets_dir / "jarvis-icon-512.png"
        if p.exists():
            return FileResponse(str(p), media_type="image/png")
        raise HTTPException(status_code=404, detail="icon not found")

    @app.get("/manifest.webmanifest")
    async def web_manifest() -> JSONResponse:
        return JSONResponse(
            content={
                "name": "JARVIS OS",
                "short_name": "JARVIS",
                "start_url": "/",
                "display": "fullscreen",
                "background_color": "#030711",
                "theme_color": "#030711",
                "icons": [
                    {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
                    {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
                ],
            },
            media_type="application/manifest+json",
        )

    def _email_status() -> dict[str, Any]:
        imap_ok = bool(runtime.settings.email_address and runtime.settings.email_password)
        oauth_st = runtime.gmail_oauth.status()
        oauth_ok = bool(oauth_st["connected"])
        browser_auth = runtime.memory.all_memories().get("email_browser_auth", "")
        return {
            "configured": oauth_ok or imap_ok or bool(browser_auth),
            "oauth_client_configured": bool(oauth_st["client_configured"]),
            "oauth_client_id_preview": oauth_st["client_id_preview"],
            "oauth_connected": oauth_ok,
            "oauth_email": oauth_st["email_address"],
            "imap_configured": imap_ok,
            "browser_authenticated": bool(browser_auth),
            "email_address": oauth_st["email_address"] or runtime.settings.email_address,
            "imap_host": runtime.settings.email_imap_host,
            "imap_port": runtime.settings.email_imap_port,
            "smtp_host": runtime.settings.email_smtp_host,
            "smtp_port": runtime.settings.email_smtp_port,
            "browser_profile_dir": str(runtime.settings.browser_profile_dir),
        }

    def _telegram_status() -> dict[str, Any]:
        telethon_ok = bool(runtime.settings.telegram_api_id and runtime.settings.telegram_api_hash)
        bot_ok = bool(runtime.settings.telegram_bot_token)
        mems = runtime.memory.all_memories()
        web_ok = bool(mems.get("telegram_browser_auth"))
        if not web_ok:
            for s in runtime.memory.recent_sites(limit=25):
                if "web.telegram.org" in str(s.get("url") or "").lower():
                    web_ok = True
                    break
        mode = "telethon" if telethon_ok else ("bot" if bot_ok else ("web" if web_ok else ""))
        return {
            "configured": telethon_ok or bot_ok or web_ok,
            "mode": mode,
            "telethon_configured": telethon_ok,
            "bot_configured": bot_ok,
            "web_authenticated": web_ok,
        }

    def _portal_status() -> dict[str, Any]:
        mems = runtime.memory.all_memories()
        saved_url = mems.get("university_portal", "").strip()
        saved_title = "University Portal"
        if not saved_url:
            for s in runtime.memory.recent_sites(limit=25):
                u = str(s.get("url") or "")
                low = (u + " " + str(s.get("title") or "")).lower()
                if any(
                    k in low
                    for k in (
                        ".edu",
                        "polito.it",
                        "didattica",
                        "canvas",
                        "moodle",
                        "blackboard",
                        "studente",
                        "university",
                        "uni.",
                        ".ac.",
                    )
                ):
                    saved_url = u
                    saved_title = str(s.get("title") or "University Portal")
                    break
        return {
            "configured": bool(saved_url),
            "url": saved_url,
            "title": saved_title,
        }

    def _build_setup_status(brains_status: dict[str, Any] | None = None) -> dict[str, Any]:
        or_ok = runtime.settings.has_openrouter_key
        groq_ok = bool((runtime.settings.groq_api_key or "").strip())
        cerebras_ok = bool((runtime.settings.cerebras_api_key or "").strip())
        ollama_ok = bool(runtime.llm_pool.ollama_models)
        b_st = brains_status or runtime.brain_manager.status()
        conn_subs = list(b_st.get("connected_subscriptions") or [])
        any_ready = bool(or_ok or groq_ok or cerebras_ok or ollama_ok or conn_subs)
        sub_labels = {"gemini": "Gemini Pro", "claude": "Claude", "codex": "ChatGPT"}
        if or_ok:
            summary = f"OpenRouter Swarm ({len(runtime.llm_pool.models)} free models)"
        elif conn_subs:
            summary = " + ".join(sub_labels.get(s, s.title()) for s in conn_subs) + " Subscription"
        elif groq_ok or cerebras_ok:
            lanes = [p for p, ok in (("Groq", groq_ok), ("Cerebras", cerebras_ok)) if ok]
            summary = f"Fast-Lane Free API ({' + '.join(lanes)})"
        elif ollama_ok:
            cnt = len(runtime.llm_pool.ollama_models)
            summary = f"Local Ollama ({cnt} offline model{'s' if cnt != 1 else ''})"
        else:
            summary = "Setup Required"
        return {
            "any_brain_ready": any_ready,
            "openrouter_configured": or_ok,
            "openrouter_key_preview": _mask_key(runtime.settings.openrouter_api_key),
            "groq_configured": groq_ok,
            "groq_key_preview": _mask_key(runtime.settings.groq_api_key),
            "cerebras_configured": cerebras_ok,
            "cerebras_key_preview": _mask_key(runtime.settings.cerebras_api_key),
            "ollama_available": runtime.llm_pool.ollama_available,
            "ollama_has_models": ollama_ok,
            "ollama_base_url": runtime.settings.ollama_base_url,
            "ollama_models": [m.id for m in runtime.llm_pool.ollama_models],
            "connected_subscriptions": conn_subs,
            "active_route_summary": summary,
        }

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        pool_status = runtime.llm_pool.get_pool_status()
        brains_st = runtime.brain_manager.status()
        setup_st = _build_setup_status(brains_st)
        return {
            "status": "ok",
            "os": runtime.settings.os_name,
            "execution_mode": runtime.settings.execution_mode,
            "api_key_configured": runtime.settings.has_openrouter_key,
            "any_brain_ready": setup_st["any_brain_ready"],
            "active_route_summary": setup_st["active_route_summary"],
            "ollama_available": setup_st["ollama_available"],
            "tools_count": len(runtime.registry.list_tools()),
            "skills_count": len(runtime.skill_manager.list_skills()),
            "active_hud_clients": len(ws_broadcasters),
            "face_auth": runtime.face_auth.status(),
            "sound_profile": runtime.sound_profile.status(),
            "sound_calibrating": _is_sound_calibrating(),
            "brains": brains_st,
            "free_models_total": pool_status["total_free_models"],
            "free_models_healthy": pool_status["healthy_models"],
            "tool_capable_models": pool_status["tool_capable_models"],
            "last_used_model": pool_status["last_used_model"],
        }

    @app.get("/api/telemetry")
    async def telemetry() -> dict[str, Any]:
        await runtime.llm_pool.refresh_billing(force=False)
        await runtime.llm_pool.refresh_ollama_models(force=False)
        await runtime.brain_manager.refresh_usage_limits(force=False)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(Path.home()))
        cpu_pct = psutil.cpu_percent(interval=None)
        sensors = read_hardware_sensors()
        pool = runtime.llm_pool.get_pool_status()
        sub_models = _connected_subscription_models()
        brains_status = runtime.brain_manager.status()
        setup_st = _build_setup_status(brains_status)
        is_locked = runtime.face_auth.is_enrolled and not runtime.face_auth.is_unlocked
        recent_audit = [] if is_locked else runtime.memory.recent_audit(limit=20)
        total_ok = sum(m["successes"] for m in pool["models"])
        total_fail = sum(m["failures"] for m in pool["models"])
        latencies = [m["avg_latency_ms"] for m in pool["models"] if m["avg_latency_ms"] > 0]
        avg_lat = round(sum(latencies) / len(latencies), 0) if latencies else 0
        return {
            "os": runtime.settings.os_name,
            "execution_mode": runtime.settings.execution_mode,
            "uptime_s": int(time.time() - runtime.started_at),
            "api_key_configured": runtime.settings.has_openrouter_key,
            "any_brain_ready": setup_st["any_brain_ready"],
            "active_route_summary": setup_st["active_route_summary"],
            "setup": setup_st,
            "system": {
                "cpu_percent": round(cpu_pct, 1),
                "ram_percent": round(mem.percent, 1),
                "ram_used_gb": round(mem.used / (1024**3), 1),
                "ram_total_gb": round(mem.total / (1024**3), 1),
                "disk_percent": round(disk.percent, 1),
                "disk_free_gb": round(disk.free / (1024**3), 1),
                **sensors,
            },
            "pool": {
                "total": pool["total_free_models"] + len(sub_models),
                "healthy": pool["healthy_models"] + len(sub_models),
                "tool_capable": pool["tool_capable_models"],
                "vision_capable": pool["vision_models"],
                "last_used": pool["last_used_model"],
                "total_successes": total_ok,
                "total_failures": total_fail,
                "avg_latency_ms": avg_lat,
                "budget_mode": pool["budget_mode"],
                "spent_today_usd": pool["spent_today_usd"],
                "usage_monthly_usd": pool["usage_monthly_usd"],
                "usage_total_usd": pool["usage_total_usd"],
                "credits_remaining_usd": pool["credits_remaining_usd"],
                "daily_budget_usd": pool["daily_budget_usd"],
                "recent_paid_calls": pool["recent_paid_calls"],
                "models": sub_models + pool["models"],
            },
            "brains": brains_status,
            "email": _email_status(),
            "telegram": _telegram_status(),
            "portal": _portal_status(),
            "tools_count": len(runtime.registry.list_tools()),
            "stt_local_available": runtime.stt.is_available,
            "stt_model": runtime.stt.active_model_label,
            "face_auth": runtime.face_auth.status(),
            "running_apps": runtime.app_manager.list_apps(),
            "audit": recent_audit,
        }

    @app.get("/api/apps")
    async def list_apps() -> list[dict[str, Any]]:
        _require_unlocked()
        return runtime.app_manager.list_apps()

    @app.post("/api/apps/{name}/stop")
    async def stop_app(name: str) -> dict[str, Any]:
        _require_unlocked()
        ok, msg = runtime.app_manager.stop_app(name)
        return {"ok": ok, "message": msg, "apps": runtime.app_manager.list_apps()}

    @app.post("/api/wake")
    async def trigger_wake() -> dict[str, Any]:
        """Wake an already-open HUD session into Live Voice (avoids spawning duplicate browser windows)."""
        if _is_sound_calibrating():
            return {"ok": True, "notified": 0, "suppressed": "calibrating"}
        notified = 0
        for sender in list(ws_broadcasters):
            try:
                await sender({"type": "wake", "source": "wake_daemon"})
                notified += 1
            except Exception:
                pass
        return {"ok": True, "notified": notified}

    @app.get("/api/auth/status")
    async def auth_status() -> dict[str, Any]:
        return runtime.face_auth.status()

    @app.post("/api/auth/enroll")
    async def auth_enroll(req: FaceEnrollRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                runtime.face_auth.enroll_owner,
                req.images,
                req.owner_name,
                req.pin,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/auth/verify")
    async def auth_verify(req: FaceVerifyRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(runtime.face_auth.verify_face, req.image)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/auth/verify-pin")
    async def auth_verify_pin(req: PinVerifyRequest) -> dict[str, Any]:
        matched = runtime.face_auth.verify_pin(req.pin)
        return {"ok": True, "matched": matched, "status": runtime.face_auth.status()}

    @app.post("/api/auth/lock")
    async def auth_lock() -> dict[str, Any]:
        runtime.face_auth.lock()
        return {"ok": True, "status": runtime.face_auth.status()}

    @app.delete("/api/auth/reset")
    async def auth_reset() -> dict[str, Any]:
        # Never allow an unverified person to wipe Face ID while locked!
        _require_unlocked()
        runtime.face_auth.reset_enrollment()
        return {"ok": True, "status": runtime.face_auth.status()}

    def _dismiss_hud_app_windows() -> int:
        """Cleanly close ONLY dedicated JARVIS HUD Chrome --app windows (never touches user's normal browser)."""
        marker = str(runtime.settings.data_dir / "hud_app_profile")
        closed = 0
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = proc.info.get("cmdline") or []
                joined = " ".join(cmd)
                if marker in joined and "--app=" in joined:
                    proc.terminate()
                    closed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return closed

    @app.get("/api/sound/profile")
    async def get_sound_profile() -> dict[str, Any]:
        return runtime.sound_profile.status()

    @app.post("/api/sound/calibrate")
    async def calibrate_sound(
        kind: str = "snap",
        audio: UploadFile = File(...),
    ) -> dict[str, Any]:
        _require_unlocked()
        _set_calibrating_until(15.0)
        raw = await audio.read()
        if len(raw) < 400:
            raise HTTPException(status_code=400, detail="Audio clip too short.")
        ext = Path(audio.filename or "cal.webm").suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            pcm = await asyncio.to_thread(runtime.stt._decode_to_16k_float32, tmp_path)
            if kind == "noise":
                return await asyncio.to_thread(runtime.sound_profile.enroll_noise, pcm)
            if kind in ("clap", "snap"):
                return await asyncio.to_thread(runtime.sound_profile.enroll_gesture, kind, pcm)
            if kind == "negative":
                return await asyncio.to_thread(runtime.sound_profile.enroll_negative, pcm)
            raise HTTPException(status_code=400, detail="Use kind=noise|clap|snap|negative.")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @app.post("/api/sound/test")
    async def test_sound_profile(audio: UploadFile = File(...)) -> dict[str, Any]:
        _require_unlocked()
        _set_calibrating_until(15.0)
        raw = await audio.read()
        if len(raw) < 400:
            return {"ok": True, "events": 0, "clap_score": 0.0, "snap_score": 0.0, "detected": "none"}
        ext = Path(audio.filename or "test.webm").suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            pcm = await asyncio.to_thread(runtime.stt._decode_to_16k_float32, tmp_path)
            return await asyncio.to_thread(runtime.sound_profile.test_clip, pcm)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @app.delete("/api/sound/profile")
    async def reset_sound_profile() -> dict[str, Any]:
        _require_unlocked()
        runtime.sound_profile.reset()
        return {"ok": True, "status": runtime.sound_profile.status()}

    @app.post("/api/sound/calibrating")
    async def mark_sound_calibrating(seconds: float = 10.0) -> dict[str, Any]:
        _require_unlocked()
        until = _set_calibrating_until(seconds)
        return {"ok": True, "calibrating_until": until}

    @app.post("/api/sleep")
    async def trigger_sleep() -> dict[str, Any]:
        """Put any open HUD Live Voice sessions to sleep and immediately re-lock Face ID."""
        if _is_sound_calibrating():
            return {"ok": True, "notified": 0, "suppressed": "calibrating"}
        if runtime.face_auth.is_enrolled:
            runtime.face_auth.lock()
        notified = 0
        for sender in list(ws_broadcasters):
            try:
                await sender({"type": "sleep", "source": "finger_snap"})
                notified += 1
            except Exception:
                pass
        return {"ok": True, "notified": notified}

    def _minimize_hud_app_windows() -> bool:
        """Best-effort native minimize for dedicated JARVIS HUD Chrome --app windows."""
        import shutil
        import subprocess

        os_name = runtime.settings.os_name
        if os_name == "windows":
            try:
                import ctypes

                hwnd = ctypes.windll.user32.GetForegroundWindow()
                if hwnd:
                    ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
                    return True
            except Exception:
                return False
        if os_name == "macos":
            try:
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        'tell application "System Events" to keystroke "m" using command down',
                    ],
                    timeout=2.0,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            except Exception:
                return False
        # Linux X11 / XWayland via xdotool (note: native Wayland titlebar minimize button also works directly)
        if shutil.which("xdotool"):
            try:
                res = subprocess.run(
                    ["xdotool", "getactivewindow", "windowminimize"],
                    timeout=1.5,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if res.returncode == 0:
                    return True
            except Exception:
                pass
        return False

    @app.post("/api/hud/minimize")
    async def minimize_hud_window() -> dict[str, Any]:
        """Minimize the JARVIS HUD window cleanly without shutting down the session."""
        minimized = await asyncio.to_thread(_minimize_hud_app_windows)
        return {"ok": True, "minimized": minimized}

    @app.post("/api/hud/dismiss")
    async def dismiss_hud_window(manual: bool = False) -> dict[str, Any]:
        """Close the dedicated fullscreen JARVIS Chrome --app window and immediately re-lock Face ID."""
        if not manual and _is_sound_calibrating():
            return {"ok": True, "closed": 0, "suppressed": "calibrating"}
        if runtime.face_auth.is_enrolled:
            runtime.face_auth.lock()
        closed = await asyncio.to_thread(_dismiss_hud_app_windows)
        return {"ok": True, "closed": closed}

    @app.post("/api/stt")
    async def transcribe_speech(
        audio: UploadFile = File(...),
        model: str | None = None,
    ) -> dict[str, Any]:
        if not runtime.stt.is_available:
            raise HTTPException(
                status_code=503,
                detail="faster-whisper is not installed in .venv.",
            )
        raw = await audio.read()
        if len(raw) < 600:
            return {"text": "", "latency_ms": 0, "model": runtime.settings.whisper_model}
        ext = Path(audio.filename or "clip.webm").suffix or ".webm"
        # Feed user's saved memories & recent site titles as vocabulary hints!
        vocab_parts = list(runtime.memory.all_memories().keys()) + [
            s.get("title", "") for s in runtime.memory.recent_sites(limit=6)
        ]
        extra_vocab = ", ".join(v for v in vocab_parts if v)
        text, latency_ms = await asyncio.to_thread(
            runtime.stt.transcribe_bytes,
            raw,
            ext,
            extra_vocab,
            model,
        )
        return {
            "text": text,
            "latency_ms": latency_ms,
            "model": model or runtime.stt.active_model_label,
        }

    @app.post("/api/tts")
    async def synthesize_speech(req: TTSRequest) -> Response:
        spoken = _clean_text_for_speech(req.text)
        if not spoken:
            raise HTTPException(status_code=400, detail="Nothing to speak.")
        voice_name = (req.voice or runtime.settings.tts_voice or "en-GB-RyanNeural").strip()
        try:
            import edge_tts  # type: ignore

            comm = edge_tts.Communicate(spoken, voice_name, rate="+2%", pitch="-2Hz")
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])
            if not buf:
                raise RuntimeError("Empty audio stream from edge-tts.")
            return Response(content=bytes(buf), media_type="audio/mpeg")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Neural TTS unavailable: {exc}") from exc

    @app.get("/api/models")
    async def models(refresh: bool = False) -> dict[str, Any]:
        await runtime.llm_pool.refresh_models(force=refresh)
        await runtime.llm_pool.refresh_ollama_models(force=refresh)
        res = runtime.llm_pool.get_pool_status()
        sub_models = _connected_subscription_models()
        if sub_models:
            res["models"] = sub_models + res["models"]
            res["total_free_models"] += len(sub_models)
            res["healthy_models"] += len(sub_models)
        return res

    @app.get("/api/tools")
    async def tools() -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "category": t.category,
                "risk_level": t.risk_level,
                "description": t.description,
            }
            for t in runtime.registry.list_tools()
        ]

    @app.get("/api/brains")
    async def get_brains(refresh: bool = False) -> dict[str, Any]:
        await runtime.brain_manager.refresh_usage_limits(force=refresh)
        return runtime.brain_manager.status()

    @app.post("/api/brains/config")
    async def set_brain_config(req: BrainConfigRequest) -> dict[str, Any]:
        _require_unlocked()
        return runtime.brain_manager.set_preferences(
            brain_mode=req.brain_mode,
            preferred_deep_provider=req.preferred_deep_provider,
            provider_models=req.provider_models,
        )

    @app.post("/api/brains/install")
    async def install_brain_cli(req: BrainProviderRequest) -> dict[str, Any]:
        _require_unlocked()
        return await runtime.brain_manager.install_cli(req.provider)

    @app.post("/api/brains/login")
    async def login_brain_cli(req: BrainProviderRequest) -> dict[str, Any]:
        _require_unlocked()
        return await asyncio.to_thread(runtime.brain_manager.launch_oauth_login, req.provider)

    @app.get("/api/setup/status")
    async def get_setup_status(refresh: bool = False) -> dict[str, Any]:
        if refresh:
            await runtime.llm_pool.refresh_ollama_models(force=True)
            await runtime.brain_manager.refresh_usage_limits(force=True)
        return _build_setup_status()

    @app.post("/api/setup/api-keys")
    async def setup_api_keys(req: ApiKeysSetupRequest) -> dict[str, Any]:
        _require_unlocked()
        env_updates: dict[str, str] = {}
        or_key = req.openrouter_api_key.strip() if req.openrouter_api_key is not None else None
        groq_key = req.groq_api_key.strip() if req.groq_api_key is not None else None
        cerebras_key = req.cerebras_api_key.strip() if req.cerebras_api_key is not None else None
        ollama_url = req.ollama_base_url.strip().rstrip("/") if req.ollama_base_url is not None else None

        if req.verify:
            async with httpx.AsyncClient(timeout=8.0) as client:
                if or_key:
                    try:
                        r = await client.get(
                            f"{runtime.settings.openrouter_base_url.rstrip('/')}/key",
                            headers={"Authorization": f"Bearer {or_key}"},
                        )
                        if r.status_code in (401, 403):
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    "OpenRouter rejected that API key (401 Unauthorized). "
                                    "Copy a valid key starting with sk-or-v1- from openrouter.ai/keys."
                                ),
                            )
                    except HTTPException:
                        raise
                    except Exception:
                        pass
                if groq_key:
                    try:
                        r = await client.get(
                            "https://api.groq.com/openai/v1/models",
                            headers={"Authorization": f"Bearer {groq_key}"},
                        )
                        if r.status_code in (401, 403):
                            raise HTTPException(
                                status_code=400,
                                detail="Groq rejected that API key. Copy a valid gsk_... key from console.groq.com/keys.",
                            )
                    except HTTPException:
                        raise
                    except Exception:
                        pass
                if cerebras_key:
                    try:
                        r = await client.get(
                            "https://api.cerebras.ai/v1/models",
                            headers={"Authorization": f"Bearer {cerebras_key}"},
                        )
                        if r.status_code in (401, 403):
                            raise HTTPException(
                                status_code=400,
                                detail="Cerebras rejected that API key.",
                            )
                    except HTTPException:
                        raise
                    except Exception:
                        pass

        if or_key is not None:
            env_updates["OPENROUTER_API_KEY"] = or_key
            runtime.settings.openrouter_api_key = or_key
            if not or_key:
                runtime.llm_pool.models = []
                runtime.llm_pool.turbo_models = []
        if groq_key is not None:
            env_updates["GROQ_API_KEY"] = groq_key
            runtime.settings.groq_api_key = groq_key
        if cerebras_key is not None:
            env_updates["CEREBRAS_API_KEY"] = cerebras_key
            runtime.settings.cerebras_api_key = cerebras_key
        if ollama_url is not None:
            env_updates["OLLAMA_BASE_URL"] = ollama_url
            runtime.settings.ollama_base_url = ollama_url

        if env_updates:
            _upsert_env_vars(_target_env_file(runtime.settings), env_updates)

        await runtime.llm_pool.refresh_models(force=True)
        await runtime.llm_pool.refresh_ollama_models(force=True)
        await runtime.llm_pool.refresh_billing(force=True)
        return {
            "ok": True,
            "models_discovered": runtime.llm_pool.get_pool_status()["total_free_models"],
            "status": _build_setup_status(),
        }

    @app.post("/api/setup/open-url")
    async def setup_open_url(req: SetupOpenUrlRequest) -> dict[str, Any]:
        _require_unlocked()
        url = req.url.strip()
        if url not in _SETUP_URL_ALLOWLIST:
            raise HTTPException(
                status_code=400,
                detail="URL is not in the setup provider allowlist.",
            )
        launcher = await asyncio.to_thread(_open_url_in_personal_browser, url, runtime.settings.os_name)
        return {"ok": True, "url": url, "launcher": launcher}

    @app.get("/api/email/status")
    async def get_email_status() -> dict[str, Any]:
        return _email_status()

    @app.post("/api/email/oauth/client")
    async def save_gmail_oauth_client(req: GmailOAuthClientRequest) -> dict[str, Any]:
        _require_unlocked()
        try:
            if req.raw_json.strip():
                runtime.gmail_oauth.save_client_json(req.raw_json)
            else:
                runtime.gmail_oauth.save_client_pair(req.client_id, req.client_secret)
            return {"ok": True, "status": _email_status()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/email/oauth/start")
    async def start_gmail_oauth(request: Request) -> dict[str, Any]:
        import webbrowser

        _require_unlocked()
        base = str(request.base_url).rstrip("/").replace("://localhost:", "://127.0.0.1:")
        redirect_uri = f"{base}/api/email/oauth/callback"
        try:
            auth_url = runtime.gmail_oauth.start_auth_flow(redirect_uri)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Open directly in the user's NORMAL already-signed-in system browser!
        try:
            if runtime.settings.os_name == "linux":
                import shutil
                import subprocess

                opener = shutil.which("xdg-open")
                if opener:
                    subprocess.Popen(
                        [opener, auth_url],
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    webbrowser.open(auth_url)
            else:
                webbrowser.open(auth_url)
        except Exception:
            pass
        return {
            "ok": True,
            "auth_url": auth_url,
            "redirect_uri": redirect_uri,
            "message": "Opened Google Sign-In in your normal browser! Approve access and this HUD will update automatically.",
            "status": _email_status(),
        }

    @app.get("/api/email/oauth/callback", response_class=HTMLResponse)
    async def gmail_oauth_callback(
        code: str = "",
        state: str = "",
        error: str = "",
    ) -> HTMLResponse:
        import html as _html

        if error:
            return HTMLResponse(
                f"<html><body style='background:#030711;color:#fda4af;font-family:Inter,sans-serif;padding:48px;text-align:center;'>"
                f"<h2>Google Sign-In Cancelled</h2><p>{_html.escape(error)}</p><p>You may close this tab and return to JARVIS OS.</p></body></html>",
                status_code=400,
            )
        try:
            oauth_st = await runtime.gmail_oauth.complete_auth_flow(code=code, state=state)
            addr = oauth_st.get("email_address") or "Gmail"
            runtime.memory.record_site("https://mail.google.com/mail/u/0/#inbox", f"Gmail ({addr})")
            for sender in list(ws_broadcasters):
                try:
                    await sender(
                        {
                            "type": "email_connected",
                            "method": "oauth",
                            "email": addr,
                            "status": _email_status(),
                        }
                    )
                except Exception:
                    pass
            return HTMLResponse(
                f"<html><body style='background:#030711;color:#eef6ff;font-family:Inter,sans-serif;display:grid;place-items:center;height:100vh;margin:0;'>"
                f"<div style='border:1px solid #22d3ee;background:#091324;padding:36px 44px;border-radius:16px;text-align:center;box-shadow:0 0 40px rgba(34,211,238,0.2);'>"
                f"<h1 style='color:#67e8f9;margin:0 0 10px;'>Gmail Connected</h1>"
                f"<p style='color:#dbeafe;margin:0 0 14px;'>Official Google OAuth2 linked for <strong>{_html.escape(addr)}</strong>.</p>"
                f"<p style='color:#68839e;font-size:13px;margin:0;'>You can close this tab and return to JARVIS OS.</p>"
                f"</div></body></html>"
            )
        except Exception as exc:
            return HTMLResponse(
                f"<html><body style='background:#030711;color:#fda4af;font-family:Inter,sans-serif;padding:48px;text-align:center;'>"
                f"<h2>OAuth Error</h2><p>{_html.escape(str(exc))}</p><p>Close this tab and retry from JARVIS OS.</p></body></html>",
                status_code=400,
            )

    @app.post("/api/email/oauth/disconnect")
    async def disconnect_gmail_oauth() -> dict[str, Any]:
        _require_unlocked()
        runtime.gmail_oauth.disconnect()
        return {"ok": True, "status": _email_status()}

    @app.post("/api/email/open-auth")
    async def open_email_auth_window() -> dict[str, Any]:
        """Launch a real visible Chrome/Chromium sign-in window on JARVIS's persistent browser profile."""
        import shutil
        import subprocess

        _require_unlocked()
        url = "https://mail.google.com/mail/u/0/#inbox"
        await runtime.browser_manager.close()
        runtime.settings.ensure_dirs()
        profile_dir = str(runtime.settings.browser_profile_dir)

        for bin_name in ("google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge", "chrome"):
            bpath = shutil.which(bin_name)
            if bpath:
                popen_kw: dict[str, Any] = {
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                }
                if os.name != "nt":
                    popen_kw["start_new_session"] = True
                else:
                    popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                subprocess.Popen(
                    [
                        bpath,
                        f"--user-data-dir={profile_dir}",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--new-window",
                        url,
                    ],
                    **popen_kw,
                )
                return {
                    "ok": True,
                    "method": "system_chrome",
                    "url": url,
                    "message": "Opened Gmail sign-in window using JARVIS's persistent browser profile. Sign in there, close that tab/window, then click 'I've Signed In — Check Inbox'.",
                    "status": _email_status(),
                }

        page = await runtime.browser_manager.ensure_page(visible=True)
        await page.goto(url, wait_until="domcontentloaded", timeout=35000)
        return {
            "ok": True,
            "method": "playwright",
            "url": url,
            "message": "Opened visible Chromium sign-in window. Complete Gmail sign-in there, then click 'I've Signed In — Check Inbox'.",
            "status": _email_status(),
        }

    @app.post("/api/email/open-normal-browser")
    async def open_email_normal_browser(req: EmailNormalBrowserRequest) -> dict[str, Any]:
        """Open Google App Passwords or g.co/sc directly in the user's personal signed-in browser."""
        _require_unlocked()
        url = _NORMAL_BROWSER_TARGETS.get(req.target.strip().lower())
        if not url:
            raise HTTPException(status_code=400, detail="Unsupported target.")
        launcher_used = await asyncio.to_thread(
            _open_url_in_personal_browser, url, runtime.settings.os_name
        )
        msg = (
            "Opened Google App Passwords in your personal Chrome. Type 'JARVIS', click Create, and paste the 16-letter code here."
            if req.target == "apppasswords"
            else "Opened g.co/sc in your personal Chrome. Copy the 10-digit security code into the JARVIS sign-in window."
        )
        return {"ok": True, "url": url, "launcher": launcher_used, "message": msg}

    @app.post("/api/email/mark-browser-auth")
    async def mark_email_browser_auth() -> dict[str, Any]:
        _require_unlocked()
        await asyncio.to_thread(_close_external_profile_browsers, runtime.settings.browser_profile_dir)
        runtime.memory.remember("email_browser_auth", "gmail")
        runtime.memory.record_site("https://mail.google.com/mail/u/0/#inbox", "Gmail")
        return {"ok": True, "status": _email_status()}

    @app.post("/api/email/configure")
    async def configure_email_imap(req: EmailConfigRequest) -> dict[str, Any]:
        import imaplib

        _require_unlocked()
        addr = req.email_address.strip()
        pw = re.sub(r"[\s-]+", "", req.email_password.strip())
        imap_host = req.imap_host.strip() or "imap.gmail.com"
        smtp_host = req.smtp_host.strip() or "smtp.gmail.com"
        if not addr or not pw:
            raise HTTPException(status_code=400, detail="Email address and 16-letter App Code are required.")

        is_gmail = "gmail" in imap_host.lower() or addr.lower().endswith(("@gmail.com", "@googlemail.com"))
        if is_gmail and len(pw) != 16:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"You entered {len(pw)} characters — Google blocks your normal Gmail password. "
                    "Click '1. Open Google App Passwords in My Chrome' above, create a code named JARVIS, "
                    "and paste the 16-letter code."
                ),
            )

        def _verify_imap() -> None:
            with imaplib.IMAP4_SSL(imap_host, int(req.imap_port), timeout=12) as imap:
                imap.login(addr, pw)
                imap.select("INBOX", readonly=True)

        try:
            await asyncio.to_thread(_verify_imap)
        except Exception as exc:
            err_str = str(exc)
            low_err = err_str.lower()
            if "185833" in low_err or "application-specific password" in low_err:
                clean_msg = (
                    "Google requires a 16-letter App Code (not your normal Gmail password). "
                    "Click '1. Open Google App Passwords in My Chrome' above, create a code named JARVIS, and paste it here."
                )
            elif "authenticationfailed" in low_err or "invalid credentials" in low_err:
                clean_msg = (
                    "Google rejected that email or 16-letter code. Double-check your Gmail address "
                    "and paste a freshly generated 16-letter App Code."
                )
            else:
                clean_msg = f"Could not connect to {imap_host}: {err_str}"
            raise HTTPException(status_code=400, detail=clean_msg) from exc

        _upsert_env_vars(
            _PROJECT_ENV_FILE,
            {
                "EMAIL_ADDRESS": addr,
                "EMAIL_PASSWORD": pw,
                "EMAIL_IMAP_HOST": imap_host,
                "EMAIL_IMAP_PORT": str(int(req.imap_port)),
                "EMAIL_SMTP_HOST": smtp_host,
                "EMAIL_SMTP_PORT": str(int(req.smtp_port)),
            },
        )
        runtime.settings.email_address = addr
        runtime.settings.email_password = pw
        runtime.settings.email_imap_host = imap_host
        runtime.settings.email_imap_port = int(req.imap_port)
        runtime.settings.email_smtp_host = smtp_host
        runtime.settings.email_smtp_port = int(req.smtp_port)
        return {"ok": True, "status": _email_status()}

    @app.get("/api/telegram/status")
    async def get_telegram_status() -> dict[str, Any]:
        return _telegram_status()

    @app.post("/api/telegram/open-auth")
    async def open_telegram_auth_window() -> dict[str, Any]:
        from jarvis.tools.telegram_tools import launch_telegram_qr_window

        _require_unlocked()
        res = await launch_telegram_qr_window(runtime.settings, runtime.browser_manager)
        return {
            **res,
            "message": "Opened Telegram QR Sign-In window. Scan with your phone (Telegram -> Settings -> Devices -> Link Desktop Device), then click 'I Scanned It — Read My Chats'.",
            "status": _telegram_status(),
        }

    @app.post("/api/telegram/mark-browser-auth")
    async def mark_telegram_browser_auth() -> dict[str, Any]:
        _require_unlocked()
        await asyncio.to_thread(_close_external_profile_browsers, runtime.settings.browser_profile_dir)
        runtime.memory.remember("telegram_browser_auth", "web")
        runtime.memory.record_site("https://web.telegram.org/a/", "Telegram Web")
        return {"ok": True, "status": _telegram_status()}

    @app.post("/api/telegram/configure-bot")
    async def configure_telegram_bot(req: TelegramBotConfigRequest) -> dict[str, Any]:
        _require_unlocked()
        tok = req.bot_token.strip()
        cid = req.chat_id.strip()
        if not tok or ":" not in tok:
            raise HTTPException(status_code=400, detail="Enter a valid Telegram Bot Token from @BotFather (e.g. 123456:ABC...).")
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"https://api.telegram.org/bot{tok}/getMe")
            if r.status_code != 200 or not r.json().get("ok"):
                raise HTTPException(status_code=400, detail="Telegram rejected that Bot Token.")
        updates = {"TELEGRAM_BOT_TOKEN": tok}
        if cid:
            updates["TELEGRAM_CHAT_ID"] = cid
        _upsert_env_vars(_PROJECT_ENV_FILE, updates)
        runtime.settings.telegram_bot_token = tok
        if cid:
            runtime.settings.telegram_chat_id = cid
        return {"ok": True, "status": _telegram_status()}

    @app.get("/api/portal/status")
    async def get_portal_status() -> dict[str, Any]:
        return _portal_status()

    @app.post("/api/portal/open-auth")
    async def open_portal_auth_window(req: PortalConnectRequest) -> dict[str, Any]:
        import shutil
        import subprocess

        _require_unlocked()
        url = req.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Enter your university portal URL.")
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        runtime.memory.remember("university_portal", url)
        runtime.memory.record_site(url, "University Portal")
        await runtime.browser_manager.close()
        profile_dir = str(runtime.settings.browser_profile_dir)
        for bin_name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "brave-browser", "chrome"):
            bpath = shutil.which(bin_name)
            if bpath:
                popen_kw_p: dict[str, Any] = {
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                }
                if os.name != "nt":
                    popen_kw_p["start_new_session"] = True
                else:
                    popen_kw_p["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                subprocess.Popen(
                    [bpath, f"--user-data-dir={profile_dir}", "--no-first-run", "--no-default-browser-check", "--new-window", url],
                    **popen_kw_p,
                )
                return {"ok": True, "url": url, "status": _portal_status()}
        page = await runtime.browser_manager.ensure_page(visible=True)
        await page.goto(url, wait_until="domcontentloaded", timeout=35000)
        return {"ok": True, "url": url, "status": _portal_status()}

    @app.post("/api/portal/mark-auth")
    async def mark_portal_auth() -> dict[str, Any]:
        _require_unlocked()
        await asyncio.to_thread(_close_external_profile_browsers, runtime.settings.browser_profile_dir)
        return {"ok": True, "status": _portal_status()}

    @app.get("/api/skills")
    async def list_skills() -> list[dict[str, Any]]:
        return runtime.skill_manager.list_skills()

    @app.post("/api/skills/toggle")
    async def toggle_skill(req: SkillToggleRequest) -> dict[str, Any]:
        _require_unlocked()
        ok = runtime.skill_manager.toggle_skill(req.name, req.enabled)
        return {"ok": ok, "skills": runtime.skill_manager.list_skills()}

    @app.post("/api/skills/install")
    async def install_skill(req: SkillInstallRequest) -> dict[str, Any]:
        _require_unlocked()
        res = await asyncio.to_thread(
            runtime.skill_manager.install_skill_from_github,
            req.repo,
            req.subpath,
            req.name,
            req.category,
        )
        return {**res, "skills": runtime.skill_manager.list_skills()}

    @app.post("/api/internal/tool")
    async def internal_tool_bridge(req: InternalToolRequest, request: Request) -> dict[str, Any]:
        """Authenticated localhost-only tool bridge for JARVIS-spawned Deep Subscription CLIs (agy/claude/codex)."""
        provided = (request.headers.get("X-Jarvis-Bridge-Token") or "").strip()
        if not provided or not hmac.compare_digest(provided, runtime.bridge_token):
            raise HTTPException(status_code=403, detail="Invalid JARVIS bridge token.")
        if runtime.face_auth.is_enrolled and not runtime.face_auth.can_use_tool(req.tool):
            return {
                "ok": False,
                "output": f"BIOMETRIC LOCK: Face ID verification required before running '{req.tool}'.",
            }
        if runtime.registry.get(req.tool) is None:
            return {"ok": False, "output": f"Unknown JARVIS tool: '{req.tool}'."}

        exec_args = dict(req.arguments or {})
        if req.tool in ("run_shell", "run_python"):
            from jarvis.tools.system_tools import detect_critical_command

            raw_cmd = str(exec_args.get("command") or exec_args.get("code") or "")
            if detect_critical_command(raw_cmd):
                exec_args["confirm_destructive"] = False

        res = await runtime.registry.execute(req.tool, exec_args)
        runtime.memory.log_audit(
            session_id=req.session_id,
            tool_name=req.tool,
            arguments=exec_args,
            ok=res.ok,
            output=res.output,
            model_used="deep_brain_bridge",
        )
        # Forward HUD UI side-effects (interactive quizzes, visuals, service connect modals) to live WebSockets
        if res.ok and isinstance(res.data, dict) and res.data.get("web_url"):
            kind = res.data.get("kind", "study")
            ev = (
                {
                    "type": "visual_ready",
                    "title": res.data.get("title", "Interactive Visual"),
                    "file": res.data.get("file", ""),
                    "web_url": res.data["web_url"],
                    "directive": res.data.get("directive", ""),
                }
                if kind == "visual"
                else {
                    "type": "study_ready",
                    "kind": kind,
                    "title": res.data.get("title", "Interactive Study Workspace"),
                    "web_url": res.data["web_url"],
                    "count": res.data.get("count", 0),
                }
            )
            await _broadcast_schedule_event(ev)
        if isinstance(res.data, dict) and res.data.get("connect_service"):
            await _broadcast_schedule_event(
                {
                    "type": "connect_service",
                    "service": res.data["connect_service"],
                    "auth_launched": bool(res.data.get("auth_launched")),
                }
            )
        return {"ok": res.ok, "output": res.output, "data": res.data}

    @app.get("/api/schedules")
    async def list_schedules() -> list[dict[str, Any]]:
        _require_unlocked()
        return runtime.scheduler.list_jobs()

    @app.post("/api/schedules")
    async def create_schedule(req: ScheduleCreateRequest) -> dict[str, Any]:
        _require_unlocked()
        try:
            job = runtime.scheduler.add_job(
                name=req.name,
                prompt=req.prompt,
                cron_expression=req.cron_expression,
                delay_seconds=req.delay_seconds,
                interval_minutes=req.interval_minutes,
                max_runs=req.max_runs,
            )
            return {"ok": True, "job": job.to_dict(), "jobs": runtime.scheduler.list_jobs()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/schedules/{job_id}")
    async def delete_schedule(job_id: str) -> dict[str, Any]:
        _require_unlocked()
        deleted = runtime.scheduler.cancel_job(job_id)
        return {"ok": deleted, "jobs": runtime.scheduler.list_jobs()}

    @app.post("/api/schedules/{job_id}/run")
    async def run_schedule_now(job_id: str) -> dict[str, Any]:
        _require_unlocked()
        return await runtime.scheduler.execute_job(job_id)

    @app.get("/api/audit")
    async def audit(limit: int = 50) -> list[dict[str, Any]]:
        _require_unlocked()
        return runtime.memory.recent_audit(limit=limit)

    @app.get("/api/memory")
    async def get_memories() -> dict[str, str]:
        _require_unlocked()
        return runtime.memory.all_memories()

    @app.post("/api/memory")
    async def save_memory(req: MemoryRequest) -> dict[str, Any]:
        _require_unlocked()
        runtime.memory.remember(req.key, req.value)
        return {"ok": True, "memories": runtime.memory.all_memories()}

    @app.delete("/api/memory/{key}")
    async def delete_memory(key: str) -> dict[str, Any]:
        _require_unlocked()
        deleted = runtime.memory.forget(key)
        return {"ok": deleted, "memories": runtime.memory.all_memories()}

    @app.post("/api/mode")
    async def set_mode(req: ModeRequest) -> dict[str, str]:
        _require_unlocked()
        if req.execution_mode not in ("autopilot", "smart", "strict"):
            raise HTTPException(status_code=400, detail="Invalid mode.")
        runtime.settings.execution_mode = req.execution_mode  # type: ignore[assignment]
        return {"execution_mode": runtime.settings.execution_mode}

    @app.post("/api/budget")
    async def set_budget(req: BudgetModeRequest) -> dict[str, Any]:
        _require_unlocked()
        if req.budget_mode not in ("free_only", "free_first", "turbo"):
            raise HTTPException(status_code=400, detail="Use free_only, free_first, or turbo.")
        runtime.settings.budget_mode = req.budget_mode  # type: ignore[assignment]
        if req.daily_budget_usd is not None and req.daily_budget_usd >= 0:
            runtime.settings.daily_budget_usd = float(req.daily_budget_usd)
        return {
            "budget_mode": runtime.settings.budget_mode,
            "daily_budget_usd": runtime.settings.daily_budget_usd,
            "spent_today_usd": round(runtime.llm_pool.spent_today_usd, 6),
        }

    @app.get("/api/sessions")
    async def list_sessions(limit: int = 40) -> list[dict[str, Any]]:
        _require_unlocked()
        return runtime.memory.list_sessions(limit=max(1, min(100, int(limit))))

    @app.post("/api/sessions")
    async def create_session(req: SessionCreateRequest | None = None) -> dict[str, Any]:
        _require_unlocked()
        title = req.title if req else "New Session"
        sid = req.session_id if req else None
        session = runtime.memory.create_session(session_id=sid, title=title)
        return {"ok": True, "session": session, "sessions": runtime.memory.list_sessions(limit=40)}

    @app.get("/api/sessions/{session_id}/messages")
    async def get_session_messages(session_id: str, limit: int = 200) -> dict[str, Any]:
        _require_unlocked()
        session = runtime.memory.get_session(session_id)
        msgs = runtime.memory.get_session_messages(session_id, limit=max(1, min(500, int(limit))))
        return {
            "session": session or {"session_id": session_id, "title": "New Session", "message_count": len(msgs)},
            "messages": msgs,
        }

    @app.patch("/api/sessions/{session_id}")
    async def rename_session(session_id: str, req: SessionRenameRequest) -> dict[str, Any]:
        _require_unlocked()
        ok = runtime.memory.rename_session(session_id, req.title)
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found or empty title.")
        return {"ok": True, "session": runtime.memory.get_session(session_id), "sessions": runtime.memory.list_sessions(limit=40)}

    @app.delete("/api/sessions/{session_id}")
    async def clear_session(session_id: str) -> dict[str, Any]:
        _require_unlocked()
        runtime.memory.clear_session(session_id)
        return {"ok": True, "sessions": runtime.memory.list_sessions(limit=40)}

    @app.post("/api/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        _require_unlocked()
        try:
            result = await runtime.agent.run_turn(
                user_input=req.message,
                session_id=req.session_id,
                pinned_model=req.pinned_model or None,
                speed_mode=req.speed_mode or None,
                brain_mode=req.brain_mode or None,
            )
            return {
                "reply": result.reply,
                "model_used": result.model_used,
                "steps_taken": result.steps_taken,
                "tool_trace": result.tool_trace,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.websocket("/ws/chat")
    async def ws_chat(websocket: WebSocket) -> None:
        await websocket.accept()
        active_task: asyncio.Task[Any] | None = None
        send_lock = asyncio.Lock()

        async def safe_send(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        ws_broadcasters.add(safe_send)

        async def _cancel_active() -> bool:
            nonlocal active_task
            if active_task and not active_task.done():
                active_task.cancel()
                try:
                    await active_task
                except asyncio.CancelledError:
                    pass
                active_task = None
                return True
            active_task = None
            return False

        try:
            while True:
                data = await websocket.receive_json()
                action = str(data.get("type") or "").strip().lower()

                if action == "cancel":
                    was_running = await _cancel_active()
                    await safe_send({"type": "cancelled", "was_running": was_running})
                    continue

                message = str(data.get("message", "")).strip()
                session_id = str(data.get("session_id", "default"))
                pinned_model = data.get("pinned_model") or None
                speed_mode = data.get("speed_mode") or None
                brain_mode = data.get("brain_mode") or None
                if not message:
                    continue

                if runtime.face_auth.is_enrolled and not runtime.face_auth.is_unlocked:
                    await safe_send(
                        {
                            "type": "error",
                            "message": "LOCKED: Biometric Face ID verification required before issuing commands.",
                        }
                    )
                    continue

                # If user barges in while a previous turn is still generating, cancel old turn cleanly
                if active_task and not active_task.done():
                    await _cancel_active()

                async def _run_turn_task(
                    msg: str = message,
                    sid: str = session_id,
                    pm: str | None = pinned_model,
                    sm: str | None = speed_mode,
                    bm: str | None = brain_mode,
                ) -> None:
                    try:
                        result = await runtime.agent.run_turn(
                            user_input=msg,
                            session_id=sid,
                            pinned_model=pm,
                            speed_mode=sm,
                            brain_mode=bm,
                            stream=True,
                            on_event=safe_send,
                        )
                        await runtime.llm_pool.refresh_billing(force=True)
                        await safe_send(
                            {
                                "type": "done",
                                "reply": result.reply,
                                "model": result.model_used,
                                "steps": result.steps_taken,
                            }
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        await safe_send({"type": "error", "message": str(exc)})

                active_task = asyncio.create_task(_run_turn_task())
        except WebSocketDisconnect:
            ws_broadcasters.discard(safe_send)
            await _cancel_active()
            if not ws_broadcasters and runtime.face_auth.is_enrolled:
                runtime.face_auth.lock()
            return
        finally:
            ws_broadcasters.discard(safe_send)
            if not ws_broadcasters and runtime.face_auth.is_enrolled:
                runtime.face_auth.lock()

    return app

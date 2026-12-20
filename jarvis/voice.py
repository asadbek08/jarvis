"""Optional native voice input (STT) and speech output (TTS) for hands-free Jarvis control."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path

from jarvis.config import JarvisSettings


class VoiceEngine:
    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings

    def listen_once(self, timeout: int = 8, phrase_time_limit: int = 20) -> str:
        """Capture voice from default microphone and transcribe to text."""
        try:
            import speech_recognition as sr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "SpeechRecognition not installed. Run: pip install SpeechRecognition pyaudio "
                "(or use the built-in browser microphone button in `jarvis ui` — no extra drivers needed!)."
            ) from exc

        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)

        # Try offline faster-whisper first if installed, otherwise Google free recognizer
        try:
            from faster_whisper import WhisperModel  # type: ignore

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio.get_wav_data())
                wav_path = tmp.name
            try:
                model = WhisperModel("base", compute_type="int8")
                segments, _ = model.transcribe(wav_path)
                return " ".join(seg.text.strip() for seg in segments).strip()
            finally:
                Path(wav_path).unlink(missing_ok=True)
        except Exception:
            return str(recognizer.recognize_google(audio)).strip()

    async def speak(self, text: str) -> None:
        """Speak text aloud using edge-tts (natural voice) or pyttsx3 fallback."""
        clean = text.strip().replace("*", "").replace("#", "")[:600]
        if not clean:
            return

        # Option 1: edge-tts (free high-quality neural TTS)
        try:
            import edge_tts  # type: ignore

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                mp3_path = tmp.name
            try:
                comm = edge_tts.Communicate(clean, self.settings.tts_voice)
                await comm.save(mp3_path)
                await self._play_audio(mp3_path)
                return
            finally:
                Path(mp3_path).unlink(missing_ok=True)
        except Exception:
            pass

        # Option 2: offline pyttsx3
        try:
            import pyttsx3  # type: ignore

            def _say() -> None:
                engine = pyttsx3.init()
                engine.say(clean)
                engine.runAndWait()

            await asyncio.to_thread(_say)
        except Exception:
            pass

    async def _play_audio(self, path: str) -> None:
        if self.settings.os_name == "windows":
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Add-Type -AssemblyName presentationCore; "
                f"$p = New-Object System.Windows.Media.MediaPlayer; "
                f"$p.Open('{path}'); $p.Play(); Start-Sleep -Seconds 6",
            ]
            await asyncio.to_thread(subprocess.run, cmd, check=False)
            return

        for player in (["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"], ["mpg123", "-q"], ["paplay"]):
            if shutil.which(player[0]):
                await asyncio.to_thread(subprocess.run, [*player, path], check=False)
                return

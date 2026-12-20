"""Lightweight 2-stage YAMNet ONNX audio event verifier (~16 MB, ~5.5 ms CPU).

Runs ONLY when Stage 1 (cheap impulse detector) hears a candidate clap or finger snap,
verifying the 1-second audio clip against Google AudioSet's 521 pretrained sound classes
(Clapping, Finger snapping, Hands vs Speech, Crack, Knock, Tap, Typing, Crackle, Crumpling)
and fusing cleanly with the user's personal SoundProfileManager calibration.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from jarvis.config import JarvisSettings

SAMPLE_RATE = 16000
MIN_SAMPLES = 15600  # 0.975s (1 YAMNet patch)

YAMNET_ONNX_URL = "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx"
YAMNET_CLASS_MAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
)

# Verified AudioSet class indices from official yamnet_class_map.csv
IDX_SPEECH = (0, 1, 2, 5, 63, 65)
IDX_HANDS = 56
IDX_FINGER_SNAP = 57
IDX_CLAPPING = 58
IDX_APPLAUSE = 62
IDX_SLAP_SMACK = 461
IDX_SILENCE = 494
IDX_NOISE_IMPULSE = (
    42,   # Cough
    293,  # Crackle
    353,  # Knock
    354,  # Tap
    378,  # Typing
    380,  # Computer keyboard
    401,  # Tick
    428,  # Burst, pop
    434,  # Crack (knuckle cracks, wood snaps, etc.)
    473,  # Crumpling, crinkling
    485,  # Clicking
    486,  # Clickety-clack
)


@dataclass
class YamnetDecision:
    accepted: bool
    reason: str
    target_prob: float
    speech_prob: float
    noise_prob: float
    top_classes: list[tuple[str, float]]

    def summary(self) -> str:
        tops = ", ".join(f"{name}:{prob:.2f}" for name, prob in self.top_classes[:3])
        return f"{'ACCEPT' if self.accepted else 'REJECT'}({self.reason}) target={self.target_prob:.2f} [{tops}]"


class YamnetAudioClassifier:
    """Lazy-loading ONNX Runtime wrapper for Google YAMNet (521 AudioSet classes)."""

    def __init__(self, settings: JarvisSettings, auto_download: bool = False) -> None:
        self.settings = settings
        self.models_dir = settings.data_dir / "models"
        self.model_path = self.models_dir / "yamnet.onnx"
        self.class_map_path = self.models_dir / "yamnet_class_map.csv"
        self._session: Any = None
        self._input_name: str = "waveform"
        self._class_names: dict[int, str] = {}
        self._load_error: str = ""
        if auto_download and not self.model_path.exists():
            self.ensure_downloaded()
        if self.model_path.exists():
            self._load_model()

    @property
    def available(self) -> bool:
        return self._session is not None

    def status(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
            "classes_loaded": len(self._class_names),
            "error": self._load_error or None,
        }

    def ensure_downloaded(self) -> bool:
        """Download yamnet.onnx (~16 MB) and yamnet_class_map.csv once into data_dir/models/."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        try:
            with httpx.Client(timeout=45.0, follow_redirects=True) as client:
                if not self.class_map_path.exists():
                    r_csv = client.get(YAMNET_CLASS_MAP_URL)
                    if r_csv.status_code == 200 and len(r_csv.content) > 2000:
                        self.class_map_path.write_bytes(r_csv.content)
                if not self.model_path.exists():
                    r_onnx = client.get(YAMNET_ONNX_URL)
                    if r_onnx.status_code == 200 and len(r_onnx.content) > 5_000_000:
                        self.model_path.write_bytes(r_onnx.content)
        except Exception as exc:
            self._load_error = f"Download failed: {exc}"
            return False
        if self.model_path.exists() and self._session is None:
            return self._load_model()
        return self.available

    def _load_class_map(self) -> None:
        if not self.class_map_path.exists():
            return
        try:
            with self.class_map_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self._class_names[int(row["index"])] = str(row["display_name"])
        except Exception:
            pass

    def _load_model(self) -> bool:
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._load_class_map()
            self._load_error = ""
            return True
        except Exception as exc:
            self._session = None
            self._load_error = str(exc)
            return False

    def classify(self, audio_f32: np.ndarray) -> dict[str, Any]:
        """Run YAMNet on a 16 kHz mono float32 clip; returns max frame probabilities & top classes."""
        if self._session is None:
            return {"ok": False, "scores": None, "top_classes": []}

        x = np.asarray(audio_f32, dtype=np.float32).flatten()
        if x.size == 0:
            return {"ok": False, "scores": None, "top_classes": []}
        x = x - float(np.mean(x))

        # Boost quiet/soft/distant claps & snaps cleanly into YAMNet's optimal dynamic range
        peak = float(np.max(np.abs(x)))
        if 0.025 <= peak < 0.42:
            gain = min(8.0, 0.52 / peak)
            x = np.clip(x * gain, -1.0, 1.0)
        else:
            x = np.clip(x, -1.0, 1.0)

        if x.size < MIN_SAMPLES:
            pad = MIN_SAMPLES - x.size
            left = pad // 2
            x = np.pad(x, (left, pad - left), mode="constant")

        inp = self._session.get_inputs()[0]
        feed = x.reshape(1, -1) if len(inp.shape) == 2 else x
        outputs = self._session.run(None, {self._input_name: feed})
        raw_scores = np.asarray(outputs[0], dtype=np.float32)
        if raw_scores.ndim == 2:
            probs = np.max(raw_scores, axis=0)
        else:
            probs = raw_scores.flatten()

        top_idx = np.argsort(probs)[::-1][:5]
        top_classes = [
            (self._class_names.get(int(i), f"class_{int(i)}"), round(float(probs[int(i)]), 3))
            for i in top_idx
        ]
        return {
            "ok": True,
            "scores": probs,
            "top_classes": top_classes,
            "clap_prob": round(
                float(
                    max(
                        probs[IDX_CLAPPING],
                        probs[IDX_APPLAUSE] * 0.95,
                        probs[IDX_HANDS] * 0.80,
                        probs[IDX_SLAP_SMACK] * 0.55,
                    )
                ),
                4,
            ),
            "snap_prob": round(float(probs[IDX_FINGER_SNAP]), 4),
            "hands_prob": round(float(probs[IDX_HANDS]), 4),
            "speech_prob": round(float(max(probs[i] for i in IDX_SPEECH)), 4),
            "noise_prob": round(float(max(probs[i] for i in IDX_NOISE_IMPULSE)), 4),
            "silence_prob": round(float(probs[IDX_SILENCE]), 4),
        }

    def verify_gesture(
        self,
        kind: Literal["clap", "snap"],
        audio_f32: np.ndarray,
        personal_matched: bool | None = None,
        personal_sim: float = 0.0,
    ) -> YamnetDecision:
        """Hybrid Stage-2 verification fusing YAMNet AudioSet probabilities + personal calibration."""
        res = self.classify(audio_f32)
        if not res.get("ok"):
            # Graceful fallback when ONNX model isn't loaded
            ok = personal_matched is not False
            return YamnetDecision(
                accepted=ok,
                reason="fallback_personal" if ok else "fallback_rejected",
                target_prob=0.0,
                speech_prob=0.0,
                noise_prob=0.0,
                top_classes=[],
            )

        clap_p = float(res["clap_prob"])
        snap_p = float(res["snap_prob"])
        hands_p = float(res["hands_prob"])
        speech_p = float(res["speech_prob"])
        noise_p = float(res["noise_prob"])
        tops = list(res["top_classes"])

        if kind == "clap":
            # 1. Hard-reject speech, mechanical noise, or obvious finger snaps
            if speech_p >= 0.45 and clap_p < 0.12:
                return YamnetDecision(False, "yamnet_speech", clap_p, speech_p, noise_p, tops)
            if noise_p >= 0.40 and clap_p < 0.10:
                return YamnetDecision(False, "yamnet_noise", clap_p, speech_p, noise_p, tops)
            if snap_p >= 0.35 and clap_p < 0.08:
                return YamnetDecision(False, "yamnet_was_snap", clap_p, speech_p, noise_p, tops)

            # 2. YAMNet Clapping confirmation (also rescues low/soft claps that fall below personal min_peak!)
            if clap_p >= 0.22 and speech_p < 0.35 and noise_p < 0.35:
                return YamnetDecision(True, "yamnet_strong_clap", clap_p, speech_p, noise_p, tops)
            if clap_p >= 0.10 and personal_matched is not False:
                return YamnetDecision(True, "hybrid_clap", clap_p, speech_p, noise_p, tops)

            # 3. Personal match confirmed as clean non-speech/non-noise impulse
            if personal_matched is True and clap_p >= 0.03:
                return YamnetDecision(True, "personal_plus_yamnet_clap", clap_p, speech_p, noise_p, tops)
            if personal_matched is True and personal_sim >= 0.72 and speech_p < 0.25 and noise_p < 0.25:
                return YamnetDecision(True, "personal_clean_clap", clap_p, speech_p, noise_p, tops)

            return YamnetDecision(False, "yamnet_low_clap", clap_p, speech_p, noise_p, tops)

        # kind == "snap" (high precision so knuckle cracks / clicks / taps never dismiss JARVIS!)
        if speech_p >= 0.35 and snap_p < 0.15:
            return YamnetDecision(False, "yamnet_speech", snap_p, speech_p, noise_p, tops)
        if noise_p >= 0.26 and snap_p < noise_p * 0.65:
            return YamnetDecision(False, "yamnet_crack_or_noise", snap_p, speech_p, noise_p, tops)
        if clap_p >= 0.30 and snap_p < 0.12:
            return YamnetDecision(False, "yamnet_was_clap", snap_p, speech_p, noise_p, tops)

        if snap_p >= 0.42:
            return YamnetDecision(True, "yamnet_strong_snap", snap_p, speech_p, noise_p, tops)
        if snap_p >= 0.16 and personal_matched is not False:
            return YamnetDecision(True, "hybrid_snap", snap_p, speech_p, noise_p, tops)
        if personal_matched is True and (snap_p >= 0.05 or (hands_p >= 0.10 and noise_p < 0.18)):
            return YamnetDecision(True, "personal_plus_yamnet_snap", snap_p, speech_p, noise_p, tops)
        if personal_matched is True and personal_sim >= 0.90 and speech_p < 0.15 and noise_p < 0.15:
            return YamnetDecision(True, "personal_clean_snap", snap_p, speech_p, noise_p, tops)

        return YamnetDecision(False, "yamnet_low_snap", snap_p, speech_p, noise_p, tops)

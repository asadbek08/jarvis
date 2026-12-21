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
# Passive room-ambience & gesture classes excluded when computing the catch-all NOISE class
_GESTURE_AND_AMBIENCE_INDICES = {
    IDX_HANDS,
    IDX_FINGER_SNAP,
    IDX_CLAPPING,
    IDX_APPLAUSE,
    IDX_SLAP_SMACK,
    IDX_SILENCE,
    500,  # Inside, small room
    501,  # Inside, large room or hall
}
# Loud close-mic hand claps often co-activate these percussive saturation classes alongside Clapping/Hands.
# Excluded from NOISE *only* when strong Clapping/Hands (>= 0.45) is simultaneously present.
_CLAP_SATURATION_INDICES = {
    421,  # Gunshot, gunfire
    425,  # Cap gun
    427,  # Firecracker
    460,  # Bang
    466,  # Whip
}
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
    predicted_class: Literal["clap", "snap", "noise"] = "noise"
    clap_prob: float = 0.0
    snap_prob: float = 0.0

    def summary(self) -> str:
        c = self.clap_prob
        s = self.snap_prob
        n = max(self.noise_prob, self.speech_prob)
        tot = c + s + n
        if tot > 1e-6:
            cn, sn, nn = c / tot, s / tot, n / tot
        else:
            cn, sn, nn = 0.0, 0.0, 1.0
        return (
            f"{'ACCEPT' if self.accepted else 'REJECT'}({self.reason}) "
            f"class={self.predicted_class.upper()} "
            f"[clap={cn:.2f} snap={sn:.2f} noise={nn:.2f}]"
        )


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
        # Collapse all 521 AudioSet classes strictly into 3 classes: CLAP vs SNAP vs NOISE
        clap_p = float(
            max(
                probs[IDX_CLAPPING],
                probs[IDX_APPLAUSE] * 0.90,
                probs[IDX_HANDS] * 0.72,
                probs[IDX_SLAP_SMACK] * 0.45,
            )
        )
        snap_p = float(probs[IDX_FINGER_SNAP])
        speech_p = float(max(probs[i] for i in IDX_SPEECH))
        other_mask = np.ones(probs.shape[0], dtype=bool)
        for ex_idx in _GESTURE_AND_AMBIENCE_INDICES:
            if 0 <= ex_idx < probs.shape[0]:
                other_mask[ex_idx] = False
        if clap_p >= 0.45:
            for sat_idx in _CLAP_SATURATION_INDICES:
                if 0 <= sat_idx < probs.shape[0]:
                    other_mask[sat_idx] = False
        catch_all_noise = float(np.max(probs[other_mask])) if np.any(other_mask) else 0.0
        named_noise = float(max(probs[i] for i in IDX_NOISE_IMPULSE))
        noise_p = max(catch_all_noise, named_noise)

        return {
            "ok": True,
            "scores": probs,
            "top_classes": top_classes,
            "clap_prob": round(clap_p, 4),
            "snap_prob": round(snap_p, 4),
            "hands_prob": round(float(probs[IDX_HANDS]), 4),
            "speech_prob": round(speech_p, 4),
            "noise_prob": round(noise_p, 4),
            "silence_prob": round(float(probs[IDX_SILENCE]), 4),
        }

    def verify_gesture(
        self,
        kind: Literal["clap", "snap"],
        audio_f32: np.ndarray,
        personal_matched: bool | None = None,
        personal_sim: float = 0.0,
    ) -> YamnetDecision:
        """Strict 3-class Stage-2 verifier (CLAP vs SNAP vs NOISE) fused with personal calibration."""
        res = self.classify(audio_f32)
        if not res.get("ok"):
            ok = personal_matched is not False
            pred: Literal["clap", "snap", "noise"] = kind if ok else "noise"
            return YamnetDecision(
                accepted=ok,
                reason="fallback_personal" if ok else "fallback_rejected",
                target_prob=0.0,
                speech_prob=0.0,
                noise_prob=0.0,
                top_classes=[],
                predicted_class=pred,
                clap_prob=1.0 if pred == "clap" else 0.0,
                snap_prob=1.0 if pred == "snap" else 0.0,
            )

        clap_p = float(res["clap_prob"])
        snap_p = float(res["snap_prob"])
        hands_p = float(res["hands_prob"])
        speech_p = float(res["speech_prob"])
        noise_p = float(res["noise_prob"])
        tops = list(res["top_classes"])

        def _dec(accepted: bool, reason: str, target_p: float, pred_cls: Literal["clap", "snap", "noise"]) -> YamnetDecision:
            return YamnetDecision(
                accepted=accepted,
                reason=reason,
                target_prob=target_p,
                speech_prob=speech_p,
                noise_prob=noise_p,
                top_classes=tops,
                predicted_class=pred_cls,
                clap_prob=clap_p,
                snap_prob=snap_p,
            )

        if kind == "clap":
            # 1. Strict 3-class rejection: speech or clear finger snap
            if speech_p >= 0.40 and clap_p < 0.15:
                return _dec(False, "yamnet_speech", clap_p, "noise")
            if snap_p >= 0.22 and snap_p > clap_p:
                return _dec(False, "yamnet_was_snap", clap_p, "snap")

            # 2. Unambiguous loud/close-mic CLAP winner (never blocked by acoustic saturation)
            if clap_p >= 0.45 and clap_p >= snap_p * 1.25 and speech_p < 0.35:
                return _dec(True, "yamnet_strong_clap", clap_p, "clap")

            # 3. Any stronger non-clap noise (glass/ping/chop/desk/typing/etc.) -> NOISE
            if noise_p >= 0.30 and clap_p < noise_p * 0.72:
                return _dec(False, "yamnet_noise", clap_p, "noise")

            # 4. Clear CLAP winner over both SNAP and NOISE
            if clap_p >= 0.26 and clap_p >= snap_p * 1.15 and clap_p >= noise_p * 0.72 and speech_p < 0.35:
                return _dec(True, "yamnet_strong_clap", clap_p, "clap")
            if clap_p >= 0.14 and clap_p > snap_p and clap_p >= noise_p * 0.80 and personal_matched is not False:
                return _dec(True, "hybrid_clap", clap_p, "clap")

            # 3. Personal match confirmed as clean non-speech/non-noise/non-snap impulse
            if personal_matched is True and clap_p >= 0.06 and clap_p >= snap_p and noise_p < 0.28 and speech_p < 0.25:
                return _dec(True, "personal_plus_yamnet_clap", clap_p, "clap")
            if personal_matched is True and personal_sim >= 0.78 and speech_p < 0.22 and noise_p < 0.22 and snap_p < 0.12:
                return _dec(True, "personal_clean_clap", clap_p, "clap")

            pred_rej: Literal["clap", "snap", "noise"] = "snap" if (snap_p >= 0.22 and snap_p > noise_p) else "noise"
            return _dec(False, "yamnet_low_clap", clap_p, pred_rej)

        # kind == "snap" (strict 3-class: must beat CLAP and NOISE so claps/knuckle cracks/pings never trigger sleep!)
        if speech_p >= 0.35 and snap_p < 0.15:
            return _dec(False, "yamnet_speech", snap_p, "noise")
        if clap_p >= 0.22 and clap_p > snap_p:
            return _dec(False, "yamnet_was_clap", snap_p, "clap")
        if noise_p >= 0.26 and snap_p < noise_p * 0.70:
            return _dec(False, "yamnet_crack_or_noise", snap_p, "noise")

        if snap_p >= 0.38 and snap_p >= clap_p * 1.15 and snap_p >= noise_p * 0.70:
            return _dec(True, "yamnet_strong_snap", snap_p, "snap")
        if snap_p >= 0.16 and snap_p > clap_p and snap_p >= noise_p * 0.70 and personal_matched is not False:
            return _dec(True, "hybrid_snap", snap_p, "snap")
        if personal_matched is True and snap_p >= 0.08 and snap_p >= clap_p and noise_p < 0.22:
            return _dec(True, "personal_plus_yamnet_snap", snap_p, "snap")
        if personal_matched is True and personal_sim >= 0.90 and speech_p < 0.15 and noise_p < 0.18 and clap_p < 0.15:
            return _dec(True, "personal_clean_snap", snap_p, "snap")

        pred_rej_s: Literal["clap", "snap", "noise"] = "clap" if (clap_p >= 0.22 and clap_p > noise_p) else "noise"
        return _dec(False, "yamnet_low_snap", snap_p, pred_rej_s)

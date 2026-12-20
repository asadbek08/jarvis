"""100% local offline Face ID (OpenCV YuNet + SFace ONNX) + hashed PIN fallback gate.

- Zero cloud calls, zero raw photos stored on disk.
- Persists ONLY a normalized 128-D face embedding vector (~/.jarvis-os/owner_face.npy)
  and an optional salted SHA-256 PIN hash (~/.jarvis-os/owner_pin.json).
- While enrolled and locked (Guest Mode), sensitive OS/browser/email/telegram tools are
  blocked at the agent layer until owner identity is verified via Face ID or PIN.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from jarvis.config import JarvisSettings

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

# SFace cosine similarity threshold (OpenCV official recommendation is 0.363; 0.44 is strict so others cannot unlock)
DEFAULT_COSINE_THRESHOLD = 0.44
REQUIRED_CONSECUTIVE_MATCHES = 3


class FaceAuthManager:
    def __init__(self, settings: JarvisSettings, unlock_ttl_seconds: int = 900) -> None:
        self.settings = settings
        self.unlock_ttl_seconds = unlock_ttl_seconds
        self.models_dir = settings.data_dir / "models"
        self.yunet_path = self.models_dir / "face_detection_yunet_2023mar.onnx"
        self.sface_path = self.models_dir / "face_recognition_sface_2021dec.onnx"
        self.embedding_path = settings.data_dir / "owner_face.npy"
        self.pin_path = settings.data_dir / "owner_pin.json"

        self._owner_name: str = "Sir"
        self._unlocked_until: float = 0.0
        self._last_score: float = 0.0
        self._consecutive_matches: int = 0
        self._last_match_ts: float = 0.0
        self._detector: Any = None
        self._recognizer: Any = None
        self._load_meta()

    def _load_meta(self) -> None:
        if self.pin_path.exists():
            try:
                data = json.loads(self.pin_path.read_text(encoding="utf-8"))
                self._owner_name = str(data.get("owner_name") or "Sir")
            except Exception:
                pass

    @property
    def is_opencv_available(self) -> bool:
        try:
            import cv2  # type: ignore

            return hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")
        except ImportError:
            return False

    @property
    def is_enrolled(self) -> bool:
        return self.embedding_path.exists()

    @property
    def has_pin(self) -> bool:
        if not self.pin_path.exists():
            return False
        try:
            return bool(json.loads(self.pin_path.read_text(encoding="utf-8")).get("pin_hash"))
        except Exception:
            return False

    @property
    def is_unlocked(self) -> bool:
        # If Face ID has never been enrolled, don't lock the user out!
        if not self.is_enrolled:
            return True
        return time.time() < self._unlocked_until

    def can_use_tool(self, tool_name: str) -> bool:
        """When Face ID is enrolled and locked, block ALL tools (zero access for others)."""
        if not self.is_enrolled or self.is_unlocked:
            return True
        return False

    def unlock(self, score: float = 1.0) -> None:
        self._unlocked_until = time.time() + self.unlock_ttl_seconds
        self._last_score = round(score, 4)
        self._consecutive_matches = REQUIRED_CONSECUTIVE_MATCHES

    def lock(self) -> None:
        self._unlocked_until = 0.0
        self._consecutive_matches = 0
        self._last_match_ts = 0.0

    def status(self) -> dict[str, Any]:
        now = time.time()
        rem = max(0, int(self._unlocked_until - now)) if self.is_enrolled else 0
        return {
            "available": self.is_opencv_available,
            "enrolled": self.is_enrolled,
            "has_pin": self.has_pin,
            "unlocked": self.is_unlocked,
            "owner_name": self._owner_name,
            "unlock_remaining_s": rem,
            "last_score": self._last_score,
            "models_ready": self.yunet_path.exists() and self.sface_path.exists(),
        }

    def ensure_models(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for path, url in ((self.yunet_path, YUNET_URL), (self.sface_path, SFACE_URL)):
            if path.exists() and path.stat().st_size > 10_000:
                continue
            with httpx.Client(timeout=90.0, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                path.write_bytes(resp.content)

    def _ensure_engines(self, width: int, height: int) -> tuple[Any, Any]:
        import cv2  # type: ignore

        self.ensure_models()
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path), "", (width, height), 0.75, 0.3, 5000
            )
        else:
            self._detector.setInputSize((width, height))
        if self._recognizer is None:
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        return self._detector, self._recognizer

    def _decode_image_b64(self, image_b64: str) -> Any:
        import cv2  # type: ignore

        raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid webcam image frame.")
        return img

    def analyze_frame(self, image_b64: str) -> dict[str, Any]:
        """Run real-time YuNet face detection + SFace 128-D embedding extraction.

        Returns normalized (0..1) bbox & 5 facial keypoints (eyes, nose, mouth corners)
        for live HUD biometric overlay rendering.
        """
        img = self._decode_image_b64(image_b64)
        h, w = img.shape[:2]
        detector, recognizer = self._ensure_engines(w, h)
        _, faces = detector.detect(img)
        if faces is None or len(faces) == 0:
            return {"face_count": 0, "bbox": None, "landmarks": [], "embedding": None}
        best = max(faces, key=lambda f: float(f[2] * f[3]))
        aligned = recognizer.alignCrop(img, best)
        feat = recognizer.feature(aligned).astype(np.float32).flatten()
        norm = float(np.linalg.norm(feat))
        emb = (feat / norm) if norm > 1e-8 else feat

        # YuNet row: [x, y, bw, bh, re_x, re_y, le_x, le_y, nt_x, nt_y, rcm_x, rcm_y, lcm_x, lcm_y, score]
        bbox = [
            round(float(best[0]) / w, 4),
            round(float(best[1]) / h, 4),
            round(float(best[2]) / w, 4),
            round(float(best[3]) / h, 4),
        ]
        landmarks = [
            [round(float(best[4]) / w, 4), round(float(best[5]) / h, 4)],
            [round(float(best[6]) / w, 4), round(float(best[7]) / h, 4)],
            [round(float(best[8]) / w, 4), round(float(best[9]) / h, 4)],
            [round(float(best[10]) / w, 4), round(float(best[11]) / h, 4)],
            [round(float(best[12]) / w, 4), round(float(best[13]) / h, 4)],
        ]
        return {
            "face_count": int(len(faces)),
            "bbox": bbox,
            "landmarks": landmarks,
            "embedding": emb,
        }

    def extract_embedding(self, image_b64: str) -> np.ndarray | None:
        """Detect the largest face in a base64 JPEG/PNG frame and return its L2-normalized 128-D SFace embedding."""
        return self.analyze_frame(image_b64)["embedding"]

    def set_pin(self, pin: str, owner_name: str = "Sir") -> None:
        clean_pin = pin.strip()
        self._owner_name = owner_name.strip() or "Sir"
        payload: dict[str, Any] = {"owner_name": self._owner_name}
        if clean_pin:
            salt = secrets.token_hex(16)
            digest = hashlib.pbkdf2_hmac("sha256", clean_pin.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
            payload["salt"] = salt
            payload["pin_hash"] = digest
        self.pin_path.parent.mkdir(parents=True, exist_ok=True)
        self.pin_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def verify_pin(self, pin: str) -> bool:
        if not self.pin_path.exists():
            return False
        try:
            data = json.loads(self.pin_path.read_text(encoding="utf-8"))
            salt = str(data.get("salt") or "")
            expected = str(data.get("pin_hash") or "")
            if not salt or not expected:
                return False
            got = hashlib.pbkdf2_hmac("sha256", pin.strip().encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
            if hmac.compare_digest(got, expected):
                self.unlock(score=1.0)
                return True
        except Exception:
            pass
        return False

    def enroll_owner(
        self,
        images_b64: list[str],
        owner_name: str = "Sir",
        pin: str = "",
    ) -> dict[str, Any]:
        if not self.is_opencv_available:
            raise RuntimeError("opencv-python-headless is not installed.")
        embeddings: list[np.ndarray] = []
        for img_b64 in images_b64:
            emb = self.extract_embedding(img_b64)
            if emb is not None:
                embeddings.append(emb)
        if not embeddings:
            return {"ok": False, "error": "No clear face detected. Ensure good lighting and look at the webcam."}

        mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        mean_emb = mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-8)
        self.embedding_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(self.embedding_path), mean_emb)
        self.set_pin(pin, owner_name=owner_name)
        self.unlock(score=1.0)
        return {
            "ok": True,
            "samples_used": len(embeddings),
            "owner_name": self._owner_name,
            "status": self.status(),
        }

    def verify_face(
        self,
        image_b64: str,
        threshold: float = DEFAULT_COSINE_THRESHOLD,
    ) -> dict[str, Any]:
        if not self.is_opencv_available:
            return {"ok": False, "matched": False, "score": 0.0, "face_count": 0, "bbox": None, "landmarks": [], "reason": "OpenCV unavailable"}

        analysis = self.analyze_frame(image_b64)
        emb = analysis["embedding"]
        if emb is None:
            self._consecutive_matches = 0
            return {
                "ok": True,
                "matched": False,
                "verified_frame": False,
                "confirm_count": 0,
                "confirm_required": REQUIRED_CONSECUTIVE_MATCHES,
                "score": 0.0,
                "face_count": 0,
                "bbox": None,
                "landmarks": [],
                "enrolled": self.is_enrolled,
                "reason": "No face detected in frame",
                "status": self.status(),
            }

        if not self.is_enrolled:
            return {
                "ok": True,
                "matched": False,
                "verified_frame": True,
                "confirm_count": 0,
                "confirm_required": REQUIRED_CONSECUTIVE_MATCHES,
                "score": 0.0,
                "face_count": analysis["face_count"],
                "bbox": analysis["bbox"],
                "landmarks": analysis["landmarks"],
                "enrolled": False,
                "reason": "Face detected — ready to enroll",
                "status": self.status(),
            }

        owner_emb = np.load(str(self.embedding_path)).astype(np.float32).flatten()
        score = float(np.dot(emb, owner_emb))
        frame_ok = score >= threshold
        now = time.time()
        if frame_ok:
            if (now - self._last_match_ts) <= 3.0:
                self._consecutive_matches += 1
            else:
                self._consecutive_matches = 1
            self._last_match_ts = now
        else:
            self._consecutive_matches = 0

        unlocked_now = frame_ok and (self._consecutive_matches >= REQUIRED_CONSECUTIVE_MATCHES or self.is_unlocked)
        if unlocked_now:
            self.unlock(score=score)
        return {
            "ok": True,
            "matched": unlocked_now,
            "verified_frame": frame_ok,
            "confirm_count": min(self._consecutive_matches, REQUIRED_CONSECUTIVE_MATCHES),
            "confirm_required": REQUIRED_CONSECUTIVE_MATCHES,
            "score": round(score, 4),
            "threshold": threshold,
            "face_count": analysis["face_count"],
            "bbox": analysis["bbox"],
            "landmarks": analysis["landmarks"],
            "enrolled": True,
            "owner_name": self._owner_name,
            "status": self.status(),
        }

    def reset_enrollment(self) -> None:
        if self.embedding_path.exists():
            self.embedding_path.unlink()
        if self.pin_path.exists():
            self.pin_path.unlink()
        self._unlocked_until = 0.0

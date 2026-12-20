"""Personal acoustic fingerprinting & template matching for Clap and Finger-Snap triggers.

100% local, pure NumPy (<0.5ms per 30ms frame at 16 kHz):
- Scale-invariant 32ms peak-centered 16-band log-FFT spectral shape (normalizes amplitude
  before log1p so soft and loud snaps produce identical spectral shapes).
- Time-domain physical impulse isolation over a +-220ms window (`wing_rms_ratio`,
  `wing_max_ratio`, `active_ms`, `sub_peaks`) that separates an isolated single finger snap
  or hand clap from high-frequency paper rustling, plastic crinkling, and typing clatter.
- Joint spectral + time-envelope prototype matching for `Reject Noise` so high-frequency
  paper/plastic negatives block crinkles WITHOUT pushing the snap threshold out of reach.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from jarvis.config import JarvisSettings

SAMPLE_RATE = 16000
N_BANDS = 16
_BAND_EDGES_HZ = np.geomspace(150.0, 7800.0, N_BANDS + 1)


def _to_shape_vec(vec: np.ndarray) -> np.ndarray:
    """Mean-center and L2-normalize a 16-band spectrum (Pearson spectral-shape vector)."""
    v = np.asarray(vec, dtype=np.float32).flatten()
    if v.size != N_BANDS:
        return np.zeros(N_BANDS, dtype=np.float32)
    centered = v - float(np.mean(v))
    norm = float(np.linalg.norm(centered))
    if norm > 1e-7:
        return (centered / norm).astype(np.float32)
    raw_norm = float(np.linalg.norm(v))
    return (v / raw_norm).astype(np.float32) if raw_norm > 1e-7 else np.zeros(N_BANDS, dtype=np.float32)


def _to_env_vec(fp: dict[str, Any]) -> np.ndarray:
    """5-D physical time-envelope feature vector separating crisp impulses from crinkles/rustles."""
    crest_norm = min(1.0, float(fp.get("crest", 1.0)) / 12.0)
    dur_norm = min(1.0, float(fp.get("dur_ms", 25.0)) / 120.0)
    wing_rms = min(1.0, float(fp.get("surround_ratio", 0.0)) * 5.0)
    wing_max = min(1.0, float(fp.get("wing_max_ratio", 0.0)) * 1.5)
    sub_pk = min(1.0, max(0.0, float(fp.get("sub_peaks", 1)) - 1.0) / 4.0)
    return np.array([crest_norm, dur_norm, wing_rms, wing_max, sub_pk], dtype=np.float32)


def _measure_impulse_isolation(
    seg: np.ndarray,
    peak_local_idx: int,
    peak_val: float,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[float, float, float, float, int]:
    """Compute (dur_ms, wing_rms_ratio, wing_max_ratio, active_ms, sub_peaks) around a peak.

    - Isolated Finger Snap: dur_ms ~ 5-35ms, wing_rms_ratio < 0.06, wing_max_ratio < 0.28,
      active_ms < 48ms, sub_peaks = 1-2.
    - Paper / Plastic Crinkle: high wing_rms_ratio (>= 0.065) or wing_max_ratio (>= 0.30) or
      active_ms (>= 50ms) or sub_peaks (>= 3) due to neighboring crackles & friction hiss.
    """
    if seg.size < 64 or peak_val <= 1e-6:
        return 20.0, 0.0, 0.0, 16.0, 1

    core_lo = max(0, peak_local_idx - int(sample_rate * 0.022))
    core_hi = min(seg.size, peak_local_idx + int(sample_rate * 0.060))
    core = np.abs(seg[core_lo:core_hi])
    above = np.where(core >= peak_val * 0.25)[0]
    dur_ms = float((above[-1] - above[0] + 1) * 1000.0 / sample_rate) if above.size >= 2 else 14.0

    # Outer context wings outside [-24ms, +58ms] around the peak
    pre_end = max(0, peak_local_idx - int(sample_rate * 0.024))
    post_start = min(seg.size, peak_local_idx + int(sample_rate * 0.058))
    wings: list[np.ndarray] = []
    if pre_end >= int(sample_rate * 0.018):
        wings.append(seg[:pre_end])
    if (seg.size - post_start) >= int(sample_rate * 0.020):
        wings.append(seg[post_start:])
    if wings:
        w_cat = np.concatenate(wings)
        wing_rms_ratio = float(np.sqrt(np.mean(w_cat * w_cat))) / peak_val
        wing_max_ratio = float(np.max(np.abs(w_cat))) / peak_val
    else:
        wing_rms_ratio = 0.0
        wing_max_ratio = 0.0

    # Short-time 4ms envelope across the window
    hop = max(16, int(sample_rate * 0.004))
    env = np.array(
        [float(np.max(np.abs(seg[i : i + hop]))) for i in range(0, seg.size - hop + 1, hop)],
        dtype=np.float32,
    )
    hop_ms = hop * 1000.0 / sample_rate
    active_hops = int(np.sum(env >= peak_val * 0.18))
    active_ms = float(active_hops * hop_ms)

    # Distinct 4ms envelope peaks >= 26% of peak separated by >= 12ms (3 hops)
    sub_peaks = 0
    last_pk_hop = -999
    min_sep_hops = max(2, int(round(0.012 * sample_rate / hop)))
    pk_thresh = peak_val * 0.26
    for h_idx in range(env.size):
        val = float(env[h_idx])
        if val < pk_thresh:
            continue
        left_ok = h_idx == 0 or val >= float(env[h_idx - 1])
        right_ok = h_idx == (env.size - 1) or val >= float(env[h_idx + 1])
        if left_ok and right_ok and (h_idx - last_pk_hop) >= min_sep_hops:
            sub_peaks += 1
            last_pk_hop = h_idx

    return (
        round(dur_ms, 1),
        round(wing_rms_ratio, 4),
        round(wing_max_ratio, 4),
        round(active_ms, 1),
        max(1, sub_peaks),
    )


def extract_spectral_fingerprint(audio_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    """Compute scale-invariant 16-band spectrum, centered spectral shape, and impulse isolation features."""
    x = np.asarray(audio_f32, dtype=np.float32).flatten()
    if x.size < 64:
        z = np.zeros(N_BANDS, dtype=np.float32)
        return {
            "vec": z,
            "shape_vec": z,
            "peak": 0.0,
            "rms": 0.0,
            "crest": 1.0,
            "hf_ratio": 0.0,
            "centroid_hz": 0.0,
            "dur_ms": 20.0,
            "surround_ratio": 0.0,
            "wing_max_ratio": 0.0,
            "active_ms": 16.0,
            "sub_peaks": 1,
        }

    x = x - float(np.mean(x))
    peak_idx = int(np.argmax(np.abs(x)))
    peak = float(np.abs(x[peak_idx]))

    # Localized 100ms window around peak for crest calculation
    c_lo = max(0, peak_idx - int(sample_rate * 0.025))
    c_hi = min(x.size, peak_idx + int(sample_rate * 0.075))
    c_seg = x[c_lo:c_hi]
    rms = float(np.sqrt(np.mean(c_seg * c_seg))) if c_seg.size else float(np.sqrt(np.mean(x * x)))
    crest = (peak / rms) if rms > 1e-6 else 1.0

    dur_ms, surround_ratio, wing_max_ratio, active_ms, sub_peaks = _measure_impulse_isolation(
        x, peak_idx, peak, sample_rate=sample_rate
    )

    # 32ms (512-sample at 16 kHz) Hann window centered tightly on the impact transient,
    # peak-normalized BEFORE log1p so soft and loud snaps share identical spectral shape!
    target_win = 512 if sample_rate <= 24000 else 1024
    win_len = min(target_win, max(256, 1 << (min(x.size, target_win) - 1).bit_length()))
    if x.size >= win_len:
        start = max(0, min(x.size - win_len, peak_idx - int(win_len * 0.38)))
        seg = x[start : start + win_len]
    else:
        seg = np.pad(x, (0, win_len - x.size))

    seg_peak = float(np.max(np.abs(seg)))
    seg_norm = (seg / seg_peak) if seg_peak > 1e-6 else seg
    windowed = seg_norm * np.hanning(win_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sample_rate)

    bands = np.zeros(N_BANDS, dtype=np.float32)
    for i in range(N_BANDS):
        mask = (freqs >= _BAND_EDGES_HZ[i]) & (freqs < _BAND_EDGES_HZ[i + 1])
        if np.any(mask):
            bands[i] = float(np.log1p(np.mean(spec[mask]) * 16.0))

    norm = float(np.linalg.norm(bands))
    vec = (bands / norm).astype(np.float32) if norm > 1e-7 else bands
    shape_vec = _to_shape_vec(vec)

    lo_mask = (freqs >= 150.0) & (freqs <= 1100.0)
    hi_mask = (freqs >= 2000.0) & (freqs <= 7400.0)
    lo_e = float(np.mean(spec[lo_mask])) if np.any(lo_mask) else 1e-6
    hi_e = float(np.mean(spec[hi_mask])) if np.any(hi_mask) else 0.0
    hf_ratio = hi_e / (lo_e + 1e-6)

    total_spec = float(np.sum(spec)) + 1e-8
    centroid_hz = float(np.sum(freqs * spec) / total_spec)

    return {
        "vec": vec,
        "shape_vec": shape_vec,
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "crest": round(crest, 3),
        "hf_ratio": round(hf_ratio, 3),
        "centroid_hz": round(centroid_hz, 1),
        "dur_ms": dur_ms,
        "surround_ratio": surround_ratio,
        "wing_max_ratio": wing_max_ratio,
        "active_ms": active_ms,
        "sub_peaks": sub_peaks,
    }


def extract_transients_from_clip(
    audio_f32: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    min_peak: float = 0.05,
    min_gap_ms: float = 150.0,
) -> list[dict[str, Any]]:
    """Slice a recording into candidate events with +-200ms context to expose rustling & multi-crackle."""
    x = np.asarray(audio_f32, dtype=np.float32).flatten()
    if x.size < int(sample_rate * 0.08):
        return []
    x = x - float(np.mean(x))

    hop = int(sample_rate * 0.02)
    frame_peaks = [float(np.max(np.abs(x[i : i + hop]))) for i in range(0, len(x) - hop + 1, hop)]
    if not frame_peaks:
        return []
    noise_peak = float(np.percentile(frame_peaks, 30))
    thresh = max(min_peak, noise_peak * 2.4 + 0.02)

    events: list[dict[str, Any]] = []
    min_gap_samples = int(sample_rate * (min_gap_ms / 1000.0))
    win_before = int(sample_rate * 0.18)
    win_after = int(sample_rate * 0.22)

    abs_x = np.abs(x)
    remaining = abs_x.copy()
    while len(events) < 14:
        idx = int(np.argmax(remaining))
        pk = float(remaining[idx])
        if pk < thresh:
            break
        start = max(0, idx - win_before)
        end = min(x.size, idx + win_after)
        seg = x[start:end]
        fp = extract_spectral_fingerprint(seg, sample_rate=sample_rate)
        fp["time_ms"] = round(idx * 1000.0 / sample_rate, 1)
        events.append(fp)

        lo_sup = max(0, idx - min_gap_samples)
        hi_sup = min(x.size, idx + min_gap_samples)
        remaining[lo_sup:hi_sup] = 0.0

    events.sort(key=lambda e: e["time_ms"])
    return events


class SoundProfileManager:
    """Stores, calibrates, hot-reloads, and matches personalized Clap / Finger-Snap templates."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.profile_path = settings.data_dir / "sound_profile.json"
        self._last_mtime: float = -1.0
        self._data: dict[str, Any] = {}
        self._clap_vec: np.ndarray | None = None
        self._snap_vec: np.ndarray | None = None
        self._clap_shape: np.ndarray | None = None
        self._snap_shape: np.ndarray | None = None
        self._neg_vecs: list[np.ndarray] = []
        self._neg_shapes: list[np.ndarray] = []
        self._neg_envs: list[np.ndarray] = []
        self.reload_if_changed()

    def reload_if_changed(self) -> bool:
        if not self.profile_path.exists():
            if self._last_mtime != 0.0:
                self._data = {}
                self._clap_vec = None
                self._snap_vec = None
                self._clap_shape = None
                self._snap_shape = None
                self._neg_vecs = []
                self._neg_shapes = []
                self._neg_envs = []
                self._last_mtime = 0.0
                return True
            return False
        mtime = self.profile_path.stat().st_mtime
        if mtime == self._last_mtime:
            return False
        try:
            raw = json.loads(self.profile_path.read_text(encoding="utf-8"))
            self._data = raw if isinstance(raw, dict) else {}
            self._clap_vec = (
                np.array(self._data["clap"]["template"], dtype=np.float32)
                if "clap" in self._data and self._data["clap"].get("template")
                else None
            )
            self._snap_vec = (
                np.array(self._data["snap"]["template"], dtype=np.float32)
                if "snap" in self._data and self._data["snap"].get("template")
                else None
            )
            self._clap_shape = _to_shape_vec(self._clap_vec) if self._clap_vec is not None else None
            self._snap_shape = _to_shape_vec(self._snap_vec) if self._snap_vec is not None else None
            neg_block = self._data.get("negative") or {}
            self._neg_vecs = [
                np.array(v, dtype=np.float32)
                for v in (neg_block.get("templates") or [])
                if len(v) == N_BANDS
            ]
            self._neg_shapes = [_to_shape_vec(v) for v in self._neg_vecs]
            raw_envs = neg_block.get("envelopes") or []
            self._neg_envs = [
                np.array(ev, dtype=np.float32) for ev in raw_envs if len(ev) == 5
            ]
            self._last_mtime = mtime
            return True
        except Exception:
            return False

    def _save(self) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        self._data["updated_at"] = time.time()
        self.profile_path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        self._last_mtime = -1.0
        self.reload_if_changed()

    def status(self) -> dict[str, Any]:
        self.reload_if_changed()
        clap = self._data.get("clap")
        snap = self._data.get("snap")
        noise = self._data.get("noise")
        neg = self._data.get("negative")
        return {
            "calibrated": bool(clap or snap),
            "noise_calibrated": bool(noise),
            "noise_rms": noise.get("rms") if noise else None,
            "clap": {
                "enrolled": bool(clap),
                "samples": clap.get("samples", 0) if clap else 0,
                "min_peak": clap.get("min_peak") if clap else None,
                "sim_threshold": self._get_shape_threshold("clap", clap) if clap else None,
                "centroid_hz": clap.get("centroid_hz") if clap else None,
                "gap_min_ms": clap.get("gap_min_ms") if clap else None,
                "gap_max_ms": clap.get("gap_max_ms") if clap else None,
            },
            "snap": {
                "enrolled": bool(snap),
                "samples": snap.get("samples", 0) if snap else 0,
                "min_peak": snap.get("min_peak") if snap else None,
                "sim_threshold": self._get_shape_threshold("snap", snap) if snap else None,
                "centroid_hz": snap.get("centroid_hz") if snap else None,
                "hf_ratio_min": snap.get("hf_ratio_min") if snap else None,
            },
            "negative": {
                "enrolled": bool(neg and neg.get("samples", 0) > 0),
                "samples": neg.get("samples", 0) if neg else 0,
            },
            "updated_at": self._data.get("updated_at"),
        }

    def enroll_noise(self, audio_f32: np.ndarray) -> dict[str, Any]:
        x = np.asarray(audio_f32, dtype=np.float32).flatten()
        if x.size < 400:
            return {"ok": False, "error": "Recording too short — stay quiet for 2 seconds."}
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)))
        peak = float(np.max(np.abs(x)))
        self._data["noise"] = {"rms": round(rms, 5), "peak": round(peak, 4), "updated_at": time.time()}
        self._save()
        return {"ok": True, "noise_rms": round(rms, 5), "noise_peak": round(peak, 4), "status": self.status()}

    def enroll_gesture(self, kind: str, audio_f32: np.ndarray) -> dict[str, Any]:
        if kind not in ("clap", "snap"):
            return {"ok": False, "error": "Kind must be 'clap' or 'snap'."}
        events = extract_transients_from_clip(audio_f32, min_peak=0.05)
        if not events:
            return {
                "ok": False,
                "error": f"No clear {kind} detected. Make 3-4 crisp {kind}s at normal desk distance.",
            }

        vecs = np.stack([e["vec"] for e in events], axis=0)
        mean_vec = np.mean(vecs, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        mean_vec = (mean_vec / norm) if norm > 1e-7 else mean_vec
        mean_shape = _to_shape_vec(mean_vec)

        shape_sims = [float(np.dot(e["shape_vec"], mean_shape)) for e in events]
        min_self_shape = float(min(shape_sims))

        peaks = [e["peak"] for e in events]
        crests = [e["crest"] for e in events]
        hf_ratios = [e["hf_ratio"] for e in events]
        centroids = [e["centroid_hz"] for e in events]
        durs = [e["dur_ms"] for e in events]
        envs = np.stack([_to_env_vec(e) for e in events], axis=0)
        mean_env = [round(float(v), 4) for v in np.mean(envs, axis=0)]

        noise_rms = float((self._data.get("noise") or {}).get("rms", 0.015))
        # Forgiving personal amplitude & crest floors so natural/softer snaps NEVER miss
        min_peak = round(min(0.16 if kind == "snap" else 0.22, max(noise_rms * 3.5 + 0.035, min(peaks) * 0.42, 0.065)), 4)
        min_crest = round(min(4.2 if kind == "snap" else 3.0, max(2.1, min(crests) * 0.60)), 3)
        hf_ratio_min = round(min(1.65 if kind == "snap" else 0.35, max(0.85 if kind == "snap" else 0.22, min(hf_ratios) * 0.62)), 3)
        max_dur_ms = round(max(68.0 if kind == "snap" else 130.0, min(240.0 if kind == "clap" else 140.0, max(durs) * 2.2 + 32.0)), 1)
        # Never push shape_threshold into 0.90+ territory where slight mic/angle changes fail!
        shape_threshold = round(max(0.54, min(0.72, min_self_shape - 0.18)), 3)

        entry: dict[str, Any] = {
            "template": [round(float(v), 5) for v in mean_vec],
            "envelope": mean_env,
            "samples": len(events),
            "min_peak": min_peak,
            "min_crest": min_crest,
            "hf_ratio_min": hf_ratio_min,
            "max_dur_ms": max_dur_ms,
            "shape_threshold": shape_threshold,
            "sim_threshold": shape_threshold,
            "centroid_hz": round(float(np.mean(centroids)), 1),
            "avg_peak": round(float(np.mean(peaks)), 3),
        }

        if kind == "clap" and len(events) >= 2:
            gaps = [
                events[i + 1]["time_ms"] - events[i]["time_ms"]
                for i in range(len(events) - 1)
                if 110.0 <= (events[i + 1]["time_ms"] - events[i]["time_ms"]) <= 900.0
            ]
            if gaps:
                entry["gap_min_ms"] = round(max(95.0, min(gaps) * 0.55), 1)
                entry["gap_max_ms"] = round(min(1100.0, max(gaps) * 1.65 + 100.0), 1)

        self._data[kind] = entry
        self._save()
        return {
            "ok": True,
            "kind": kind,
            "samples": len(events),
            "centroid_hz": entry["centroid_hz"],
            "min_peak": entry["min_peak"],
            "sim_threshold": entry["shape_threshold"],
            "status": self.status(),
        }

    def enroll_negative(self, audio_f32: np.ndarray) -> dict[str, Any]:
        """Accumulate negative noise prototypes (typing, speech, paper/plastic rustling) with envelopes."""
        events = extract_transients_from_clip(audio_f32, min_peak=0.03, min_gap_ms=95.0)
        if not events:
            x = np.asarray(audio_f32, dtype=np.float32).flatten()
            if x.size < 400:
                return {"ok": False, "error": "Negative recording too short."}
            thirds = np.array_split(x, min(3, max(1, x.size // 4000)))
            events = [extract_spectral_fingerprint(seg) for seg in thirds if seg.size >= 256]

        neg_prev = self._data.get("negative") or {}
        existing_raw = list(neg_prev.get("templates") or [])
        existing_envs = list(neg_prev.get("envelopes") or [])
        # Pad missing legacy envelopes with a typical rustle/noise envelope so lists stay aligned
        while len(existing_envs) < len(existing_raw):
            existing_envs.append([0.45, 0.45, 0.40, 0.55, 0.50])

        existing_shapes = [_to_shape_vec(np.array(v, dtype=np.float32)) for v in existing_raw if len(v) == N_BANDS]

        for ev in events[:10]:
            cand_vec = [round(float(v), 5) for v in ev["vec"]]
            cand_env = [round(float(v), 4) for v in _to_env_vec(ev)]
            cand_shape = ev["shape_vec"]
            if any(float(np.dot(cand_shape, es)) > 0.992 for es in existing_shapes):
                continue
            existing_raw.append(cand_vec)
            existing_envs.append(cand_env)
            existing_shapes.append(cand_shape)

        if len(existing_raw) > 24:
            existing_raw = existing_raw[-24:]
            existing_envs = existing_envs[-24:]

        self._data["negative"] = {
            "samples": len(existing_raw),
            "templates": existing_raw,
            "envelopes": existing_envs,
            "updated_at": time.time(),
        }
        self._save()
        return {"ok": True, "samples": len(existing_raw), "status": self.status()}

    def _get_shape_threshold(self, kind: str, entry: dict[str, Any]) -> float:
        """Return forgiving spectral-shape threshold (capping legacy over-tightened 0.93 values!)."""
        raw = float(entry.get("shape_threshold", entry.get("sim_threshold", 0.62)))
        return round(max(0.52, min(0.72, raw)), 3)

    def _is_crinkle_or_rustle_envelope(self, kind: str, fp: dict[str, Any]) -> str:
        """Return non-empty reason if the time-domain context proves continuous rustle / multi-crackle."""
        wing_rms = float(fp.get("surround_ratio", 0.0))
        wing_max = float(fp.get("wing_max_ratio", 0.0))
        active_ms = float(fp.get("active_ms", 16.0))
        sub_peaks = int(fp.get("sub_peaks", 1))

        if kind == "snap":
            # A real finger snap is ONE isolated <40ms ballistic spike surrounded by room quiet!
            if sub_peaks >= 3:
                return "multi_crackle"
            if wing_max > 0.30:
                return "multi_crackle"
            if wing_rms > 0.068:
                return "continuous_rustle"
            if active_ms > 52.0:
                return "continuous_rustle"
        else:
            # A single clap inside a double-clap pair has at least ~130ms gap before the 2nd clap
            if wing_rms > 0.14:
                return "continuous_rustle"
            if active_ms > 115.0:
                return "continuous_rustle"
            if sub_peaks >= 5:
                return "multi_crackle"
        return ""

    def _joint_negative_score(self, fp: dict[str, Any]) -> tuple[float, bool]:
        """Compute negative noise match combining spectral shape AND crinkle/rustle time-envelope.

        Crucial rule: If `fp` has a clean, isolated single-spike impulse envelope
        (`wing_max <= 0.22`, `wing_rms <= 0.045`, `sub_peaks <= 2`, `active_ms <= 36ms`),
        high-frequency paper/plastic spectral overlap is penalized so real finger snaps are
        NEVER mistakenly rejected as paper/plastic noise!
        """
        if not self._neg_shapes:
            return 0.0, False

        ev_shape = fp["shape_vec"]
        ev_env = _to_env_vec(fp)
        is_clean_isolated_spike = (
            float(fp.get("wing_max_ratio", 0.0)) <= 0.24
            and float(fp.get("surround_ratio", 0.0)) <= 0.050
            and int(fp.get("sub_peaks", 1)) <= 2
            and float(fp.get("active_ms", 16.0)) <= 40.0
            and float(fp.get("crest", 1.0)) >= 4.2
        )

        best_joint = 0.0
        for idx, ns in enumerate(self._neg_shapes):
            spec_sim = max(0.0, float(np.dot(ev_shape, ns)))
            if idx < len(self._neg_envs):
                ne = self._neg_envs[idx]
                env_dist = float(np.linalg.norm(ev_env - ne))
                env_sim = max(0.0, 1.0 - env_dist * 0.75)
                joint = 0.62 * spec_sim + 0.38 * env_sim
            else:
                joint = spec_sim * (0.62 if is_clean_isolated_spike else 0.92)

            # Never let a high-frequency rustle template claim a clean isolated ballistic snap spike!
            if is_clean_isolated_spike:
                joint *= 0.68
            best_joint = max(best_joint, joint)

        return round(best_joint, 3), is_clean_isolated_spike

    def _evaluate_fp(
        self,
        kind: str,
        fp: dict[str, Any],
        peak_override: float | None = None,
        crest_override: float | None = None,
        dur_override: float | None = None,
        sensitivity_mult: float = 1.0,
    ) -> tuple[bool | None, float, float, str]:
        """Core classifier shared by live wake_daemon (`match_transient`) and calibration UI (`test_clip`)."""
        entry = self._data.get(kind)
        tmpl_shape = self._clap_shape if kind == "clap" else self._snap_shape
        if not entry or tmpl_shape is None:
            return None, 0.0, 0.0, "unenrolled"

        ev_shape = fp["shape_vec"]
        sim = max(0.0, float(np.dot(ev_shape, tmpl_shape)))
        neg_joint, is_clean_spike = self._joint_negative_score(fp)

        # 1. Time-domain anti-crackle / anti-rustle isolation check FIRST (catches paper & plastic!)
        env_reject = self._is_crinkle_or_rustle_envelope(kind, fp)
        if env_reject:
            return False, round(sim, 3), max(neg_joint, 0.85), env_reject

        # 2. Joint spectral + envelope negative prototype check (only rejects non-isolated / low-frequency noises)
        if self._neg_shapes and not is_clean_spike:
            if neg_joint >= sim + 0.02 or (neg_joint >= 0.82 and sim < 0.72):
                return False, round(sim, 3), neg_joint, "negative_prototype"
        elif self._neg_shapes and is_clean_spike:
            # Even for a clean spike (e.g. a single keyboard key press or desk knock!), reject if
            # its spectral shape matches a recorded keyboard/desk negative MUCH better than snap/clap
            raw_neg_spec = max(max(0.0, float(np.dot(ev_shape, ns))) for ns in self._neg_shapes)
            if sim < 0.45 and raw_neg_spec > sim + 0.25:
                return False, round(sim, 3), round(raw_neg_spec, 3), "negative_prototype"

        # 3. Honor real calibrated physical & spectral gates (prevents dull knuckle cracks / desk pops
        # from masquerading as a calibrated high-crest, high-centroid finger snap)
        peak = float(peak_override if peak_override is not None else fp["peak"])
        crest = float(crest_override if crest_override is not None else fp["crest"])
        dur_ms = float(dur_override if dur_override is not None else fp.get("dur_ms", 20.0))

        if kind == "snap":
            req_peak = min(0.32, max(0.14, float(entry.get("min_peak", 0.14)) * 0.90)) * sensitivity_mult
            req_crest = min(7.2, max(4.2, float(entry.get("min_crest", 4.5)) * 0.68))
            max_dur = max(62.0, float(entry.get("max_dur_ms", 65.0)))
            req_hf = min(2.4, max(1.2, float(entry.get("hf_ratio_min", 1.2)) * 0.90))
        else:
            req_peak = min(0.22, float(entry.get("min_peak", 0.10))) * sensitivity_mult
            req_crest = min(2.6, float(entry.get("min_crest", 2.4)) * 0.65)
            max_dur = max(135.0, float(entry.get("max_dur_ms", 140.0)))
            req_hf = min(0.35, float(entry.get("hf_ratio_min", 0.22)) * 0.80)
        req_sim = self._get_shape_threshold(kind, entry)

        if peak < req_peak:
            return False, round(sim, 3), neg_joint, "too_quiet"
        if crest < req_crest:
            return False, round(sim, 3), neg_joint, "low_crest"
        if dur_ms > max_dur:
            return False, round(sim, 3), neg_joint, "too_long"
        if float(fp["hf_ratio"]) < req_hf:
            return False, round(sim, 3), neg_joint, "low_hf"
        if kind == "snap" and entry.get("centroid_hz"):
            target_c = float(entry["centroid_hz"])
            ev_c = float(fp.get("centroid_hz") or 0.0)
            if ev_c < target_c * 0.72 or ev_c > target_c * 1.40:
                return False, round(sim, 3), neg_joint, "centroid_mismatch"
        if sim < req_sim:
            return False, round(sim, 3), neg_joint, "low_similarity"

        return True, round(sim, 3), neg_joint, ""

    def match_transient(
        self,
        kind: str,
        window_f32: np.ndarray,
        peak: float,
        crest: float,
        dur_ms: float,
        sensitivity_mult: float = 1.0,
    ) -> tuple[bool | None, float]:
        """Match a live transient context window against the user's enrolled profile."""
        self.reload_if_changed()
        entry = self._data.get(kind)
        if not entry:
            return None, 0.0
        fp = extract_spectral_fingerprint(window_f32)
        eff_crest = max(crest, float(fp["crest"]))
        eff_dur = min(dur_ms, float(fp["dur_ms"])) if dur_ms > 0 else float(fp["dur_ms"])
        matched, sim, _neg, _reason = self._evaluate_fp(
            kind,
            fp,
            peak_override=max(peak, float(fp["peak"])),
            crest_override=eff_crest,
            dur_override=eff_dur,
            sensitivity_mult=sensitivity_mult,
        )
        return matched, sim

    def test_clip(self, audio_f32: np.ndarray) -> dict[str, Any]:
        """Evaluate a 2.2s live test clip using the exact same full classifier + burst density check."""
        self.reload_if_changed()
        x = np.asarray(audio_f32, dtype=np.float32).flatten()
        events = extract_transients_from_clip(x, min_peak=0.045)
        if not events:
            return {
                "ok": True,
                "events": 0,
                "clap_score": 0.0,
                "snap_score": 0.0,
                "neg_score": 0.0,
                "detected": "none",
                "rejected_reason": "",
            }

        # Clip-level burst/rustle detector across the whole 2.2s clip:
        # A single finger snap has 1 isolated event (or 2 well-spaced snaps); paper/plastic crinkling
        # produces rapid clusters (< 260ms apart) or sustained active frames across the clip!
        min_inter_gap_ms = min(
            (events[i + 1]["time_ms"] - events[i]["time_ms"] for i in range(len(events) - 1)),
            default=9999.0,
        )
        global_pk = max(e["peak"] for e in events)
        hop_20ms = int(SAMPLE_RATE * 0.02)
        if x.size >= hop_20ms and global_pk > 0.04:
            xc = x - float(np.mean(x))
            f_pks = [float(np.max(np.abs(xc[i : i + hop_20ms]))) for i in range(0, xc.size - hop_20ms + 1, hop_20ms)]
            noise_fl = float(np.percentile(f_pks, 25))
            active_20ms_frames = sum(1 for p in f_pks if p > max(noise_fl * 3.0 + 0.018, global_pk * 0.14))
        else:
            active_20ms_frames = 1

        # Paper/plastic rustling over 2s lights up many 20ms frames (>= 11 frames = 220ms+ of activity)
        # or produces >= 3 rapid crackle events / tight <230ms crinkle pairs (unlike a single snap!)
        is_clip_snap_crinkle = (
            len(events) >= 3
            or min_inter_gap_ms < 230.0
            or active_20ms_frames >= 10
        )
        is_clip_clap_crinkle = (
            len(events) >= 4
            or active_20ms_frames >= 16
        )

        best_clap = 0.0
        best_snap = 0.0
        best_clap_neg = 0.0
        best_snap_neg = 0.0
        snap_match_neg: float | None = None
        clap_match_neg: float | None = None
        clap_matched = False
        snap_matched = False
        clap_reasons: list[str] = []
        snap_reasons: list[str] = []

        for ev in events:
            if self._clap_shape is not None:
                cm, cs, cn, cr = self._evaluate_fp("clap", ev, sensitivity_mult=0.80)
                best_clap = max(best_clap, cs)
                best_clap_neg = max(best_clap_neg, cn)
                if cm and not is_clip_clap_crinkle:
                    clap_matched = True
                    clap_match_neg = cn if clap_match_neg is None else min(clap_match_neg, cn)
                elif cr:
                    clap_reasons.append(cr)
                elif is_clip_clap_crinkle:
                    clap_reasons.append("multi_crackle")

            if self._snap_shape is not None:
                sm, ss, sn, sr = self._evaluate_fp("snap", ev, sensitivity_mult=0.80)
                best_snap = max(best_snap, ss)
                best_snap_neg = max(best_snap_neg, sn)
                if sm and not is_clip_snap_crinkle:
                    snap_matched = True
                    snap_match_neg = sn if snap_match_neg is None else min(snap_match_neg, sn)
                elif sr:
                    snap_reasons.append(sr)
                elif is_clip_snap_crinkle:
                    snap_reasons.append("multi_crackle")
                    best_snap_neg = max(best_snap_neg, 0.88)

        detected = "none"
        rejected_reason = ""
        if snap_matched and best_snap >= best_clap:
            detected = "snap"
            best_neg = snap_match_neg if snap_match_neg is not None else best_snap_neg
        elif clap_matched:
            detected = "clap"
            best_neg = clap_match_neg if clap_match_neg is not None else best_clap_neg
        else:
            best_neg = best_snap_neg if best_snap >= best_clap else best_clap_neg
            # Pick reasons from whichever gesture the sound was closer to (never cross-poison!)
            primary_reasons = snap_reasons if best_snap >= best_clap else clap_reasons
            if not primary_reasons:
                primary_reasons = snap_reasons or clap_reasons
            if any(r in ("multi_crackle", "continuous_rustle", "negative_prototype") for r in primary_reasons):
                detected = "rejected_noise"
                if "multi_crackle" in primary_reasons:
                    rejected_reason = "multi-crackle friction (paper/plastic)"
                elif "continuous_rustle" in primary_reasons:
                    rejected_reason = "continuous rustle/speech envelope"
                else:
                    rejected_reason = "matched enrolled Reject Noise profile"
            elif primary_reasons:
                r0 = primary_reasons[0]
                friendly = {
                    "too_quiet": "too quiet — snap slightly closer",
                    "low_crest": "not spiky enough for a snap/clap",
                    "too_long": "sound lasted too long",
                    "low_hf": "not enough high-frequency snap crack",
                    "low_similarity": "spectral pitch differed — re-record 3-4 snaps once",
                }
                rejected_reason = friendly.get(r0, r0)

        return {
            "ok": True,
            "events": len(events),
            "clap_score": round(best_clap, 3),
            "snap_score": round(best_snap, 3),
            "neg_score": round(best_neg, 3),
            "clap_matched": clap_matched,
            "snap_matched": snap_matched,
            "detected": detected,
            "rejected_reason": rejected_reason,
            "centroid_hz": events[0]["centroid_hz"],
            "peak": events[0]["peak"],
        }

    def reset(self) -> None:
        if self.profile_path.exists():
            self.profile_path.unlink()
        self._data = {}
        self._clap_vec = None
        self._snap_vec = None
        self._clap_shape = None
        self._snap_shape = None
        self._neg_vecs = []
        self._neg_shapes = []
        self._neg_envs = []
        self._last_mtime = 0.0

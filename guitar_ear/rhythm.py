from __future__ import annotations

import math
import random

import numpy as np


RHYTHM_FEATURES = 8


def _normalize_pulse_bpm(bpm: float) -> float:
    """Fold half/double-time ambiguity into a stable musical pulse band."""
    value = float(bpm)
    while value > 140.0:
        value *= 0.5
    while value < 70.0:
        value *= 2.0
    return value


def estimate_rhythm_from_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    max_seconds: float = 45.0,
) -> dict[str, float | bool | str]:
    """Estimate tempo and phase from audio only (never from attack labels).

    The estimate is intentionally lightweight so the same concept can later be
    reproduced in the browser. Spectral-flux autocorrelation finds a pulse;
    phase is chosen by aligning that pulse to peaks in the onset envelope.
    """
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return {'available': False, 'method': 'spectral-flux-autocorrelation-v1'}

    limit = min(audio.size, int(round(max_seconds * sample_rate)))
    audio = audio[:limit]
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-5:
        return {'available': False, 'method': 'spectral-flux-autocorrelation-v1'}
    audio = audio / max(peak, 1e-6)

    n_fft = 1024
    hop = 320  # 50 Hz at 16 kHz: sufficient for tempo/phase conditioning.
    window = np.hanning(n_fft).astype(np.float32)
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))

    frame_count = 1 + max(0, (audio.size - n_fft) // hop)
    flux = np.zeros(frame_count, dtype=np.float32)
    previous = None
    for index in range(frame_count):
        start = index * hop
        frame = audio[start:start + n_fft]
        if frame.size < n_fft:
            frame = np.pad(frame, (0, n_fft - frame.size))
        mag = np.abs(np.fft.rfft(frame * window)).astype(np.float32)
        norm = float(np.linalg.norm(mag))
        if norm > 1e-8:
            mag /= norm
        if previous is not None:
            diff = mag - previous
            flux[index] = float(np.maximum(diff, 0.0).sum())
        previous = mag

    if flux.size < 32 or float(np.std(flux)) < 1e-6:
        return {'available': False, 'method': 'spectral-flux-autocorrelation-v1'}

    # Robustly suppress the floor while retaining transient peaks.
    floor = float(np.median(flux))
    envelope = np.maximum(flux - floor, 0.0)
    scale = float(np.percentile(envelope, 95))
    if scale <= 1e-8:
        return {'available': False, 'method': 'spectral-flux-autocorrelation-v1'}
    envelope = np.clip(envelope / scale, 0.0, 3.0)

    frame_rate = sample_rate / hop
    min_bpm, max_bpm = 60.0, 200.0
    min_lag = max(1, int(round(frame_rate * 60.0 / max_bpm)))
    max_lag = min(envelope.size - 2, int(round(frame_rate * 60.0 / min_bpm)))
    lags = []
    scores = []
    centered = envelope - float(envelope.mean())
    for lag in range(min_lag, max_lag + 1):
        left = centered[:-lag]
        right = centered[lag:]
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        score = float(np.dot(left, right) / denom) if denom > 1e-9 else 0.0
        lags.append(lag)
        scores.append(score)

    if not scores:
        return {'available': False, 'method': 'spectral-flux-autocorrelation-v1'}

    best_index = int(np.argmax(scores))
    best_lag = float(lags[best_index])
    raw_bpm = 60.0 * frame_rate / best_lag
    pulse_bpm = _normalize_pulse_bpm(raw_bpm)
    pulse_period = 60.0 / pulse_bpm
    period_frames = pulse_period * frame_rate

    # Search one pulse period for the phase that crosses the strongest onset
    # evidence. A +-1 frame neighborhood makes the phase estimate less brittle.
    phase_count = max(1, int(round(period_frames)))
    best_phase = 0
    best_phase_score = -1.0
    for offset in range(phase_count):
        positions = []
        cursor = float(offset)
        while cursor < envelope.size:
            idx = int(round(cursor))
            lo = max(0, idx - 1)
            hi = min(envelope.size, idx + 2)
            if lo < hi:
                positions.append(float(np.max(envelope[lo:hi])))
            cursor += period_frames
        score = float(np.mean(positions)) if positions else 0.0
        if score > best_phase_score:
            best_phase_score = score
            best_phase = offset

    autocorr = float(scores[best_index])
    confidence = float(np.clip((autocorr - 0.05) / 0.45, 0.0, 1.0))
    phase_seconds = best_phase / frame_rate
    slot_seconds = pulse_period / 2.0

    return {
        'available': True,
        'method': 'spectral-flux-autocorrelation-v1',
        'raw_bpm': round(raw_bpm, 4),
        'pulse_bpm': round(pulse_bpm, 4),
        'pulse_period_seconds': round(pulse_period, 7),
        'phase_seconds': round(phase_seconds, 7),
        'slot_seconds': round(slot_seconds, 7),
        'confidence': round(confidence, 6),
        'autocorrelation': round(autocorr, 6),
    }


def make_rhythm_features(
    n_frames: int,
    hop_seconds: float,
    crop_start_seconds: float,
    slot_seconds: float | None,
    phase_seconds: float | None,
    confidence: float | None,
    available: bool,
    training: bool = False,
    dropout_probability: float = 0.20,
) -> np.ndarray:
    """Build per-frame tempo/phase conditioning without attack-label leakage."""
    features = np.zeros((n_frames, RHYTHM_FEATURES), dtype=np.float32)
    if not available or not slot_seconds or slot_seconds <= 1e-4 or phase_seconds is None:
        return features

    if training and random.random() < dropout_probability:
        return features

    slot = float(slot_seconds)
    phase = float(phase_seconds)
    conf = float(confidence or 0.0)
    if training:
        # Prevent dependence on a perfect beat tracker.
        slot *= math.exp(random.gauss(0.0, 0.025))
        phase += random.uniform(-0.04, 0.04)
        conf *= random.uniform(0.70, 1.0)

    pulse = slot * 2.0
    times = crop_start_seconds + np.arange(n_frames, dtype=np.float32) * float(hop_seconds)
    pulse_frac = np.mod((times - phase) / pulse, 1.0)
    slot_frac = np.mod((times - phase) / slot, 1.0)
    distance = np.minimum(slot_frac, 1.0 - slot_frac) * 2.0
    slot_rate_bpm = 60.0 / slot
    tempo_norm = float(np.clip(math.log2(max(slot_rate_bpm, 1e-6) / 120.0) / 2.0, -1.0, 1.0))

    features[:, 0] = np.sin(2.0 * np.pi * pulse_frac)
    features[:, 1] = np.cos(2.0 * np.pi * pulse_frac)
    features[:, 2] = np.sin(2.0 * np.pi * slot_frac)
    features[:, 3] = np.cos(2.0 * np.pi * slot_frac)
    features[:, 4] = 1.0 - distance  # 1 on-grid, 0 halfway between slots.
    features[:, 5] = tempo_norm
    features[:, 6] = np.clip(conf, 0.0, 1.0)
    features[:, 7] = 1.0
    return features

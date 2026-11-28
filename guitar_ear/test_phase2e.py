from __future__ import annotations

import math

import numpy as np
import torch

from model import GuitarEar
from model_phase2e import GuitarEarRhythm
from rhythm import estimate_rhythm_from_waveform, make_rhythm_features


def click_track(bpm: float, seconds: float = 20.0, sample_rate: int = 16000) -> np.ndarray:
    audio = np.zeros(int(seconds * sample_rate), dtype=np.float32)
    period = 60.0 / bpm
    for time in np.arange(0.25, seconds, period):
        start = int(round(time * sample_rate))
        length = min(160, audio.size - start)
        if length <= 0:
            continue
        env = np.exp(-np.arange(length, dtype=np.float32) / 24.0)
        carrier = np.where(np.arange(length) % 2 == 0, 1.0, -1.0).astype(np.float32)
        audio[start:start + length] += 0.8 * env * carrier
    return audio


def test_tempo() -> None:
    expected_slots = {120.0: 0.25, 72.0: 60.0 / 72.0 / 2.0}
    for bpm, expected_slot in expected_slots.items():
        result = estimate_rhythm_from_waveform(click_track(bpm), 16000)
        assert result['available'], result
        slot = float(result['slot_seconds'])
        assert abs(slot - expected_slot) < 0.035, (bpm, result)
        assert float(result['confidence']) >= 0.25, result
        features = make_rhythm_features(
            n_frames=301,
            hop_seconds=0.01,
            crop_start_seconds=0.0,
            slot_seconds=slot,
            phase_seconds=float(result['phase_seconds']),
            confidence=float(result['confidence']),
            available=True,
            training=False,
        )
        assert features.shape == (301, 8)
        assert np.allclose(features[:, 7], 1.0)
        print(f'RHYTHM_OK target={bpm} pulse={result["pulse_bpm"]} slot={slot:.4f} confidence={result["confidence"]}')


def test_model_parity() -> None:
    torch.manual_seed(7)
    base = GuitarEar().eval()
    conditioned = GuitarEarRhythm().eval()
    conditioned.load_state_dict(base.state_dict(), strict=False)

    waveform = torch.randn(2, 48000) * 0.05
    zero = torch.zeros(2, 301, 8)
    available = torch.zeros(2, 301, 8)
    available[..., 0] = torch.sin(torch.linspace(0, 8 * math.pi, 301))
    available[..., 1] = torch.cos(torch.linspace(0, 8 * math.pi, 301))
    available[..., 4] = 1.0
    available[..., 6] = 0.9
    available[..., 7] = 1.0

    with torch.no_grad():
        base_out = base(waveform)
        zero_out = conditioned(waveform, zero)
        initial_rhythm_out = conditioned(waveform, available)

    p_diff = float((base_out['presence_logits'] - zero_out['presence_logits']).abs().max())
    a_diff = float((base_out['attack_logits'] - zero_out['attack_logits']).abs().max())
    initial_rhythm_diff = float((base_out['attack_logits'] - initial_rhythm_out['attack_logits']).abs().max())
    assert p_diff < 1e-6, p_diff
    assert a_diff < 1e-6, a_diff
    assert initial_rhythm_diff < 1e-6, initial_rhythm_diff

    # Even after the residual develops a bias, unavailable rhythm must remain
    # mathematically identical to the frozen Phase-2d acoustic output.
    with torch.no_grad():
        conditioned.rhythm_residual[-1].bias.fill_(0.5)
        zero_after = conditioned(waveform, zero)
        available_after = conditioned(waveform, available)
    zero_after_diff = float((base_out['attack_logits'] - zero_after['attack_logits']).abs().max())
    available_after_diff = float((base_out['attack_logits'] - available_after['attack_logits']).abs().mean())
    assert zero_after_diff < 1e-6, zero_after_diff
    assert available_after_diff > 0.1, available_after_diff
    print(f'PHASE2E_PARITY_OK zero_diff={zero_after_diff:.8f} conditioned_mean_delta={available_after_diff:.4f}')


if __name__ == '__main__':
    test_tempo()
    test_model_parity()

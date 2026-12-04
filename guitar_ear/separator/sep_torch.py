"""Torch pieces shared by training and evaluation: contract STFT/iSTFT, `separate`, losses.

STFT contract (plan 3.2, same as bench/separator/dsp.mjs): 22.05 kHz mono, n_fft 2048, hop 512,
periodic Hann, center=True with reflect padding, bins 0..1023 kept (Nyquist dropped/zeroed).
Model input = (re, im) / chunk RMS (floor 1e-5, as chunking.chunk_rms); the mask is applied to
the unscaled spectrum, so the estimate scales with the mixture.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from guitar_ear.separator.model import HOP, N_BINS, N_FFT

RMS_FLOOR = 1e-5
_WINDOWS: dict[tuple, torch.Tensor] = {}


def _window(n: int, device, dtype=torch.float32) -> torch.Tensor:
    key = (n, str(device), dtype)
    if key not in _WINDOWS:
        _WINDOWS[key] = torch.hann_window(n, periodic=True, device=device, dtype=dtype)
    return _WINDOWS[key]


def stft(x: torch.Tensor) -> torch.Tensor:
    """[B, N] float -> complex [B, 1024, T]."""
    spec = torch.stft(x.float(), N_FFT, HOP, window=_window(N_FFT, x.device), center=True,
                      pad_mode='reflect', return_complex=True)
    return spec[:, :N_BINS]


def istft(spec: torch.Tensor, length: int) -> torch.Tensor:
    """complex [B, 1024, T] -> [B, length] (Nyquist row zeroed)."""
    full = F.pad(spec, (0, 0, 0, 1))
    return torch.istft(full, N_FFT, HOP, window=_window(N_FFT, spec.device), center=True, length=length)


def chunk_rms(x: torch.Tensor) -> torch.Tensor:
    """[B, N] -> [B] RMS with the contract floor."""
    return x.float().pow(2).mean(dim=-1).sqrt().clamp_min(RMS_FLOOR)


def separate(model: torch.nn.Module, mix: torch.Tensor, amp: bool = False):
    """mix [B, N] -> (estimate [B, N], est_spec complex [B, 1024, T], mix_spec, presence_logits [B, T]).

    The network runs under fp16 autocast when `amp`; STFT, mask application and iSTFT stay fp32.
    """
    X = stft(mix)
    r = chunk_rms(mix)[:, None, None]
    inp = torch.stack([X.real, X.imag], dim=1) / r[:, None]          # [B, 2, 1024, T]
    with torch.autocast(device_type=mix.device.type, dtype=torch.float16, enabled=amp):
        out = model(inp)
    mask, presence = out[0].float(), out[1].float()
    mr, mi = mask[:, 0], mask[:, 1]
    Y = torch.complex(mr * X.real - mi * X.imag, mr * X.imag + mi * X.real)
    return istft(Y, mix.shape[-1]), Y, X, presence


# ---------------------------------------------------------------- losses (plan 3.2)
def _mag(x: torch.Tensor, n_fft: int) -> torch.Tensor:
    return torch.stft(x, n_fft, n_fft // 4, window=_window(n_fft, x.device), center=True,
                      pad_mode='reflect', return_complex=True).abs()


def presence_labels(target_spec: torch.Tensor, mix_spec: torch.Tensor, db: float = -40.0) -> torch.Tensor:
    """[B, T] 1 where the target frame energy is above `db` relative to the mix frame energy."""
    te = target_spec.abs().pow(2).sum(dim=1)
    me = mix_spec.abs().pow(2).sum(dim=1)
    return (te > me * (10.0 ** (db / 10.0)) + 1e-12).float()


def separation_loss(est: torch.Tensor, Y: torch.Tensor, X: torch.Tensor, presence: torch.Tensor,
                    mix: torch.Tensor, target: torch.Tensor, silent: torch.Tensor, hard_neg: torch.Tensor,
                    w_presence: float = 0.1, w_mr: float = 0.5, w_energy: float = 1.0) -> tuple[torch.Tensor, dict]:
    """L1 complex STFT + L1 wave + 0.5 x multi-resolution magnitude L1 + 0.1 x BCE(presence),
    plus an output-energy term on target-silent frames (x2 for hard negatives, M5/M6).
    Silent-target examples (M5) use the energy term (and BCE) only. Everything is computed on
    signals divided by the mixture RMS, so the loss does not depend on loudness."""
    r = chunk_rms(mix)
    rs = r[:, None]
    S = stft(target)
    est_n, tgt_n = est / rs, target / rs
    Yn, Sn, Xn = Y / r[:, None, None], S / r[:, None, None], X / r[:, None, None]

    spec_l1 = ((Yn.real - Sn.real).abs() + (Yn.imag - Sn.imag).abs()).mean(dim=(1, 2))
    wave_l1 = (est_n - tgt_n).abs().mean(dim=1)
    mr = sum((_mag(est_n, n) - _mag(tgt_n, n)).abs().mean(dim=(1, 2)) for n in (512, 1024, 2048)) / 3.0
    rec = spec_l1 + wave_l1 + w_mr * mr

    labels = presence_labels(S, X)                                    # [B, T]
    off = 1.0 - labels
    frame_out = Yn.abs().mean(dim=1)                                  # [B, T]
    frame_in = Xn.abs().mean(dim=1) + 1e-6
    energy = (frame_out / frame_in * off).sum(dim=1) / off.sum(dim=1).clamp_min(1.0)
    weight = 1.0 + hard_neg.float()
    bce = F.binary_cross_entropy_with_logits(presence, labels, reduction='none').mean(dim=1)

    not_silent = 1.0 - silent.float()
    per_ex = not_silent * rec + w_energy * weight * energy + w_presence * bce
    parts = {
        'loss': per_ex.mean().item(), 'rec': (rec * not_silent).sum().item() / max(1.0, not_silent.sum().item()),
        'energy': energy.mean().item(), 'bce': bce.mean().item(),
        'presence_frac': labels.mean().item(),
    }
    return per_ex.mean(), parts

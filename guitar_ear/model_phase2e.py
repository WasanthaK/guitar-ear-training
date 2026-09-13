from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from model import GuitarEar
from rhythm import RHYTHM_FEATURES


class GuitarEarRhythm(GuitarEar):
    """Phase-2e Guitar Ear with rhythm-conditioned attack residual.

    Presence remains purely acoustic. The original Phase-2d attack head also
    remains intact; rhythm contributes only a residual term whose final layer
    is initialized to zero. The residual is explicitly gated by the rhythm
    availability channel, so zero/missing rhythm is exactly Phase-2d.
    """

    def __init__(self, sample_rate: int = 16000, rhythm_features: int = RHYTHM_FEATURES) -> None:
        super().__init__(sample_rate=sample_rate)
        self.rhythm_features = rhythm_features
        self.rhythm_encoder = nn.Sequential(
            nn.Linear(rhythm_features, 32),
            nn.SiLU(),
            nn.Dropout(0.10),
        )
        self.rhythm_residual = nn.Sequential(
            nn.Linear(192 + 32, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.rhythm_residual[-1].weight)
        nn.init.zeros_(self.rhythm_residual[-1].bias)

    def _align_rhythm(self, rhythm: torch.Tensor | None, frames: int, batch: int, device, dtype) -> torch.Tensor:
        if rhythm is None:
            return torch.zeros(batch, frames, self.rhythm_features, device=device, dtype=dtype)
        rhythm = rhythm.to(device=device, dtype=dtype)
        if rhythm.ndim == 2:
            rhythm = rhythm.unsqueeze(0)
        if rhythm.shape[0] != batch:
            raise ValueError(f'rhythm batch mismatch: audio={batch} rhythm={rhythm.shape[0]}')
        if rhythm.shape[-1] != self.rhythm_features:
            raise ValueError(f'rhythm feature mismatch: expected={self.rhythm_features} got={rhythm.shape[-1]}')
        if rhythm.shape[1] != frames:
            rhythm = F.interpolate(
                rhythm.transpose(1, 2),
                size=frames,
                mode='linear',
                align_corners=False,
            ).transpose(1, 2)
        return rhythm

    def forward(self, waveform: torch.Tensor, rhythm: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = self.frontend(waveform)
        x = self.encoder(x.unsqueeze(1))
        x = x.mean(dim=2).transpose(1, 2)
        x, _ = self.temporal(x)
        x = self.dropout(x)

        presence_logits = self.presence_head(x).squeeze(-1)
        acoustic_attack_logits = self.attack_head(x).squeeze(-1)

        rhythm = self._align_rhythm(
            rhythm,
            frames=x.shape[1],
            batch=x.shape[0],
            device=x.device,
            dtype=x.dtype,
        )
        availability = rhythm[..., 7].clamp(0.0, 1.0)
        rhythm_embedding = self.rhythm_encoder(rhythm)
        raw_delta = self.rhythm_residual(torch.cat([x, rhythm_embedding], dim=-1)).squeeze(-1)
        rhythm_delta = raw_delta * availability

        return {
            'presence_logits': presence_logits,
            'attack_logits': acoustic_attack_logits + rhythm_delta,
            'acoustic_attack_logits': acoustic_attack_logits,
            'rhythm_attack_delta': rhythm_delta,
        }


def load_phase2d_checkpoint(model: GuitarEarRhythm, checkpoint: dict) -> tuple[list[str], list[str]]:
    missing, unexpected = model.load_state_dict(checkpoint['model_state'], strict=False)
    allowed_missing = {
        'rhythm_encoder.0.weight',
        'rhythm_encoder.0.bias',
        'rhythm_residual.0.weight',
        'rhythm_residual.0.bias',
        'rhythm_residual.3.weight',
        'rhythm_residual.3.bias',
    }
    bad_missing = [name for name in missing if name not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f'Phase-2d checkpoint mismatch: missing={bad_missing} unexpected={unexpected}')
    return list(missing), list(unexpected)


def freeze_phase2d_backbone(model: GuitarEarRhythm) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in (model.rhythm_encoder, model.rhythm_residual):
        for parameter in module.parameters():
            parameter.requires_grad = True

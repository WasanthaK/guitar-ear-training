from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model_phase2e import GuitarEarRhythm


class GuitarEarRhythmCore(nn.Module):
    """Exportable Phase-2e core after the normalized log-mel frontend."""

    def __init__(self, model: GuitarEarRhythm) -> None:
        super().__init__()
        self.encoder = model.encoder
        self.temporal = model.temporal
        self.dropout = model.dropout
        self.presence_head = model.presence_head
        self.attack_head = model.attack_head
        self.rhythm_encoder = model.rhythm_encoder
        self.rhythm_residual = model.rhythm_residual

    def forward(self, log_mel: torch.Tensor, rhythm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(log_mel.unsqueeze(1))
        x = x.mean(dim=2).transpose(1, 2)
        x, _ = self.temporal(x)
        x = self.dropout(x)
        presence_logits = self.presence_head(x).squeeze(-1)
        acoustic_attack_logits = self.attack_head(x).squeeze(-1)
        availability = rhythm[..., 7].clamp(0.0, 1.0)
        rhythm_embedding = self.rhythm_encoder(rhythm)
        raw_delta = self.rhythm_residual(torch.cat([x, rhythm_embedding], dim=-1)).squeeze(-1)
        return presence_logits, acoustic_attack_logits + raw_delta * availability


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--calibration-output', required=True)
    parser.add_argument('--opset', type=int, default=18)
    parser.add_argument('--atol', type=float, default=1e-4)
    parser.add_argument('--rtol', type=float, default=1e-4)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model = GuitarEarRhythm(sample_rate=int(checkpoint.get('sample_rate', 16000)))
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    core = GuitarEarRhythmCore(model).eval()

    output = Path(args.output)
    calibration_output = Path(args.calibration_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    calibration_output.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(1965)
    log_mel = torch.randn(1, 96, 301, dtype=torch.float32)
    rhythm = torch.randn(1, 301, 8, dtype=torch.float32)
    rhythm[..., 6] = torch.sigmoid(rhythm[..., 6])
    rhythm[..., 7] = 1.0

    with torch.inference_mode():
        torch_presence, torch_attack = core(log_mel, rhythm)
        torch_zero_presence, torch_zero_attack = core(log_mel, torch.zeros_like(rhythm))

    # The legacy exporter is intentional. It is the same stable path used for
    # the browser Phase-2d BiGRU and avoids the newer dynamo exporter's Windows
    # console/output issues while preserving the standard ONNX GRU operator.
    torch.onnx.export(
        core,
        (log_mel, rhythm),
        output,
        input_names=['log_mel', 'rhythm'],
        output_names=['presence_logits', 'attack_logits'],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(str(output)))
    session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    ort_presence, ort_attack = session.run(None, {'log_mel': log_mel.numpy(), 'rhythm': rhythm.numpy()})
    np.testing.assert_allclose(ort_presence, torch_presence.numpy(), rtol=args.rtol, atol=args.atol)
    np.testing.assert_allclose(ort_attack, torch_attack.numpy(), rtol=args.rtol, atol=args.atol)
    zeros = np.zeros_like(rhythm.numpy())
    ort_zero_presence, ort_zero_attack = session.run(None, {'log_mel': log_mel.numpy(), 'rhythm': zeros})
    np.testing.assert_allclose(ort_zero_presence, torch_zero_presence.numpy(), rtol=args.rtol, atol=args.atol)
    np.testing.assert_allclose(ort_zero_attack, torch_zero_attack.numpy(), rtol=args.rtol, atol=args.atol)

    calibration = {
        'model': 'guitar-ear-v0.2e-rhythm',
        'selected_seed': 29,
        'selection_basis': 'best validation rhythm-conditioned attack F1 among seeds 7,17,29',
        'sample_rate': 16000,
        'window_seconds': 3.0,
        'frames': 301,
        'rhythm_features': 8,
        'presence_frame_threshold': 0.35,
        'presence_segment_threshold': 0.375,
        'attack_threshold': 0.50,
        'attack_threshold_basis': 'seed29 validation threshold sweep',
        'rhythm_feature_order': [
            'sin_pulse_phase','cos_pulse_phase','sin_slot_phase','cos_slot_phase',
            'slot_proximity','tempo_norm','rhythm_confidence','rhythm_available'
        ]
    }
    calibration_output.write_text(json.dumps(calibration, indent=2) + '\n', encoding='utf-8')

    print(f'PHASE2E_ONNX_EXPORT_OK path={output}')
    print(f'ONNX_SIZE_MB={output.stat().st_size / (1024 * 1024):.3f}')
    print('INPUTS=log_mel[1,96,301],rhythm[1,301,8]')
    print('OUTPUTS=presence_logits[1,301],attack_logits[1,301]')
    print(f'PARITY_ATOL={args.atol} PARITY_RTOL={args.rtol}')


if __name__ == '__main__':
    main()

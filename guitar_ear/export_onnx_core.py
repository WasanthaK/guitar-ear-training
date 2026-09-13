from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from guitar_ear.model import GuitarEar


class GuitarEarCore(nn.Module):
    """Exportable Guitar Ear network after the normalized log-mel frontend.

    Input:
        log_mel: [batch, 96, frames] float32
    Outputs:
        presence_logits: [batch, frames]
        attack_logits: [batch, frames]
    """

    def __init__(self, model: GuitarEar) -> None:
        super().__init__()
        self.encoder = model.encoder
        self.temporal = model.temporal
        self.dropout = model.dropout
        self.presence_head = model.presence_head
        self.attack_head = model.attack_head

    def forward(self, log_mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(log_mel.unsqueeze(1))
        x = x.mean(dim=2).transpose(1, 2)
        x, _ = self.temporal(x)
        x = self.dropout(x)
        return (
            self.presence_head(x).squeeze(-1),
            self.attack_head(x).squeeze(-1),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--frames', type=int, default=301)
    parser.add_argument('--atol', type=float, default=1e-4)
    parser.add_argument('--rtol', type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    sample_rate = int(checkpoint.get('sample_rate', 16000))

    model = GuitarEar(sample_rate=sample_rate)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    core = GuitarEarCore(model).eval()
    torch.manual_seed(1965)
    example = torch.randn(1, 96, args.frames, dtype=torch.float32)

    with torch.inference_mode():
        torch_presence, torch_attack = core(example)

    torch.onnx.export(
        core,
        example,
        output_path,
        input_names=['log_mel'],
        output_names=['presence_logits', 'attack_logits'],
        dynamic_axes={
            'log_mel': {2: 'frames'},
            'presence_logits': {1: 'frames'},
            'attack_logits': {1: 'frames'},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )

    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)

    session = ort.InferenceSession(str(output_path), providers=['CPUExecutionProvider'])
    ort_presence, ort_attack = session.run(None, {'log_mel': example.numpy()})

    np.testing.assert_allclose(
        ort_presence,
        torch_presence.numpy(),
        rtol=args.rtol,
        atol=args.atol,
    )
    np.testing.assert_allclose(
        ort_attack,
        torch_attack.numpy(),
        rtol=args.rtol,
        atol=args.atol,
    )

    dynamic_example = torch.randn(1, 96, 417, dtype=torch.float32)
    with torch.inference_mode():
        dyn_presence, dyn_attack = core(dynamic_example)
    ort_dyn_presence, ort_dyn_attack = session.run(None, {'log_mel': dynamic_example.numpy()})
    np.testing.assert_allclose(ort_dyn_presence, dyn_presence.numpy(), rtol=args.rtol, atol=args.atol)
    np.testing.assert_allclose(ort_dyn_attack, dyn_attack.numpy(), rtol=args.rtol, atol=args.atol)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f'ONNX_EXPORT_OK path={output_path}')
    print(f'ONNX_SIZE_MB={size_mb:.3f}')
    print(f'SAMPLE_RATE={sample_rate}')
    print(f'INPUT=log_mel[1,96,frames]')
    print(f'OUTPUTS=presence_logits,attack_logits')
    print(f'PARITY_ATOL={args.atol} PARITY_RTOL={args.rtol}')


if __name__ == '__main__':
    main()

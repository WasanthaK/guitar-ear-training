from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import GuitarEarDataset
from model import GuitarEar
from train import focal_bce_with_logits


def mib(value: int) -> float:
    return value / (1024.0 * 1024.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--steps', type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the training memory smoke test')

    device = torch.device('cuda')
    free_before, total = torch.cuda.mem_get_info()
    print(f'GPU={torch.cuda.get_device_name(0)}', flush=True)
    print(f'free_before_MiB={mib(free_before):.1f}', flush=True)
    print(f'total_MiB={mib(total):.1f}', flush=True)

    dataset = GuitarEarDataset(args.manifest, 'train', crop_seconds=3.0, training=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    batch = next(iter(loader))

    model = GuitarEar().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, args.steps + 1):
        waveform = batch['waveform'].to(device, non_blocking=True)
        presence = batch['presence'].to(device, non_blocking=True)
        attack = batch['attack'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        out = model(waveform)
        min_frames = min(out['presence_logits'].shape[1], presence.shape[1], attack.shape[1])
        p_logits = out['presence_logits'][:, :min_frames]
        a_logits = out['attack_logits'][:, :min_frames]
        p_target = presence[:, :min_frames]
        a_target = attack[:, :min_frames]
        presence_loss = F.binary_cross_entropy_with_logits(p_logits, p_target)
        attack_loss = focal_bce_with_logits(a_logits, a_target)
        loss = presence_loss + 2.0 * attack_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        torch.cuda.synchronize()
        print(
            f'step={step} loss={float(loss.detach().cpu()):.6f} '
            f'allocated_MiB={mib(torch.cuda.memory_allocated(device)):.1f} '
            f'reserved_MiB={mib(torch.cuda.memory_reserved(device)):.1f}',
            flush=True,
        )

    free_after, _ = torch.cuda.mem_get_info()
    print(f'peak_allocated_MiB={mib(torch.cuda.max_memory_allocated(device)):.1f}', flush=True)
    print(f'peak_reserved_MiB={mib(torch.cuda.max_memory_reserved(device)):.1f}', flush=True)
    print(f'free_after_MiB={mib(free_after):.1f}', flush=True)
    print('TRAINING_MEMORY_SMOKE_OK=true', flush=True)


if __name__ == '__main__':
    main()

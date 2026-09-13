from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from data_phase2e import GuitarEarRhythmDataset
from model import GuitarEar
from model_phase2e import GuitarEarRhythm
from train import metrics


def make_loader(dataset, batch_size: int, num_workers: int, device: torch.device):
    kwargs = {
        'dataset': dataset,
        'batch_size': batch_size,
        'shuffle': False,
        'num_workers': num_workers,
        'pin_memory': device.type == 'cuda',
    }
    if num_workers > 0:
        kwargs['prefetch_factor'] = 2
        kwargs['persistent_workers'] = True
    return DataLoader(**kwargs)


@torch.no_grad()
def collect(base, conditioned, loader, device) -> dict[str, torch.Tensor | float]:
    base_attack, zero_attack, rhythm_attack, targets = [], [], [], []
    base_presence, conditioned_presence = [], []
    max_zero_diff = 0.0
    max_presence_diff = 0.0
    available_rows = 0
    total_rows = 0

    for batch in loader:
        waveform = batch['waveform'].to(device, non_blocking=True)
        rhythm = batch['rhythm'].to(device, non_blocking=True)
        zero = torch.zeros_like(rhythm)
        attack = batch['attack']
        supervised = batch['attack_supervised'].bool()

        base_out = base(waveform)
        zero_out = conditioned(waveform, zero)
        rhythm_out = conditioned(waveform, rhythm)
        frames = min(base_out['attack_logits'].shape[1], attack.shape[1])

        max_zero_diff = max(
            max_zero_diff,
            float((base_out['attack_logits'][:, :frames] - zero_out['attack_logits'][:, :frames]).abs().max().cpu()),
        )
        max_presence_diff = max(
            max_presence_diff,
            float((base_out['presence_logits'][:, :frames] - rhythm_out['presence_logits'][:, :frames]).abs().max().cpu()),
        )
        base_presence.append(base_out['presence_logits'][:, :frames].cpu())
        conditioned_presence.append(rhythm_out['presence_logits'][:, :frames].cpu())

        if bool(supervised.any()):
            base_attack.append(base_out['attack_logits'][:, :frames].cpu()[supervised])
            zero_attack.append(zero_out['attack_logits'][:, :frames].cpu()[supervised])
            rhythm_attack.append(rhythm_out['attack_logits'][:, :frames].cpu()[supervised])
            targets.append(attack[:, :frames][supervised])

        available_rows += int(batch['rhythm_available'].sum().item())
        total_rows += int(batch['rhythm_available'].numel())

    return {
        'base_attack': torch.cat(base_attack),
        'zero_attack': torch.cat(zero_attack),
        'rhythm_attack': torch.cat(rhythm_attack),
        'targets': torch.cat(targets),
        'max_zero_vs_phase2d': max_zero_diff,
        'max_presence_diff': max_presence_diff,
        'rhythm_available_fraction': available_rows / max(total_rows, 1),
    }


def best_threshold(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, dict[str, float]]:
    best_t = 0.5
    best = {'precision': 0.0, 'recall': 0.0, 'f1': -1.0}
    for step in range(4, 37):  # 0.10 .. 0.90 by 0.025
        threshold = step * 0.025
        result = metrics(logits, targets, threshold=threshold)
        if result['f1'] > best['f1']:
            best_t, best = threshold, result
    return best_t, best


def evaluate_with_threshold(logits: torch.Tensor, targets: torch.Tensor, threshold: float) -> dict[str, float]:
    result = metrics(logits, targets, threshold=threshold)
    return {'threshold': threshold, **result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--phase2d-checkpoint', required=True)
    parser.add_argument('--phase2e-checkpoint', required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    phase2d_checkpoint = torch.load(args.phase2d_checkpoint, map_location=device)
    phase2e_checkpoint = torch.load(args.phase2e_checkpoint, map_location=device)

    base = GuitarEar().to(device).eval()
    base.load_state_dict(phase2d_checkpoint['model_state'])
    conditioned = GuitarEarRhythm().to(device).eval()
    conditioned.load_state_dict(phase2e_checkpoint['model_state'])

    val_ds = GuitarEarRhythmDataset(args.manifest, 'val', training=False, rhythm_dropout=0.0)
    test_ds = GuitarEarRhythmDataset(args.manifest, 'test', training=False, rhythm_dropout=0.0)
    val = collect(base, conditioned, make_loader(val_ds, args.batch_size, args.num_workers, device), device)
    test = collect(base, conditioned, make_loader(test_ds, args.batch_size, args.num_workers, device), device)

    base_t, base_val = best_threshold(val['base_attack'], val['targets'])
    rhythm_t, rhythm_val = best_threshold(val['rhythm_attack'], val['targets'])
    zero_t, zero_val = best_threshold(val['zero_attack'], val['targets'])

    report = {
        'device': str(device),
        'validation': {
            'phase2d_audio_only': {'threshold': base_t, **base_val},
            'phase2e_zero_rhythm': {'threshold': zero_t, **zero_val},
            'phase2e_rhythm': {'threshold': rhythm_t, **rhythm_val},
            'max_zero_vs_phase2d_logit_diff': val['max_zero_vs_phase2d'],
            'max_presence_logit_diff': val['max_presence_diff'],
            'rhythm_available_fraction': val['rhythm_available_fraction'],
        },
        'test': {
            'phase2d_audio_only': evaluate_with_threshold(test['base_attack'], test['targets'], base_t),
            'phase2e_zero_rhythm': evaluate_with_threshold(test['zero_attack'], test['targets'], zero_t),
            'phase2e_rhythm': evaluate_with_threshold(test['rhythm_attack'], test['targets'], rhythm_t),
            'max_zero_vs_phase2d_logit_diff': test['max_zero_vs_phase2d'],
            'max_presence_logit_diff': test['max_presence_diff'],
            'rhythm_available_fraction': test['rhythm_available_fraction'],
        },
    }
    report['test']['rhythm_f1_gain_vs_phase2d'] = (
        report['test']['phase2e_rhythm']['f1'] - report['test']['phase2d_audio_only']['f1']
    )
    report['test']['rhythm_precision_gain_vs_phase2d'] = (
        report['test']['phase2e_rhythm']['precision'] - report['test']['phase2d_audio_only']['precision']
    )
    report['test']['rhythm_recall_gain_vs_phase2d'] = (
        report['test']['phase2e_rhythm']['recall'] - report['test']['phase2d_audio_only']['recall']
    )

    if report['validation']['max_zero_vs_phase2d_logit_diff'] > 1e-5 or report['test']['max_zero_vs_phase2d_logit_diff'] > 1e-5:
        raise RuntimeError('Zero-rhythm ablation is no longer equivalent to Phase-2d')
    if report['validation']['max_presence_logit_diff'] > 1e-5 or report['test']['max_presence_logit_diff'] > 1e-5:
        raise RuntimeError('Phase-2e unexpectedly changed the acoustic presence path')

    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

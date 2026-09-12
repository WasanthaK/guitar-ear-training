from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import GuitarEarDataset
from model import GuitarEar
from train import metrics


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def balanced_sampler(dataset: GuitarEarDataset) -> WeightedRandomSampler:
    positives = sum(item.guitar_present is True for item in dataset.items)
    negatives = sum(item.guitar_present is False for item in dataset.items)
    if positives == 0 or negatives == 0:
        raise ValueError(f'Phase 2 requires positive and negative rows; positives={positives} negatives={negatives}')

    pos_weight = 0.5 / positives
    neg_weight = 0.5 / negatives
    weights = [pos_weight if item.guitar_present is True else neg_weight for item in dataset.items]
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


def make_loader(dataset, batch_size: int, training: bool, num_workers: int, device: torch.device, prefetch_factor: int):
    kwargs = {
        'dataset': dataset,
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': device.type == 'cuda',
    }
    if training:
        kwargs['sampler'] = balanced_sampler(dataset)
    else:
        kwargs['shuffle'] = False
    if num_workers > 0:
        kwargs['prefetch_factor'] = prefetch_factor
        kwargs['persistent_workers'] = True
    return DataLoader(**kwargs)


def masked_attack_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    supervised_rows: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal attack loss only where attack labels are trustworthy.

    GuitarSet positives and non-guitar negatives are attack-supervised. NSynth
    guitar positives have presence labels but no attack annotations, so they
    must not be interpreted as attack-negative examples.
    """
    supervised_rows = supervised_rows.to(dtype=torch.bool, device=logits.device)
    if not bool(supervised_rows.any()):
        return logits.sum() * 0.0

    selected_logits = logits[supervised_rows]
    selected_targets = targets[supervised_rows]
    bce = F.binary_cross_entropy_with_logits(selected_logits, selected_targets, reduction='none')
    probs = torch.sigmoid(selected_logits)
    pt = selected_targets * probs + (1.0 - selected_targets) * (1.0 - probs)
    alpha_t = selected_targets * alpha + (1.0 - selected_targets) * (1.0 - alpha)
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


def run_epoch(model, loader, optimizer, device, training: bool) -> dict[str, float]:
    model.train(training)
    total_loss = 0.0
    batches = 0
    presence_logits_all = []
    presence_targets_all = []
    attack_logits_all = []
    attack_targets_all = []
    supervised_attack_rows = 0
    total_rows = 0

    for batch in loader:
        waveform = batch['waveform'].to(device, non_blocking=True)
        presence = batch['presence'].to(device, non_blocking=True)
        attack = batch['attack'].to(device, non_blocking=True)
        attack_supervised = batch['attack_supervised'].to(device, non_blocking=True).bool()

        with torch.set_grad_enabled(training):
            out = model(waveform)
            min_frames = min(out['presence_logits'].shape[1], presence.shape[1], attack.shape[1])
            p_logits = out['presence_logits'][:, :min_frames]
            a_logits = out['attack_logits'][:, :min_frames]
            p_target = presence[:, :min_frames]
            a_target = attack[:, :min_frames]

            presence_loss = F.binary_cross_entropy_with_logits(p_logits, p_target)
            attack_loss = masked_attack_focal_loss(a_logits, a_target, attack_supervised)
            loss = presence_loss + 2.0 * attack_loss

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

        total_loss += float(loss.detach().cpu())
        batches += 1
        total_rows += int(attack_supervised.numel())
        supervised_attack_rows += int(attack_supervised.sum().item())
        presence_logits_all.append(p_logits.detach().cpu())
        presence_targets_all.append(p_target.detach().cpu())
        if bool(attack_supervised.any()):
            mask_cpu = attack_supervised.detach().cpu()
            attack_logits_all.append(a_logits.detach().cpu()[mask_cpu])
            attack_targets_all.append(a_target.detach().cpu()[mask_cpu])

    p = metrics(torch.cat(presence_logits_all), torch.cat(presence_targets_all))
    if attack_logits_all:
        a = metrics(torch.cat(attack_logits_all), torch.cat(attack_targets_all))
    else:
        a = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    return {
        'loss': total_loss / max(batches, 1),
        'presence_f1': p['f1'],
        'presence_precision': p['precision'],
        'presence_recall': p['recall'],
        'attack_f1': a['f1'],
        'attack_precision': a['precision'],
        'attack_recall': a['recall'],
        'attack_supervised_fraction': supervised_attack_rows / max(total_rows, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--init-checkpoint', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--crop-seconds', type=float, default=3.0)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--out', required=True)
    parser.add_argument('--latest-out', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--training-phase', default='phase2_guitarset_nsynth_presence')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)
    print(f'phase={args.training_phase}; balanced guitar-positive + non-guitar-negative sampling', flush=True)
    print(
        f'batch_size={args.batch_size} num_workers={args.num_workers} '
        f'prefetch_factor={args.prefetch_factor} pin_memory={device.type == "cuda"}',
        flush=True,
    )

    train_ds = GuitarEarDataset(args.manifest, 'train', crop_seconds=args.crop_seconds, training=True)
    val_ds = GuitarEarDataset(args.manifest, 'val', crop_seconds=args.crop_seconds, training=False)
    print(
        f'train_rows={len(train_ds)} train_positive={sum(x.guitar_present is True for x in train_ds.items)} '
        f'train_negative={sum(x.guitar_present is False for x in train_ds.items)} '
        f'train_attack_unsupervised={sum(x.attack_supervised is False for x in train_ds.items)}',
        flush=True,
    )
    print(
        f'val_rows={len(val_ds)} val_positive={sum(x.guitar_present is True for x in val_ds.items)} '
        f'val_negative={sum(x.guitar_present is False for x in val_ds.items)} '
        f'val_attack_unsupervised={sum(x.attack_supervised is False for x in val_ds.items)}',
        flush=True,
    )

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device, args.prefetch_factor)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, device, args.prefetch_factor)

    model = GuitarEar().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out_path = Path(args.out)
    latest_path = Path(args.latest_out)
    resume_path = Path(args.resume) if args.resume else latest_path
    init_path = Path(args.init_checkpoint)

    best = -1.0
    start_epoch = 1
    if resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        if 'optimizer_state' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state'])
        best = float(checkpoint.get('best_score', -1.0))
        completed_epoch = int(checkpoint.get('epoch', 0))
        start_epoch = completed_epoch + 1
        print(f'resumed_phase2_from={resume_path} completed_epoch={completed_epoch} best_score={best:.4f}', flush=True)
    else:
        checkpoint = torch.load(init_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        print(
            f'initialized_from_phase1={init_path} phase1_epoch={checkpoint.get("epoch")} '
            f'phase1_best_attack_f1={checkpoint.get("best_score")}',
            flush=True,
        )

    if start_epoch > args.epochs:
        print(f'nothing_to_do: checkpoint already completed epoch {start_epoch - 1} of {args.epochs}', flush=True)
        return

    for epoch in range(start_epoch, args.epochs + 1):
        train_stats = run_epoch(model, train_loader, optimizer, device, training=True)
        val_stats = run_epoch(model, val_loader, optimizer, device, training=False)

        # Presence is the new objective while supervised attack performance remains
        # part of model selection so fine-tuning cannot silently destroy Phase 1.
        score = 0.65 * val_stats['presence_f1'] + 0.35 * val_stats['attack_f1']
        payload = {'epoch': epoch, 'train': train_stats, 'val': val_stats, 'score': score}
        print(json.dumps(payload), flush=True)

        common = {
            'model_state': model.state_dict(),
            'sample_rate': 16000,
            'hop_seconds': model.hop_seconds,
            'best_score': max(best, score),
            'epoch': epoch,
            'selection_metric': '0.65*presence_f1 + 0.35*supervised_attack_f1',
            'training_phase': args.training_phase,
            'validation_presence_f1': val_stats['presence_f1'],
            'validation_attack_f1': val_stats['attack_f1'],
        }

        if score > best:
            best = score
            common['best_score'] = best
            atomic_torch_save(common, out_path)
            print(
                f'saved_best {out_path} epoch={epoch} score={best:.4f} '
                f'presence_f1={val_stats["presence_f1"]:.4f} attack_f1={val_stats["attack_f1"]:.4f}',
                flush=True,
            )

        latest_payload = dict(common)
        latest_payload['best_score'] = best
        latest_payload['optimizer_state'] = optimizer.state_dict()
        atomic_torch_save(latest_payload, latest_path)
        print(f'saved_resume {latest_path} completed_epoch={epoch}', flush=True)


if __name__ == '__main__':
    main()

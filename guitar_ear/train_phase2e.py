from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from data_phase2e import GuitarEarRhythmDataset
from model_phase2e import GuitarEarRhythm, freeze_phase2d_backbone, load_phase2d_checkpoint
from train import metrics


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def balanced_sampler(dataset: GuitarEarRhythmDataset) -> WeightedRandomSampler:
    positives = sum(item.guitar_present is True for item in dataset.items)
    negatives = sum(item.guitar_present is False for item in dataset.items)
    if positives == 0 or negatives == 0:
        raise ValueError(f'Need positive and negative rows; positives={positives} negatives={negatives}')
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


def masked_attack_focal_loss(logits, targets, supervised_rows, alpha: float = 0.75, gamma: float = 2.0):
    supervised_rows = supervised_rows.to(dtype=torch.bool, device=logits.device)
    if not bool(supervised_rows.any()):
        return logits.sum() * 0.0
    logits = logits[supervised_rows]
    targets = targets[supervised_rows]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


def set_model_mode(model: GuitarEarRhythm, training: bool, backbone_frozen: bool) -> None:
    """Keep the Phase-2d acoustic path immutable during the isolated ablation.

    requires_grad=False alone is not sufficient because BatchNorm running
    statistics and dropout/GRU training behavior can still change under
    model.train(). For the isolated Phase-2e experiment the whole model stays
    in eval mode and only the new rhythm modules are switched back to train.
    """
    if not training:
        model.eval()
        return
    if backbone_frozen:
        model.eval()
        model.rhythm_encoder.train()
        model.rhythm_residual.train()
        return
    model.train()


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    training: bool,
    rhythm_enabled: bool,
    backbone_frozen: bool,
) -> dict[str, float]:
    set_model_mode(model, training=training, backbone_frozen=backbone_frozen)
    total_loss = 0.0
    batches = 0
    presence_logits_all, presence_targets_all = [], []
    attack_logits_all, attack_targets_all = [], []
    rhythm_delta_total = 0.0
    rhythm_delta_batches = 0
    available_rows = 0
    total_rows = 0

    for batch in loader:
        waveform = batch['waveform'].to(device, non_blocking=True)
        presence = batch['presence'].to(device, non_blocking=True)
        attack = batch['attack'].to(device, non_blocking=True)
        attack_supervised = batch['attack_supervised'].to(device, non_blocking=True).bool()
        rhythm = batch['rhythm'].to(device, non_blocking=True)
        if not rhythm_enabled:
            rhythm = torch.zeros_like(rhythm)

        with torch.set_grad_enabled(training):
            out = model(waveform, rhythm)
            min_frames = min(out['presence_logits'].shape[1], presence.shape[1], attack.shape[1])
            p_logits = out['presence_logits'][:, :min_frames]
            a_logits = out['attack_logits'][:, :min_frames]
            p_target = presence[:, :min_frames]
            a_target = attack[:, :min_frames]
            attack_loss = masked_attack_focal_loss(a_logits, a_target, attack_supervised)
            loss = attack_loss

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                optimizer.step()

        total_loss += float(loss.detach().cpu())
        batches += 1
        delta = out['rhythm_attack_delta'][:, :min_frames].detach().abs().mean()
        rhythm_delta_total += float(delta.cpu())
        rhythm_delta_batches += 1
        available_rows += int(batch['rhythm_available'].sum().item())
        total_rows += int(batch['rhythm_available'].numel())
        presence_logits_all.append(p_logits.detach().cpu())
        presence_targets_all.append(p_target.detach().cpu())
        if bool(attack_supervised.any()):
            mask = attack_supervised.detach().cpu()
            attack_logits_all.append(a_logits.detach().cpu()[mask])
            attack_targets_all.append(a_target.detach().cpu()[mask])

    p = metrics(torch.cat(presence_logits_all), torch.cat(presence_targets_all))
    a = metrics(torch.cat(attack_logits_all), torch.cat(attack_targets_all)) if attack_logits_all else {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    return {
        'loss': total_loss / max(batches, 1),
        'presence_f1': p['f1'],
        'presence_precision': p['precision'],
        'presence_recall': p['recall'],
        'attack_f1': a['f1'],
        'attack_precision': a['precision'],
        'attack_recall': a['recall'],
        'mean_abs_rhythm_delta': rhythm_delta_total / max(rhythm_delta_batches, 1),
        'rhythm_available_fraction': available_rows / max(total_rows, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--init-checkpoint', required=True)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--crop-seconds', type=float, default=3.0)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--rhythm-dropout', type=float, default=0.20)
    parser.add_argument('--out', required=True)
    parser.add_argument('--latest-out', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--unfreeze-backbone', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)
    train_ds = GuitarEarRhythmDataset(
        args.manifest, 'train', crop_seconds=args.crop_seconds, training=True, rhythm_dropout=args.rhythm_dropout
    )
    val_ds = GuitarEarRhythmDataset(
        args.manifest, 'val', crop_seconds=args.crop_seconds, training=False, rhythm_dropout=0.0
    )
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device, args.prefetch_factor)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, device, args.prefetch_factor)

    model = GuitarEarRhythm().to(device)
    out_path = Path(args.out)
    latest_path = Path(args.latest_out)
    resume_path = Path(args.resume) if args.resume else latest_path

    best = -1.0
    start_epoch = 1
    if resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        best = float(checkpoint.get('best_score', -1.0))
        start_epoch = int(checkpoint.get('epoch', 0)) + 1
        print(f'resumed={resume_path} start_epoch={start_epoch} best={best:.4f}', flush=True)
    else:
        checkpoint = torch.load(args.init_checkpoint, map_location=device)
        missing, _ = load_phase2d_checkpoint(model, checkpoint)
        print(f'initialized_from_phase2d={args.init_checkpoint} new_parameters={missing}', flush=True)

    backbone_frozen = not args.unfreeze_backbone
    if backbone_frozen:
        freeze_phase2d_backbone(model)
        print('experiment=isolated_rhythm_branch; phase2d backbone frozen+eval', flush=True)
    else:
        print('experiment=joint_finetune; phase2d backbone trainable', flush=True)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print(f'trainable_parameters={sum(p.numel() for p in trainable)} total_parameters={sum(p.numel() for p in model.parameters())}', flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    if resume_path.exists() and 'optimizer_state' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state'])

    if start_epoch > args.epochs:
        print('nothing_to_do', flush=True)
        return

    for epoch in range(start_epoch, args.epochs + 1):
        train_stats = run_epoch(
            model, train_loader, optimizer, device,
            training=True, rhythm_enabled=True, backbone_frozen=backbone_frozen,
        )
        val_rhythm = run_epoch(
            model, val_loader, None, device,
            training=False, rhythm_enabled=True, backbone_frozen=backbone_frozen,
        )
        val_zero = run_epoch(
            model, val_loader, None, device,
            training=False, rhythm_enabled=False, backbone_frozen=backbone_frozen,
        )
        score = val_rhythm['attack_f1']
        payload = {
            'epoch': epoch,
            'train': train_stats,
            'val_rhythm': val_rhythm,
            'val_zero_rhythm': val_zero,
            'attack_f1_gain_vs_zero': val_rhythm['attack_f1'] - val_zero['attack_f1'],
            'score': score,
        }
        print(json.dumps(payload), flush=True)

        common = {
            'model_state': model.state_dict(),
            'sample_rate': 16000,
            'hop_seconds': model.hop_seconds,
            'best_score': max(best, score),
            'epoch': epoch,
            'selection_metric': 'validation rhythm-conditioned attack_f1',
            'training_phase': 'phase2e_rhythm_conditioned_attack_residual',
            'phase2d_backbone_frozen': backbone_frozen,
            'phase2d_backbone_eval_mode': backbone_frozen,
            'rhythm_dropout': args.rhythm_dropout,
            'validation_presence_f1': val_rhythm['presence_f1'],
            'validation_attack_f1_rhythm': val_rhythm['attack_f1'],
            'validation_attack_f1_zero_rhythm': val_zero['attack_f1'],
        }
        if score > best:
            best = score
            common['best_score'] = best
            atomic_torch_save(common, out_path)
            print(f'saved_best={out_path} epoch={epoch} attack_f1={score:.4f} gain={payload["attack_f1_gain_vs_zero"]:.4f}', flush=True)

        latest = dict(common)
        latest['best_score'] = best
        latest['optimizer_state'] = optimizer.state_dict()
        atomic_torch_save(latest, latest_path)
        print(f'saved_resume={latest_path} epoch={epoch}', flush=True)


if __name__ == '__main__':
    main()

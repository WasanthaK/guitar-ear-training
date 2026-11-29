from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from data import load_manifest
from evaluate import binary_metrics, read_pcm16_mono
from model import GuitarEar


def chunk_audio(audio: np.ndarray, sample_rate: int, segment_seconds: float, hop_length: int):
    segment_samples = int(round(segment_seconds * sample_rate))
    if audio.size == 0:
        return
    for start in range(0, audio.size, segment_samples):
        actual = min(segment_samples, audio.size - start)
        chunk = audio[start:start + segment_samples]
        if chunk.size < segment_samples:
            chunk = np.pad(chunk, (0, segment_samples - chunk.size))
        valid_frames = 1 + actual // hop_length
        if start + segment_samples < audio.size:
            valid_frames = max(valid_frames - 1, 0)
        yield chunk.astype(np.float32, copy=False), valid_frames


def scalar_metrics(scores: np.ndarray, targets: np.ndarray, threshold: float) -> dict[str, float | int]:
    return binary_metrics(scores.astype(np.float32), targets.astype(np.float32), threshold)


@torch.no_grad()
def collect_split(
    model: GuitarEar,
    manifest: str | Path,
    split: str,
    device: torch.device,
    batch_size: int,
    segment_seconds: float,
) -> dict:
    items = load_manifest(manifest, split, allow_test=True)  # evaluation script (EVALUATION.md 1.3)
    if not items:
        raise ValueError(f'No rows for split={split}')

    frame_probs: list[np.ndarray] = []
    frame_targets: list[np.ndarray] = []
    segment_scores: list[float] = []
    segment_targets: list[float] = []
    segment_sources: list[str] = []
    clip_scores: list[float] = []
    clip_targets: list[float] = []
    clip_sources: list[str] = []

    for item in items:
        audio = read_pcm16_mono(item.audio, model.frontend.sample_rate)
        chunks = list(chunk_audio(audio, model.frontend.sample_rate, segment_seconds, model.frontend.hop_length))
        clip_frame_probs: list[np.ndarray] = []
        label = 1.0 if item.guitar_present is True else 0.0

        for batch_start in range(0, len(chunks), batch_size):
            batch = chunks[batch_start:batch_start + batch_size]
            waveform = torch.from_numpy(np.stack([x[0] for x in batch])).to(device, non_blocking=True)
            output = model(waveform)
            probs_batch = torch.sigmoid(output['presence_logits']).detach().cpu().numpy()
            for (_chunk, valid_frames), probs in zip(batch, probs_batch):
                valid = probs[: min(valid_frames, len(probs))].astype(np.float32, copy=False)
                if valid.size == 0:
                    continue
                target = np.full(valid.shape, label, dtype=np.float32)
                frame_probs.append(valid)
                frame_targets.append(target)
                clip_frame_probs.append(valid)
                segment_scores.append(float(valid.mean()))
                segment_targets.append(label)
                segment_sources.append(item.source)

        if clip_frame_probs:
            all_clip = np.concatenate(clip_frame_probs)
            clip_scores.append(float(all_clip.mean()))
            clip_targets.append(label)
            clip_sources.append(item.source)

    return {
        'split': split,
        'items': items,
        'frame_probs': np.concatenate(frame_probs),
        'frame_targets': np.concatenate(frame_targets),
        'segment_scores': np.asarray(segment_scores, dtype=np.float32),
        'segment_targets': np.asarray(segment_targets, dtype=np.float32),
        'segment_sources': segment_sources,
        'clip_scores': np.asarray(clip_scores, dtype=np.float32),
        'clip_targets': np.asarray(clip_targets, dtype=np.float32),
        'clip_sources': clip_sources,
    }


def tune_threshold(scores: np.ndarray, targets: np.ndarray) -> tuple[float, dict]:
    candidates = np.round(np.arange(0.05, 0.951, 0.025), 3)
    sweep = [scalar_metrics(scores, targets, float(t)) for t in candidates]
    best = max(sweep, key=lambda x: (x['f1'], x['recall']))
    return float(best['threshold']), best


def source_false_positive_rates(scores: np.ndarray, targets: np.ndarray, sources: list[str], threshold: float) -> dict:
    totals: Counter[str] = Counter()
    positives: Counter[str] = Counter()
    for score, target, source in zip(scores, targets, sources):
        if target >= 0.5:
            continue
        totals[source] += 1
        if score >= threshold:
            positives[source] += 1
    return {
        source: {
            'negative_items': totals[source],
            'false_positives': positives[source],
            'false_positive_rate': positives[source] / max(totals[source], 1),
        }
        for source in sorted(totals)
    }


def source_true_positive_rates(scores: np.ndarray, targets: np.ndarray, sources: list[str], threshold: float) -> dict:
    totals: Counter[str] = Counter()
    detected: Counter[str] = Counter()
    for score, target, source in zip(scores, targets, sources):
        if target < 0.5:
            continue
        totals[source] += 1
        if score >= threshold:
            detected[source] += 1
    return {
        source: {
            'positive_items': totals[source],
            'true_positives': detected[source],
            'false_negatives': totals[source] - detected[source],
            'recall': detected[source] / max(totals[source], 1),
        }
        for source in sorted(totals)
    }


def compact(split_data: dict, thresholds: dict[str, float]) -> dict:
    frame = scalar_metrics(split_data['frame_probs'], split_data['frame_targets'], thresholds['frame'])
    segment = scalar_metrics(split_data['segment_scores'], split_data['segment_targets'], thresholds['segment'])
    clip = scalar_metrics(split_data['clip_scores'], split_data['clip_targets'], thresholds['clip'])
    counts = Counter('guitar' if item.guitar_present is True else 'non_guitar' for item in split_data['items'])
    return {
        'split': split_data['split'],
        'rows': len(split_data['items']),
        'positive_rows': counts['guitar'],
        'negative_rows': counts['non_guitar'],
        'frames': int(split_data['frame_probs'].size),
        'segments': int(split_data['segment_scores'].size),
        'frame_metrics': frame,
        'segment_metrics': segment,
        'clip_metrics': clip,
        'positive_segment_recall_by_source': source_true_positive_rates(
            split_data['segment_scores'], split_data['segment_targets'], split_data['segment_sources'], thresholds['segment']
        ),
        'positive_clip_recall_by_source': source_true_positive_rates(
            split_data['clip_scores'], split_data['clip_targets'], split_data['clip_sources'], thresholds['clip']
        ),
        'negative_segment_fpr_by_source': source_false_positive_rates(
            split_data['segment_scores'], split_data['segment_targets'], split_data['segment_sources'], thresholds['segment']
        ),
        'negative_clip_fpr_by_source': source_false_positive_rates(
            split_data['clip_scores'], split_data['clip_targets'], split_data['clip_sources'], thresholds['clip']
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--segment-seconds', type=float, default=3.0)
    parser.add_argument('--out')
    args = parser.parse_args()

    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        device = torch.device('cuda')
    elif args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = GuitarEar(sample_rate=int(checkpoint.get('sample_rate', 16000))).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    print(f'device={device}', flush=True)
    print(f'checkpoint_epoch={checkpoint.get("epoch")}', flush=True)
    print(f'training_phase={checkpoint.get("training_phase")}', flush=True)

    val = collect_split(model, args.manifest, 'val', device, args.batch_size, args.segment_seconds)
    frame_threshold, frame_best = tune_threshold(val['frame_probs'], val['frame_targets'])
    segment_threshold, segment_best = tune_threshold(val['segment_scores'], val['segment_targets'])
    clip_threshold, clip_best = tune_threshold(val['clip_scores'], val['clip_targets'])
    thresholds = {'frame': frame_threshold, 'segment': segment_threshold, 'clip': clip_threshold}

    print('thresholds=' + json.dumps(thresholds), flush=True)
    print('validation_selection=' + json.dumps({
        'frame': frame_best,
        'segment': segment_best,
        'clip': clip_best,
    }), flush=True)

    val_result = compact(val, thresholds)
    test = collect_split(model, args.manifest, 'test', device, args.batch_size, args.segment_seconds)
    test_result = compact(test, thresholds)

    print('VAL ' + json.dumps(val_result), flush=True)
    print('TEST ' + json.dumps(test_result), flush=True)

    payload = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'training_phase': checkpoint.get('training_phase'),
        'selection_rule': 'presence thresholds selected on validation only and applied unchanged to held-out test',
        'thresholds': thresholds,
        'validation': val_result,
        'test': test_result,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch

from data import ManifestItem, frame_labels, load_manifest
from model import GuitarEar


def read_pcm16_mono(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    with wave.open(str(path), 'rb') as handle:
        if (
            handle.getnchannels() != 1
            or handle.getsampwidth() != 2
            or handle.getframerate() != sample_rate
            or handle.getcomptype() != 'NONE'
        ):
            raise ValueError(f'Expected cached mono PCM16 {sample_rate} Hz WAV: {path}')
        raw = handle.readframes(handle.getnframes())
    audio = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if audio.size == 0:
        raise ValueError(f'Empty audio: {path}')
    return audio


def binary_metrics(probs: np.ndarray, targets: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = probs >= threshold
    truth = targets >= 0.5
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, np.logical_not(truth)).sum())
    fn = int(np.logical_and(np.logical_not(pred), truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        'threshold': float(threshold),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }


def split_segments(
    item: ManifestItem,
    sample_rate: int,
    segment_seconds: float,
    hop_length: int,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    audio = read_pcm16_mono(item.audio, sample_rate)
    segment_samples = int(round(segment_seconds * sample_rate))
    hop_seconds = hop_length / sample_rate
    segments: list[tuple[np.ndarray, np.ndarray, bool]] = []

    starts = list(range(0, max(audio.size, 1), segment_samples))
    for index, start_sample in enumerate(starts):
        crop = audio[start_sample:start_sample + segment_samples]
        if crop.size < segment_samples:
            crop = np.pad(crop, (0, segment_samples - crop.size))
        crop = crop.astype(np.float32, copy=False)
        n_frames = 1 + segment_samples // hop_length
        _, attack = frame_labels(
            n_frames=n_frames,
            hop_seconds=hop_seconds,
            crop_start_seconds=start_sample / sample_rate,
            presence_intervals=item.presence_intervals,
            attack_times=item.attack_times,
            weak_guitar_present=item.guitar_present,
        )
        is_last = index == len(starts) - 1
        segments.append((crop, attack, is_last))
    return segments


@torch.no_grad()
def evaluate_split(
    model: GuitarEar,
    manifest: str | Path,
    split: str,
    device: torch.device,
    batch_size: int,
    segment_seconds: float,
    threshold: float | None = None,
) -> dict:
    items = load_manifest(manifest, split)
    if not items:
        raise ValueError(f'No manifest items for split={split!r}')

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    track_payloads: list[tuple[str, np.ndarray, np.ndarray]] = []
    total_segments = 0

    for item in items:
        segments = split_segments(
            item,
            sample_rate=model.frontend.sample_rate,
            segment_seconds=segment_seconds,
            hop_length=model.frontend.hop_length,
        )
        total_segments += len(segments)
        track_probs: list[np.ndarray] = []
        track_targets: list[np.ndarray] = []

        for batch_start in range(0, len(segments), batch_size):
            batch = segments[batch_start:batch_start + batch_size]
            waveforms = torch.from_numpy(np.stack([x[0] for x in batch])).to(device, non_blocking=True)
            output = model(waveforms)
            probs_batch = torch.sigmoid(output['attack_logits']).detach().cpu().numpy()

            for seg_index, ((_, target, is_last), probs) in enumerate(zip(batch, probs_batch)):
                min_frames = min(len(probs), len(target))
                # Adjacent 3 s segments both contain the exact boundary frame because
                # center=True STFT produces N/hop + 1 frames. Drop the trailing frame
                # on non-final segments so each timeline frame is scored once.
                valid_frames = min_frames if is_last else max(min_frames - 1, 0)
                probs = probs[:valid_frames].astype(np.float32, copy=False)
                target = target[:valid_frames].astype(np.float32, copy=False)
                track_probs.append(probs)
                track_targets.append(target)

        probs_track = np.concatenate(track_probs)
        targets_track = np.concatenate(track_targets)
        all_probs.append(probs_track)
        all_targets.append(targets_track)
        track_payloads.append((Path(item.audio).name, probs_track, targets_track))

    probs_all = np.concatenate(all_probs)
    targets_all = np.concatenate(all_targets)

    result: dict = {
        'split': split,
        'tracks': len(items),
        'segments': total_segments,
        'frames': int(probs_all.size),
        'positive_frames': int((targets_all >= 0.5).sum()),
    }

    if threshold is None:
        candidates = np.round(np.arange(0.05, 0.951, 0.025), 3)
        sweep = [binary_metrics(probs_all, targets_all, float(t)) for t in candidates]
        best = max(sweep, key=lambda x: (x['f1'], x['recall']))
        result['selected_threshold'] = float(best['threshold'])
        result['selected_metrics'] = best
        result['fixed_0_5_metrics'] = binary_metrics(probs_all, targets_all, 0.5)
        threshold = float(best['threshold'])
    else:
        result['selected_threshold'] = float(threshold)
        result['selected_metrics'] = binary_metrics(probs_all, targets_all, threshold)
        result['fixed_0_5_metrics'] = binary_metrics(probs_all, targets_all, 0.5)

    per_track = []
    for name, probs_track, targets_track in track_payloads:
        stats = binary_metrics(probs_track, targets_track, float(threshold))
        per_track.append({'track': name, **stats})
    result['macro_track_f1'] = float(np.mean([x['f1'] for x in per_track]))
    result['worst_tracks'] = sorted(per_track, key=lambda x: x['f1'])[:5]
    result['best_tracks'] = sorted(per_track, key=lambda x: x['f1'], reverse=True)[:5]
    return result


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
    print(f'checkpoint_best_score={checkpoint.get("best_score")}', flush=True)

    val = evaluate_split(
        model,
        args.manifest,
        'val',
        device,
        batch_size=args.batch_size,
        segment_seconds=args.segment_seconds,
        threshold=None,
    )
    selected_threshold = float(val['selected_threshold'])
    print('VAL ' + json.dumps(val), flush=True)

    test = evaluate_split(
        model,
        args.manifest,
        'test',
        device,
        batch_size=args.batch_size,
        segment_seconds=args.segment_seconds,
        threshold=selected_threshold,
    )
    print('TEST ' + json.dumps(test), flush=True)

    payload = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'checkpoint_best_score': checkpoint.get('best_score'),
        'selection_rule': 'threshold selected on validation split only; applied unchanged to test split',
        'validation': val,
        'test': test,
    }

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

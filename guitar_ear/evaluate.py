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


def pick_peaks(
    probs: np.ndarray,
    threshold: float,
    hop_seconds: float,
    min_distance_seconds: float,
) -> np.ndarray:
    if probs.size == 0:
        return np.empty(0, dtype=np.float32)

    left = np.empty_like(probs)
    right = np.empty_like(probs)
    left[0] = -np.inf
    left[1:] = probs[:-1]
    right[-1] = -np.inf
    right[:-1] = probs[1:]
    candidates = np.flatnonzero((probs >= threshold) & (probs >= left) & (probs >= right))
    if candidates.size == 0:
        return np.empty(0, dtype=np.float32)

    min_frames = max(1, int(round(min_distance_seconds / hop_seconds)))
    order = candidates[np.argsort(probs[candidates])[::-1]]
    kept: list[int] = []
    for index in order:
        if all(abs(int(index) - existing) >= min_frames for existing in kept):
            kept.append(int(index))
    kept.sort()
    return np.asarray(kept, dtype=np.float32) * hop_seconds


def match_events(predicted: np.ndarray, reference: np.ndarray, tolerance_seconds: float) -> tuple[int, int, int, list[float]]:
    if predicted.size == 0:
        return 0, 0, int(reference.size), []
    if reference.size == 0:
        return 0, int(predicted.size), 0, []

    pairs: list[tuple[float, int, int]] = []
    for pred_index, pred_time in enumerate(predicted):
        distances = np.abs(reference - pred_time)
        for ref_index in np.flatnonzero(distances <= tolerance_seconds):
            pairs.append((float(distances[ref_index]), pred_index, int(ref_index)))
    pairs.sort(key=lambda x: x[0])

    matched_pred: set[int] = set()
    matched_ref: set[int] = set()
    errors: list[float] = []
    for error, pred_index, ref_index in pairs:
        if pred_index in matched_pred or ref_index in matched_ref:
            continue
        matched_pred.add(pred_index)
        matched_ref.add(ref_index)
        errors.append(error)

    tp = len(matched_pred)
    fp = int(predicted.size) - tp
    fn = int(reference.size) - tp
    return tp, fp, fn, errors


def event_metrics(
    track_payloads: list[tuple[ManifestItem, str, np.ndarray, np.ndarray]],
    threshold: float,
    hop_seconds: float,
    tolerance_seconds: float,
    min_distance_seconds: float,
) -> dict:
    tp = fp = fn = 0
    errors: list[float] = []
    per_track = []

    for item, name, probs, _targets in track_payloads:
        predicted = pick_peaks(probs, threshold, hop_seconds, min_distance_seconds)
        reference = np.asarray(item.attack_times or [], dtype=np.float32)
        duration = probs.size * hop_seconds
        reference = reference[(reference >= 0.0) & (reference < duration + hop_seconds)]
        track_tp, track_fp, track_fn, track_errors = match_events(predicted, reference, tolerance_seconds)
        track_precision = track_tp / max(track_tp + track_fp, 1)
        track_recall = track_tp / max(track_tp + track_fn, 1)
        track_f1 = 2.0 * track_precision * track_recall / max(track_precision + track_recall, 1e-12)
        per_track.append({
            'track': name,
            'precision': float(track_precision),
            'recall': float(track_recall),
            'f1': float(track_f1),
            'tp': track_tp,
            'fp': track_fp,
            'fn': track_fn,
            'predicted_events': int(predicted.size),
            'reference_events': int(reference.size),
        })
        tp += track_tp
        fp += track_fp
        fn += track_fn
        errors.extend(track_errors)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        'threshold': float(threshold),
        'tolerance_seconds': float(tolerance_seconds),
        'min_peak_distance_seconds': float(min_distance_seconds),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'matched_timing_mae_ms': float(np.mean(errors) * 1000.0) if errors else None,
        'macro_track_f1': float(np.mean([x['f1'] for x in per_track])) if per_track else 0.0,
        'worst_tracks': sorted(per_track, key=lambda x: x['f1'])[:5],
        'best_tracks': sorted(per_track, key=lambda x: x['f1'], reverse=True)[:5],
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
    frame_threshold: float | None = None,
    event_threshold: float | None = None,
    event_tolerance_seconds: float = 0.05,
    min_peak_distance_seconds: float = 0.05,
) -> dict:
    items = load_manifest(manifest, split, allow_test=True)  # evaluation script (EVALUATION.md 1.3)
    if not items:
        raise ValueError(f'No manifest items for split={split!r}')

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    track_payloads: list[tuple[ManifestItem, str, np.ndarray, np.ndarray]] = []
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

            for (_, target, is_last), probs in zip(batch, probs_batch):
                min_frames = min(len(probs), len(target))
                # center=True STFT creates a shared boundary frame between adjacent
                # non-overlapping segments; remove the duplicate on non-final chunks.
                valid_frames = min_frames if is_last else max(min_frames - 1, 0)
                track_probs.append(probs[:valid_frames].astype(np.float32, copy=False))
                track_targets.append(target[:valid_frames].astype(np.float32, copy=False))

        probs_track = np.concatenate(track_probs)
        targets_track = np.concatenate(track_targets)
        all_probs.append(probs_track)
        all_targets.append(targets_track)
        track_payloads.append((item, Path(item.audio).name, probs_track, targets_track))

    probs_all = np.concatenate(all_probs)
    targets_all = np.concatenate(all_targets)
    hop_seconds = model.hop_seconds

    result: dict = {
        'split': split,
        'tracks': len(items),
        'segments': total_segments,
        'frames': int(probs_all.size),
        'positive_frames': int((targets_all >= 0.5).sum()),
    }

    candidates = np.round(np.arange(0.05, 0.951, 0.025), 3)
    if frame_threshold is None:
        frame_sweep = [binary_metrics(probs_all, targets_all, float(t)) for t in candidates]
        frame_best = max(frame_sweep, key=lambda x: (x['f1'], x['recall']))
        frame_threshold = float(frame_best['threshold'])
    result['frame_threshold'] = float(frame_threshold)
    result['frame_metrics'] = binary_metrics(probs_all, targets_all, frame_threshold)
    result['frame_fixed_0_5_metrics'] = binary_metrics(probs_all, targets_all, 0.5)

    frame_per_track = []
    for _item, name, probs_track, targets_track in track_payloads:
        stats = binary_metrics(probs_track, targets_track, float(frame_threshold))
        frame_per_track.append({'track': name, **stats})
    result['frame_macro_track_f1'] = float(np.mean([x['f1'] for x in frame_per_track]))

    if event_threshold is None:
        event_sweep = [
            event_metrics(
                track_payloads,
                float(t),
                hop_seconds,
                event_tolerance_seconds,
                min_peak_distance_seconds,
            )
            for t in candidates
        ]
        event_best = max(event_sweep, key=lambda x: (x['f1'], x['recall']))
        event_threshold = float(event_best['threshold'])
    result['event_threshold'] = float(event_threshold)
    result['event_metrics'] = event_metrics(
        track_payloads,
        event_threshold,
        hop_seconds,
        event_tolerance_seconds,
        min_peak_distance_seconds,
    )
    result['event_fixed_0_5_metrics'] = event_metrics(
        track_payloads,
        0.5,
        hop_seconds,
        event_tolerance_seconds,
        min_peak_distance_seconds,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--segment-seconds', type=float, default=3.0)
    parser.add_argument('--event-tolerance-ms', type=float, default=50.0)
    parser.add_argument('--min-peak-distance-ms', type=float, default=50.0)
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

    tolerance_seconds = args.event_tolerance_ms / 1000.0
    min_peak_distance_seconds = args.min_peak_distance_ms / 1000.0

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
        frame_threshold=None,
        event_threshold=None,
        event_tolerance_seconds=tolerance_seconds,
        min_peak_distance_seconds=min_peak_distance_seconds,
    )
    frame_threshold = float(val['frame_threshold'])
    event_threshold = float(val['event_threshold'])
    print('VAL ' + json.dumps(val), flush=True)

    test = evaluate_split(
        model,
        args.manifest,
        'test',
        device,
        batch_size=args.batch_size,
        segment_seconds=args.segment_seconds,
        frame_threshold=frame_threshold,
        event_threshold=event_threshold,
        event_tolerance_seconds=tolerance_seconds,
        min_peak_distance_seconds=min_peak_distance_seconds,
    )
    print('TEST ' + json.dumps(test), flush=True)

    payload = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'checkpoint_best_score': checkpoint.get('best_score'),
        'selection_rule': 'frame and event thresholds selected on validation split only; applied unchanged to test split',
        'event_matching': {
            'tolerance_ms': args.event_tolerance_ms,
            'min_peak_distance_ms': args.min_peak_distance_ms,
        },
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

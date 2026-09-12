from __future__ import annotations

import numpy as np

import evaluate as base


REFERENCE_CLUSTER_SECONDS = 0.025


def cluster_reference_events(times: np.ndarray, tolerance_seconds: float = REFERENCE_CLUSTER_SECONDS) -> np.ndarray:
    if times.size == 0:
        return times.astype(np.float32, copy=False)
    ordered = np.sort(times.astype(np.float32, copy=False))
    clusters: list[list[float]] = [[float(ordered[0])]]
    for value in ordered[1:]:
        value = float(value)
        if value - clusters[-1][-1] <= tolerance_seconds:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    # Use the median of each near-simultaneous burst as the physical attack time.
    return np.asarray([float(np.median(cluster)) for cluster in clusters], dtype=np.float32)


def clustered_event_metrics(
    track_payloads,
    threshold: float,
    hop_seconds: float,
    tolerance_seconds: float,
    min_distance_seconds: float,
) -> dict:
    tp = fp = fn = 0
    errors: list[float] = []
    per_track = []

    for item, name, probs, _targets in track_payloads:
        predicted = base.pick_peaks(probs, threshold, hop_seconds, min_distance_seconds)
        raw_reference = np.asarray(item.attack_times or [], dtype=np.float32)
        duration = probs.size * hop_seconds
        raw_reference = raw_reference[(raw_reference >= 0.0) & (raw_reference < duration + hop_seconds)]
        reference = cluster_reference_events(raw_reference)
        track_tp, track_fp, track_fn, track_errors = base.match_events(predicted, reference, tolerance_seconds)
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
            'raw_reference_events': int(raw_reference.size),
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
        'reference_cluster_seconds': REFERENCE_CLUSTER_SECONDS,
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


if __name__ == '__main__':
    base.event_metrics = clustered_event_metrics
    base.main()

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate_phase2_presence import collect_split, scalar_metrics
from model import GuitarEar


def auc_rank(scores: np.ndarray, targets: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64) >= 0.5
    n_pos = int(targets.sum())
    n_neg = int((~targets).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    sorted_scores = scores[order]
    ranks = np.arange(1, len(scores) + 1, dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = ranks[i:j].mean()
        i = j
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    original_ranks = ranks[inverse]
    pos_rank_sum = original_ranks[targets].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def stats(values: list[float] | np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {'n': 0}
    return {
        'n': int(x.size),
        'mean': float(x.mean()),
        'std': float(x.std()),
        'p05': float(np.quantile(x, 0.05)),
        'p25': float(np.quantile(x, 0.25)),
        'p50': float(np.quantile(x, 0.50)),
        'p75': float(np.quantile(x, 0.75)),
        'p95': float(np.quantile(x, 0.95)),
        'min': float(x.min()),
        'max': float(x.max()),
    }


def best_f1(scores: np.ndarray, targets: np.ndarray) -> dict:
    candidates = np.round(np.arange(0.01, 0.991, 0.01), 2)
    sweep = [scalar_metrics(scores, targets, float(t)) for t in candidates]
    return max(sweep, key=lambda x: (x['f1'], x['recall']))


def summarize(scores: np.ndarray, targets: np.ndarray, sources: list[str]) -> dict:
    by_source: dict[str, list[float]] = defaultdict(list)
    for score, source in zip(scores, sources):
        by_source[source].append(float(score))

    nsynth_mask = np.asarray([source.startswith('NSynth:') for source in sources], dtype=bool)
    nsynth_scores = scores[nsynth_mask]
    nsynth_targets = targets[nsynth_mask]
    guitar_mask = np.asarray([source == 'NSynth:guitar' for source in sources], dtype=bool)
    guitar_scores = scores[guitar_mask]
    nonguitar_mask = nsynth_mask & ~guitar_mask
    nonguitar_scores = scores[nonguitar_mask]

    return {
        'all_auc': auc_rank(scores, targets),
        'nsynth_only_auc': auc_rank(nsynth_scores, nsynth_targets),
        'nsynth_only_best_f1_diagnostic': best_f1(nsynth_scores, nsynth_targets),
        'nsynth_guitar_scores': stats(guitar_scores),
        'nsynth_non_guitar_scores': stats(nonguitar_scores),
        'by_source': {source: stats(values) for source, values in sorted(by_source.items())},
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

    test = collect_split(model, args.manifest, 'test', device, args.batch_size, args.segment_seconds)
    result = {
        'checkpoint_epoch': checkpoint.get('epoch'),
        'training_phase': checkpoint.get('training_phase'),
        'note': 'Diagnostic only: best-F1 threshold uses test labels and must not be used for model promotion.',
        'clip': summarize(test['clip_scores'], test['clip_targets'], test['clip_sources']),
        'segment': summarize(test['segment_scores'], test['segment_targets'], test['segment_sources']),
    }
    print(json.dumps(result), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

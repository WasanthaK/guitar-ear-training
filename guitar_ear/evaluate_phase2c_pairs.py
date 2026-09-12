from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate import read_pcm16_mono
from model import GuitarEar


def percentile_summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {'n': 0}
    return {
        'n': int(arr.size),
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'p05': float(np.quantile(arr, 0.05)),
        'p50': float(np.quantile(arr, 0.50)),
        'p95': float(np.quantile(arr, 0.95)),
        'min': float(arr.min()),
        'max': float(arr.max()),
    }


@torch.no_grad()
def clip_score(model: GuitarEar, path: str, device: torch.device) -> float:
    audio = read_pcm16_mono(path, model.frontend.sample_rate)
    waveform = torch.from_numpy(audio.astype(np.float32, copy=False)).unsqueeze(0).to(device)
    logits = model(waveform)['presence_logits'][0]
    return float(torch.sigmoid(logits).mean().detach().cpu())


def evaluate_split(model: GuitarEar, rows: list[dict], split: str, device: torch.device) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get('split') == split:
            grouped[str(row['pair_id'])].append(row)

    margins: list[float] = []
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    by_snr: dict[float, list[float]] = defaultdict(list)
    correct = 0
    ties = 0

    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            raise RuntimeError(f'pair {pair_id} has {len(pair_rows)} rows')
        positives = [r for r in pair_rows if bool(r.get('guitar_present'))]
        negatives = [r for r in pair_rows if not bool(r.get('guitar_present'))]
        if len(positives) != 1 or len(negatives) != 1:
            raise RuntimeError(f'pair {pair_id} is not one positive + one negative')
        pos = positives[0]
        neg = negatives[0]
        p = clip_score(model, pos['audio'], device)
        n = clip_score(model, neg['audio'], device)
        margin = p - n
        pos_scores.append(p)
        neg_scores.append(n)
        margins.append(margin)
        by_snr[float(pos['snr_db'])].append(margin)
        if margin > 0:
            correct += 1
        elif margin == 0:
            ties += 1

    total = len(margins)
    pair_accuracy = (correct + 0.5 * ties) / max(total, 1)
    snr_results = {}
    for snr, vals in sorted(by_snr.items()):
        arr = np.asarray(vals, dtype=np.float64)
        snr_results[str(snr)] = {
            'pairs': int(arr.size),
            'pair_accuracy': float(np.mean(arr > 0) + 0.5 * np.mean(arr == 0)),
            'margin': percentile_summary(vals),
        }

    return {
        'split': split,
        'pairs': total,
        'pair_accuracy': pair_accuracy,
        'positive_scores': percentile_summary(pos_scores),
        'negative_scores': percentile_summary(neg_scores),
        'margin': percentile_summary(margins),
        'by_snr_db': snr_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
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

    rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding='utf-8').splitlines() if x.strip()]
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = GuitarEar(sample_rate=int(checkpoint.get('sample_rate', 16000))).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    payload = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'training_phase': checkpoint.get('training_phase'),
        'metric': 'paired ranking: same background with real GuitarSet guitar versus background alone',
        'validation': evaluate_split(model, rows, 'val', device),
        'test': evaluate_split(model, rows, 'test', device),
    }
    print(json.dumps(payload), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

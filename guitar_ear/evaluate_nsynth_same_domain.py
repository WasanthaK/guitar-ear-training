from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch

from evaluate_phase2_presence import collect_split, compact
from model import GuitarEar


def build_test_manifest(nsynth_root: Path, out: Path) -> dict:
    examples_paths = list(nsynth_root.rglob('nsynth-test/examples.json'))
    if len(examples_paths) != 1:
        raise RuntimeError(f'Expected one nsynth-test/examples.json, found {len(examples_paths)}')
    examples_path = examples_paths[0]
    audio_dir = examples_path.parent / 'audio'
    examples = json.loads(examples_path.read_text(encoding='utf-8'))

    rows = []
    family_counts: Counter[str] = Counter()
    positive = negative = 0
    for note_id, meta in sorted(examples.items()):
        family = str(meta.get('instrument_family_str', '')).strip().lower()
        if not family:
            continue
        audio = audio_dir / f'{note_id}.wav'
        if not audio.exists():
            raise FileNotFoundError(audio)
        is_guitar = family == 'guitar'
        rows.append({
            'audio': str(audio.resolve()),
            'split': 'test',
            'source': f'NSynthChallenge:{family}',
            'license': 'CC-BY-4.0',
            'guitar_present': is_guitar,
            'presence_intervals': None,
            'attack_times': None,
        })
        family_counts[family] += 1
        if is_guitar:
            positive += 1
        else:
            negative += 1

    if positive == 0 or negative == 0:
        raise RuntimeError(f'Challenge requires both guitar and non-guitar examples; positive={positive} negative={negative}')

    with out.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')

    return {
        'rows': len(rows),
        'positive_rows': positive,
        'negative_rows': negative,
        'family_counts': dict(sorted(family_counts.items())),
        'examples_json': str(examples_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nsynth-root', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--segment-seconds', type=float, default=3.0)
    parser.add_argument('--frame-threshold', type=float, default=0.225)
    parser.add_argument('--segment-threshold', type=float, default=0.175)
    parser.add_argument('--clip-threshold', type=float, default=0.7)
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

    thresholds = {
        'frame': float(args.frame_threshold),
        'segment': float(args.segment_threshold),
        'clip': float(args.clip_threshold),
    }

    with tempfile.TemporaryDirectory(prefix='nsynth-guitar-challenge-') as tmp:
        manifest = Path(tmp) / 'challenge.jsonl'
        dataset_info = build_test_manifest(Path(args.nsynth_root), manifest)
        split_data = collect_split(
            model,
            manifest,
            'test',
            device,
            args.batch_size,
            args.segment_seconds,
        )
        result = compact(split_data, thresholds)

    payload = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'training_phase': checkpoint.get('training_phase'),
        'challenge': 'NSynth test archive same-domain guitar-vs-non-guitar; NSynth guitar was never used as a positive training source',
        'threshold_rule': 'locked from Phase-2 GuitarSet+NSynth validation; no threshold tuning on this challenge',
        'thresholds': thresholds,
        'dataset': dataset_info,
        'test': result,
    }

    print('DATASET ' + json.dumps(dataset_info), flush=True)
    print('THRESHOLDS ' + json.dumps(thresholds), flush=True)
    print('TEST ' + json.dumps(result), flush=True)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


MANIFEST_KEYS = {
    'audio', 'split', 'source', 'license', 'guitar_present',
    'presence_intervals', 'attack_times',
}


def instrument_bucket(name: str, buckets: int = 5) -> int:
    digest = hashlib.sha1(name.encode('utf-8')).digest()
    return int.from_bytes(digest[:4], 'big') % buckets


def evenly_select(rows: list[dict], limit: int) -> list[dict]:
    rows = sorted(rows, key=lambda r: (int(r.get('pitch', 0)), int(r.get('velocity', 0)), r['note_str']))
    if len(rows) <= limit:
        return rows
    if limit <= 1:
        return [rows[len(rows) // 2]]
    indices = [round(i * (len(rows) - 1) / (limit - 1)) for i in range(limit)]
    return [rows[i] for i in indices]


def load_examples(root: Path, split: str) -> tuple[Path, dict]:
    matches = list(root.rglob(f'nsynth-{split}/examples.json'))
    if len(matches) != 1:
        raise RuntimeError(f'expected one nsynth-{split}/examples.json, found {len(matches)}')
    examples_path = matches[0]
    payload = json.loads(examples_path.read_text(encoding='utf-8'))
    return examples_path.parent, payload


def negative_rows(root: Path, split: str, per_instrument: int) -> list[dict]:
    base, examples = load_examples(root, split)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for note_str, metadata in examples.items():
        family = str(metadata.get('instrument_family_str', '')).strip().lower()
        if family == 'guitar' or not family:
            continue
        row = dict(metadata)
        row['note_str'] = note_str
        grouped[str(metadata['instrument_str'])].append(row)

    output: list[dict] = []
    for instrument, notes in sorted(grouped.items()):
        if split == 'valid':
            product_split = 'val' if instrument_bucket(instrument) == 0 else 'train'
        elif split == 'test':
            product_split = 'test'
        else:
            raise ValueError(split)

        for note in evenly_select(notes, per_instrument):
            wav = base / 'audio' / f"{note['note_str']}.wav"
            if not wav.exists():
                raise FileNotFoundError(wav)
            family = str(note['instrument_family_str']).strip().lower()
            output.append({
                'audio': str(wav),
                'split': product_split,
                'source': f'NSynth:{family}',
                'license': 'CC-BY-4.0',
                'guitar_present': False,
                'presence_intervals': None,
                'attack_times': [],
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nsynth-root', required=True)
    parser.add_argument('--guitarset-manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--negative-out')
    parser.add_argument('--per-instrument', type=int, default=24)
    args = parser.parse_args()

    root = Path(args.nsynth_root)
    guitarset_path = Path(args.guitarset_manifest)
    out_path = Path(args.out)

    negatives = negative_rows(root, 'valid', args.per_instrument)
    negatives.extend(negative_rows(root, 'test', args.per_instrument))

    guitarset_rows = []
    for line in guitarset_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        row = {key: raw.get(key) for key in MANIFEST_KEYS if key in raw}
        row['guitar_present'] = True
        guitarset_rows.append(row)

    combined = guitarset_rows + negatives
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        for row in combined:
            handle.write(json.dumps(row) + '\n')
    tmp.replace(out_path)

    if args.negative_out:
        negative_path = Path(args.negative_out)
        negative_path.parent.mkdir(parents=True, exist_ok=True)
        with negative_path.open('w', encoding='utf-8') as handle:
            for row in negatives:
                handle.write(json.dumps(row) + '\n')

    split_counts = Counter(row['split'] for row in combined)
    positive_counts = Counter(row['split'] for row in guitarset_rows)
    negative_counts = Counter(row['split'] for row in negatives)
    family_counts = Counter((row['split'], row['source']) for row in negatives)

    print(f'guitarset_positive_rows={len(guitarset_rows)}', flush=True)
    print(f'nsynth_negative_rows={len(negatives)}', flush=True)
    print(f'combined_rows={len(combined)}', flush=True)
    print('split_counts=' + json.dumps(dict(sorted(split_counts.items()))), flush=True)
    print('positive_counts=' + json.dumps(dict(sorted(positive_counts.items()))), flush=True)
    print('negative_counts=' + json.dumps(dict(sorted(negative_counts.items()))), flush=True)
    print('negative_family_counts=' + json.dumps({f'{k[0]}:{k[1]}': v for k, v in sorted(family_counts.items())}), flush=True)

    train_instruments = set()
    val_instruments = set()
    valid_base, valid_examples = load_examples(root, 'valid')
    del valid_base
    for metadata in valid_examples.values():
        family = str(metadata.get('instrument_family_str', '')).strip().lower()
        if family == 'guitar' or not family:
            continue
        instrument = str(metadata['instrument_str'])
        if instrument_bucket(instrument) == 0:
            val_instruments.add(instrument)
        else:
            train_instruments.add(instrument)
    overlap = train_instruments & val_instruments
    if overlap:
        raise RuntimeError(f'NSynth instrument leakage between train and val: {sorted(overlap)[:5]}')
    print(f'nsynth_train_instruments={len(train_instruments)} nsynth_val_instruments={len(val_instruments)} overlap=0', flush=True)
    print(f'wrote={out_path}', flush=True)


if __name__ == '__main__':
    main()

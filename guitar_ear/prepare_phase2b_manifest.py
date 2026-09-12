from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


MANIFEST_KEYS = {
    'audio', 'split', 'source', 'license', 'guitar_present',
    'presence_intervals', 'attack_times', 'attack_supervised',
}


def instrument_bucket(name: str, buckets: int = 5) -> int:
    digest = hashlib.sha1(name.encode('utf-8')).digest()
    return int.from_bytes(digest[:4], 'big') % buckets


def evenly_select(rows: list[dict], limit: int) -> list[dict]:
    rows = sorted(rows, key=lambda r: (int(r.get('pitch', 0)), int(r.get('velocity', 0)), r['note_str']))
    if limit <= 0 or len(rows) <= limit:
        return rows
    if limit == 1:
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


def nsynth_rows(root: Path, split: str, per_instrument: int) -> tuple[list[dict], set[str]]:
    base, examples = load_examples(root, split)
    grouped: dict[str, list[dict]] = defaultdict(list)
    instruments: set[str] = set()

    for note_str, metadata in examples.items():
        family = str(metadata.get('instrument_family_str', '')).strip().lower()
        instrument = str(metadata.get('instrument_str', '')).strip()
        if not family or not instrument:
            continue
        row = dict(metadata)
        row['note_str'] = note_str
        grouped[instrument].append(row)
        instruments.add(instrument)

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
            is_guitar = family == 'guitar'
            output.append({
                'audio': str(wav.resolve()),
                'split': product_split,
                'source': f'NSynth:{family}',
                'license': 'CC-BY-4.0',
                'guitar_present': is_guitar,
                'presence_intervals': None,
                'attack_times': [],
                # NSynth tells us whether guitar is present, but not guitar attack times.
                # Non-guitar clips legitimately have zero guitar attacks; NSynth guitar
                # clips must therefore be excluded from attack-loss supervision.
                'attack_supervised': not is_guitar,
            })
    return output, instruments


def read_guitarset(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        row = {key: raw.get(key) for key in MANIFEST_KEYS if key in raw}
        row['guitar_present'] = True
        row['attack_supervised'] = True
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nsynth-root', required=True)
    parser.add_argument('--guitarset-manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--per-valid-instrument', type=int, default=24)
    parser.add_argument('--per-test-instrument', type=int, default=0, help='0 keeps all NSynth test examples')
    args = parser.parse_args()

    root = Path(args.nsynth_root)
    guitarset_rows = read_guitarset(Path(args.guitarset_manifest))
    nsynth_valid, valid_instruments = nsynth_rows(root, 'valid', args.per_valid_instrument)
    nsynth_test, test_instruments = nsynth_rows(root, 'test', args.per_test_instrument)

    overlap = valid_instruments & test_instruments
    if overlap:
        raise RuntimeError(f'NSynth official valid/test instrument overlap detected: {sorted(overlap)[:10]}')

    combined = guitarset_rows + nsynth_valid + nsynth_test
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        for row in combined:
            handle.write(json.dumps(row) + '\n')
    tmp.replace(out)

    split_counts = Counter(row['split'] for row in combined)
    class_counts = Counter((row['split'], bool(row.get('guitar_present'))) for row in combined)
    source_counts = Counter((row['split'], row['source'], bool(row.get('guitar_present'))) for row in combined)
    unsupervised_attack = Counter(row['split'] for row in combined if row.get('attack_supervised') is False)

    print(f'guitarset_rows={len(guitarset_rows)}', flush=True)
    print(f'nsynth_valid_rows={len(nsynth_valid)}', flush=True)
    print(f'nsynth_test_rows={len(nsynth_test)}', flush=True)
    print(f'combined_rows={len(combined)}', flush=True)
    print('split_counts=' + json.dumps(dict(sorted(split_counts.items()))), flush=True)
    print('class_counts=' + json.dumps({f'{k[0]}:{"guitar" if k[1] else "non_guitar"}': v for k, v in sorted(class_counts.items())}), flush=True)
    print('attack_unsupervised_counts=' + json.dumps(dict(sorted(unsupervised_attack.items()))), flush=True)
    print('source_counts=' + json.dumps({f'{k[0]}:{k[1]}:{"guitar" if k[2] else "non_guitar"}': v for k, v in sorted(source_counts.items())}), flush=True)
    print(f'nsynth_valid_instruments={len(valid_instruments)} nsynth_test_instruments={len(test_instruments)} overlap=0', flush=True)
    print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

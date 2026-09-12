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


def instrument_set(examples: dict) -> set[str]:
    return {
        str(meta.get('instrument_str', '')).strip()
        for meta in examples.values()
        if str(meta.get('instrument_str', '')).strip()
    }


def nsynth_rows(
    root: Path,
    split: str,
    per_instrument: int,
    excluded_instruments: set[str] | None = None,
) -> tuple[list[dict], set[str], Counter[str], Counter[str]]:
    base, examples = load_examples(root, split)
    grouped: dict[str, list[dict]] = defaultdict(list)
    excluded_instruments = excluded_instruments or set()
    excluded_rows: Counter[str] = Counter()
    excluded_instrument_families: Counter[str] = Counter()

    for note_str, metadata in examples.items():
        family = str(metadata.get('instrument_family_str', '')).strip().lower()
        instrument = str(metadata.get('instrument_str', '')).strip()
        if not family or not instrument:
            continue
        if instrument in excluded_instruments:
            excluded_rows[family] += 1
            continue
        row = dict(metadata)
        row['note_str'] = note_str
        grouped[instrument].append(row)

    output: list[dict] = []
    selected_instruments: set[str] = set()
    for instrument, notes in sorted(grouped.items()):
        family_for_instrument = str(notes[0]['instrument_family_str']).strip().lower()
        selected_instruments.add(instrument)
        excluded_instrument_families[family_for_instrument] += 0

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

    # Count excluded instruments by family (one count per instrument, not note).
    _base, raw_examples = load_examples(root, split)
    seen_excluded: set[str] = set()
    for metadata in raw_examples.values():
        instrument = str(metadata.get('instrument_str', '')).strip()
        family = str(metadata.get('instrument_family_str', '')).strip().lower()
        if instrument in excluded_instruments and instrument not in seen_excluded:
            excluded_instrument_families[family] += 1
            seen_excluded.add(instrument)

    return output, selected_instruments, excluded_rows, excluded_instrument_families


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

    # The published NSynth valid/test archives are not instrument-disjoint.
    # Build the test instrument set first, then exclude every overlapping
    # instrument from the valid archive before constructing train/validation.
    # This preserves the entire official test archive as a genuinely held-out
    # same-domain challenge with zero instrument identity leakage.
    _test_base, test_examples = load_examples(root, 'test')
    test_instruments_all = instrument_set(test_examples)

    nsynth_valid, valid_instruments, excluded_rows, excluded_instrument_families = nsynth_rows(
        root,
        'valid',
        args.per_valid_instrument,
        excluded_instruments=test_instruments_all,
    )
    nsynth_test, test_instruments, _ignored_rows, _ignored_instruments = nsynth_rows(
        root,
        'test',
        args.per_test_instrument,
    )

    overlap = valid_instruments & test_instruments
    if overlap:
        raise RuntimeError(f'Instrument leakage remains after exclusion: {sorted(overlap)[:10]}')

    train_instruments = {
        str(Path(row['audio']).stem).split('-', 1)[0]
        for row in []
    }
    del train_instruments  # split-disjointness is checked directly below from source metadata

    # Reconstruct valid train/val instrument sets using the same hash rule and
    # only instruments that survived the test-overlap exclusion.
    valid_train_instruments = {x for x in valid_instruments if instrument_bucket(x) != 0}
    valid_val_instruments = {x for x in valid_instruments if instrument_bucket(x) == 0}
    if valid_train_instruments & valid_val_instruments:
        raise RuntimeError('NSynth train/validation instrument overlap')
    if valid_train_instruments & test_instruments or valid_val_instruments & test_instruments:
        raise RuntimeError('NSynth train/validation/test instrument leakage')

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
    print(f'nsynth_valid_rows_after_test_exclusion={len(nsynth_valid)}', flush=True)
    print(f'nsynth_test_rows={len(nsynth_test)}', flush=True)
    print(f'combined_rows={len(combined)}', flush=True)
    print('split_counts=' + json.dumps(dict(sorted(split_counts.items()))), flush=True)
    print('class_counts=' + json.dumps({f'{k[0]}:{"guitar" if k[1] else "non_guitar"}': v for k, v in sorted(class_counts.items())}), flush=True)
    print('attack_unsupervised_counts=' + json.dumps(dict(sorted(unsupervised_attack.items()))), flush=True)
    print('source_counts=' + json.dumps({f'{k[0]}:{k[1]}:{"guitar" if k[2] else "non_guitar"}': v for k, v in sorted(source_counts.items())}), flush=True)
    print('excluded_valid_rows_due_to_test_instrument_overlap=' + json.dumps(dict(sorted(excluded_rows.items()))), flush=True)
    print('excluded_valid_instruments_due_to_test_overlap=' + json.dumps(dict(sorted(excluded_instrument_families.items()))), flush=True)
    print(
        f'nsynth_train_instruments={len(valid_train_instruments)} '
        f'nsynth_val_instruments={len(valid_val_instruments)} '
        f'nsynth_test_instruments={len(test_instruments)} overlap=0',
        flush=True,
    )

    train_nsynth_guitar = sum(1 for row in nsynth_valid if row['split'] == 'train' and row['guitar_present'])
    val_nsynth_guitar = sum(1 for row in nsynth_valid if row['split'] == 'val' and row['guitar_present'])
    test_nsynth_guitar = sum(1 for row in nsynth_test if row['guitar_present'])
    print(
        f'nsynth_guitar_rows train={train_nsynth_guitar} val={val_nsynth_guitar} test={test_nsynth_guitar}',
        flush=True,
    )
    if train_nsynth_guitar == 0:
        raise RuntimeError('No leakage-safe NSynth guitar positives remain for training')
    if test_nsynth_guitar == 0:
        raise RuntimeError('No NSynth guitar positives remain in held-out test')
    print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

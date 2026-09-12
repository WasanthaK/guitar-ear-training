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


def stable_key(value: str) -> str:
    return hashlib.sha1(value.encode('utf-8')).hexdigest()


def evenly_select(rows: list[dict], limit: int) -> list[dict]:
    rows = sorted(rows, key=lambda r: (int(r.get('pitch', 0)), int(r.get('velocity', 0)), r['note_str']))
    if limit <= 0 or len(rows) <= limit:
        return rows
    if limit == 1:
        return [rows[len(rows) // 2]]
    indices = [round(i * (len(rows) - 1) / (limit - 1)) for i in range(limit)]
    return [rows[i] for i in indices]


def load_archive(root: Path, archive_split: str) -> tuple[Path, dict]:
    matches = list(root.rglob(f'nsynth-{archive_split}/examples.json'))
    if len(matches) != 1:
        raise RuntimeError(f'expected one nsynth-{archive_split}/examples.json, found {len(matches)}')
    examples_path = matches[0]
    return examples_path.parent, json.loads(examples_path.read_text(encoding='utf-8'))


def combined_nsynth_examples(root: Path) -> dict[str, dict]:
    """Merge NSynth valid+test rows while retaining the actual audio path.

    The public archives reuse the same instrument identities across valid/test,
    so archive membership cannot be used as our product split. Duplicate note
    ids, if any, are kept once.
    """
    combined: dict[str, dict] = {}
    for archive_split in ('valid', 'test'):
        base, examples = load_archive(root, archive_split)
        for note_str, metadata in examples.items():
            family = str(metadata.get('instrument_family_str', '')).strip().lower()
            instrument = str(metadata.get('instrument_str', '')).strip()
            if not family or not instrument:
                continue
            wav = base / 'audio' / f'{note_str}.wav'
            if not wav.exists():
                raise FileNotFoundError(wav)
            if note_str not in combined:
                row = dict(metadata)
                row['note_str'] = note_str
                row['_audio'] = str(wav.resolve())
                row['_archive'] = archive_split
                combined[note_str] = row
    return combined


def split_instruments(examples: dict[str, dict]) -> dict[str, str]:
    """Create deterministic instrument-disjoint splits, stratified by family.

    Families with >=3 instruments get at least one validation and one test
    instrument. With exactly two instruments, one is train and one is test.
    A single-instrument family stays in train. Guitar has seven instruments in
    the available NSynth subset, so guitar is guaranteed to span all 3 splits.
    """
    family_to_instruments: dict[str, set[str]] = defaultdict(set)
    for meta in examples.values():
        family = str(meta['instrument_family_str']).strip().lower()
        instrument = str(meta['instrument_str']).strip()
        family_to_instruments[family].add(instrument)

    assignment: dict[str, str] = {}
    for family, instruments_set in sorted(family_to_instruments.items()):
        instruments = sorted(instruments_set, key=stable_key)
        n = len(instruments)
        if n == 1:
            train_n, val_n, test_n = 1, 0, 0
        elif n == 2:
            train_n, val_n, test_n = 1, 0, 1
        else:
            test_n = max(1, round(n * 0.15))
            val_n = max(1, round(n * 0.15))
            if test_n + val_n >= n:
                test_n = 1
                val_n = 1
            train_n = n - val_n - test_n

        train_ids = instruments[:train_n]
        val_ids = instruments[train_n:train_n + val_n]
        test_ids = instruments[train_n + val_n:]
        for instrument in train_ids:
            assignment[instrument] = 'train'
        for instrument in val_ids:
            assignment[instrument] = 'val'
        for instrument in test_ids:
            assignment[instrument] = 'test'

        print(
            f'family_split {family}: instruments={n} train={len(train_ids)} '
            f'val={len(val_ids)} test={len(test_ids)}',
            flush=True,
        )
    return assignment


def build_nsynth_rows(
    examples: dict[str, dict],
    assignment: dict[str, str],
    per_train_instrument: int,
    per_val_instrument: int,
    per_test_instrument: int,
) -> tuple[list[dict], dict[str, set[str]]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in examples.values():
        grouped[str(row['instrument_str']).strip()].append(row)

    output: list[dict] = []
    split_instrument_sets: dict[str, set[str]] = {'train': set(), 'val': set(), 'test': set()}
    limits = {
        'train': per_train_instrument,
        'val': per_val_instrument,
        'test': per_test_instrument,
    }

    for instrument, notes in sorted(grouped.items()):
        product_split = assignment[instrument]
        split_instrument_sets[product_split].add(instrument)
        for note in evenly_select(notes, limits[product_split]):
            family = str(note['instrument_family_str']).strip().lower()
            is_guitar = family == 'guitar'
            output.append({
                'audio': note['_audio'],
                'split': product_split,
                'source': f'NSynth:{family}',
                'license': 'CC-BY-4.0',
                'guitar_present': is_guitar,
                'presence_intervals': None,
                'attack_times': [],
                # NSynth provides guitar/non-guitar identity but not guitar
                # attack timestamps. Guitar positives therefore supervise only
                # presence; non-guitar clips validly supervise zero guitar attacks.
                'attack_supervised': not is_guitar,
            })
    return output, split_instrument_sets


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
    parser.add_argument('--per-train-instrument', type=int, default=48)
    parser.add_argument('--per-val-instrument', type=int, default=48)
    parser.add_argument('--per-test-instrument', type=int, default=0, help='0 keeps all examples for held-out instruments')
    args = parser.parse_args()

    root = Path(args.nsynth_root)
    guitarset_rows = read_guitarset(Path(args.guitarset_manifest))
    examples = combined_nsynth_examples(root)
    assignment = split_instruments(examples)
    nsynth_rows, split_instruments_map = build_nsynth_rows(
        examples,
        assignment,
        args.per_train_instrument,
        args.per_val_instrument,
        args.per_test_instrument,
    )

    train_ids = split_instruments_map['train']
    val_ids = split_instruments_map['val']
    test_ids = split_instruments_map['test']
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError('NSynth instrument identity leakage across product splits')

    combined = guitarset_rows + nsynth_rows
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
    archive_counts = Counter(str(row['_archive']) for row in examples.values())

    print(f'guitarset_rows={len(guitarset_rows)}', flush=True)
    print(f'nsynth_unique_examples={len(examples)} archive_first_seen={json.dumps(dict(sorted(archive_counts.items())))}', flush=True)
    print(f'nsynth_selected_rows={len(nsynth_rows)}', flush=True)
    print(f'combined_rows={len(combined)}', flush=True)
    print('split_counts=' + json.dumps(dict(sorted(split_counts.items()))), flush=True)
    print('class_counts=' + json.dumps({f'{k[0]}:{"guitar" if k[1] else "non_guitar"}': v for k, v in sorted(class_counts.items())}), flush=True)
    print('attack_unsupervised_counts=' + json.dumps(dict(sorted(unsupervised_attack.items()))), flush=True)
    print('source_counts=' + json.dumps({f'{k[0]}:{k[1]}:{"guitar" if k[2] else "non_guitar"}': v for k, v in sorted(source_counts.items())}), flush=True)
    print(
        f'nsynth_instruments train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} overlap=0',
        flush=True,
    )

    for split in ('train', 'val', 'test'):
        guitar_rows = sum(1 for row in nsynth_rows if row['split'] == split and row['guitar_present'])
        nonguitar_rows = sum(1 for row in nsynth_rows if row['split'] == split and not row['guitar_present'])
        print(f'nsynth_{split}_rows guitar={guitar_rows} non_guitar={nonguitar_rows}', flush=True)
        if split in ('train', 'val', 'test') and guitar_rows == 0:
            raise RuntimeError(f'No NSynth guitar positives in {split} split')
        if nonguitar_rows == 0:
            raise RuntimeError(f'No NSynth non-guitar negatives in {split} split')

    print(f'wrote={out}', flush=True)


if __name__ == '__main__':
    main()

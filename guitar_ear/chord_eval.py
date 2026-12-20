"""Chord score for eval-v1 runs (CHORD-01, product PR #34). Report only: it gates nothing.

The product's pipeline JSON carries `chords` ([{start, end, label}], labels like C#maj7, Bbm7, N).
GuitarSet's JAMS files carry chord annotations (namespace "chord", Harte labels such as A:min7).
This module scores one against the other with mir_eval.chord, so chord names are measured
against real labels and not only against chords read back from the reference notes.

  refs   writes one small JSON per GuitarSet track with every chord annotation in its JAMS file
         (run where GuitarSet is: the prepare job). Nothing is guessed about which annotation is
         "instructed" or "performed": each is kept with its metadata and scored separately.
  score  scores each clip of a sets dir against those refs and pools by set, weighted by time.

  python guitar_ear/chord_eval.py refs  --guitarset ROOT --manifest SETS/manifest.json --out CHORDS
  python guitar_ear/chord_eval.py score --sets SETS --chords CHORDS --runs RUNS --out chords.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = 'guitar-ear-chord-eval/v1'
METRICS = ('root', 'majmin', 'thirds', 'sevenths', 'mirex')
PRODUCT_QUALITY_TO_HARTE = {'': 'maj', 'm': 'min', '7': '7', 'maj7': 'maj7', 'm7': 'min7',
                            'sus4': 'sus4', 'sus2': 'sus2', 'dim': 'dim'}
ROOTS = ['Ab', 'Bb', 'C#', 'Eb', 'F#', 'A', 'B', 'C', 'D', 'E', 'F', 'G']  # two-letter names first


def product_label_to_harte(label: str) -> str:
    label = str(label or 'N').strip()
    if label in ('', 'N', 'X'):
        return 'N'
    for root in ROOTS:
        if label.startswith(root):
            quality = label[len(root):]
            if quality not in PRODUCT_QUALITY_TO_HARTE:
                raise ValueError(f'unknown chord quality in {label!r}')
            return f'{root}:{PRODUCT_QUALITY_TO_HARTE[quality]}'
    raise ValueError(f'unknown chord root in {label!r}')


def chord_annotations(jam: dict) -> list[dict]:
    """Every chord annotation in a JAMS dict: intervals, Harte labels and what its metadata says."""
    out = []
    for index, ann in enumerate(a for a in jam.get('annotations', []) if a.get('namespace') == 'chord'):
        data = ann.get('data', [])
        if isinstance(data, dict):
            rows = list(zip(data['time'], data['duration'], data['value']))
        else:
            rows = [(o['time'], o['duration'], o['value']) for o in data]
        meta = ann.get('annotation_metadata', {}) or {}
        out.append({
            'index': index,
            'data_source': str(meta.get('data_source', '') or ''),
            'annotation_tools': str(meta.get('annotation_tools', '') or ''),
            'sandbox': ann.get('sandbox', {}) or {},
            'intervals': [[round(float(t), 6), round(float(t) + float(d), 6)] for t, d, _ in rows],
            'labels': [str(v) for _, _, v in rows],
        })
    return out


def write_refs(guitarset: Path, manifest: Path, out: Path) -> int:
    clips = json.loads(manifest.read_text(encoding='utf-8'))['clips']
    jams_by_stem = {p.stem: p for p in guitarset.rglob('*.jams')}
    out.mkdir(parents=True, exist_ok=True)
    tracks = sorted({c['clip_id'] for c in clips if c['set'] == 'clean'})
    written = 0
    for stem in tracks:
        if stem not in jams_by_stem:
            raise FileNotFoundError(f'no JAMS file for {stem}')
        jam = json.loads(jams_by_stem[stem].read_text(encoding='utf-8'))
        payload = {'schema': SCHEMA, 'gs_track': stem, 'annotations': chord_annotations(jam)}
        (out / f'{stem}.json').write_text(json.dumps(payload, sort_keys=True), encoding='utf-8')
        written += 1
    print(f'chord refs: {written} tracks -> {out}', flush=True)
    return written


def _window(intervals: list, labels: list, t0: float, duration: float) -> tuple[np.ndarray, list[str]]:
    iv, lb = [], []
    for (a, b), label in zip(intervals, labels):
        a2, b2 = max(a, t0), min(b, t0 + duration)
        if b2 - a2 > 1e-6:
            iv.append([a2 - t0, b2 - t0])
            lb.append(label)
    return np.array(iv, dtype=float).reshape(-1, 2), lb


def score_clip(ref_annotations: list[dict], est_chords: list[dict], duration: float, t0: float = 0.0) -> list[dict]:
    import mir_eval  # imported here so `refs` runs without it

    est = [c for c in est_chords if float(c['end']) > float(c['start'])]
    if not est:
        est = [{'start': 0.0, 'end': duration, 'label': 'N'}]
    est_iv = np.array([[float(c['start']), min(float(c['end']), duration)] for c in est], dtype=float)
    est_lb = [product_label_to_harte(c['label']) for c in est]
    keep = est_iv[:, 1] > est_iv[:, 0]
    est_iv = est_iv[keep]
    est_lb = [lb for lb, k in zip(est_lb, keep) if k]
    rows = []
    for ann in ref_annotations:
        ref_iv, ref_lb = _window(ann['intervals'], ann['labels'], t0, duration)
        if not len(ref_lb):
            continue
        scores = mir_eval.chord.evaluate(ref_iv, ref_lb, est_iv, est_lb)
        rows.append({'annotation': ann['index'], 'data_source': ann.get('data_source', ''),
                     'seconds': float(ref_iv[-1, 1] - ref_iv[0, 0]),
                     **{m: float(scores[m]) for m in METRICS}})
    return rows


def score(sets_dir: Path, chords_dir: Path, runs_dir: Path) -> dict:
    manifest = json.loads((sets_dir / 'manifest.json').read_text(encoding='utf-8'))
    per_set: dict[str, dict[str, Any]] = {}
    clips_out = []
    for clip in manifest['clips']:
        set_id, clip_id = clip['set'], clip['clip_id']
        bucket = per_set.setdefault(set_id, {'clips': 0, 'missing_run': 0, 'no_chords': 0, 'by_annotation': {}})
        bucket['clips'] += 1
        run_path = runs_dir / set_id / 'pipeline' / f'{clip_id}.json'
        if not run_path.exists():
            bucket['missing_run'] += 1
            continue
        run = json.loads(run_path.read_text(encoding='utf-8'))
        if not isinstance(run.get('chords'), list):
            bucket['no_chords'] += 1
            continue
        ref = json.loads((sets_dir / set_id / 'refs' / f'{clip_id}.json').read_text(encoding='utf-8'))
        gs_track = ref.get('gs_track') or clip_id
        anns = json.loads((chords_dir / f'{gs_track}.json').read_text(encoding='utf-8'))['annotations']
        rows = score_clip(anns, run['chords'], float(ref['duration']), float(ref.get('excerpt_start_s') or 0.0))
        clips_out.append({'set': set_id, 'clip_id': clip_id, 'scores': rows})
        for row in rows:
            agg = bucket['by_annotation'].setdefault(str(row['annotation']), {
                'data_source': row['data_source'], 'seconds': 0.0, 'clips': 0, **{m: 0.0 for m in METRICS}})
            agg['seconds'] += row['seconds']
            agg['clips'] += 1
            for m in METRICS:
                agg[m] += row[m] * row['seconds']
    for bucket in per_set.values():
        for agg in bucket['by_annotation'].values():
            for m in METRICS:
                agg[m] = round(agg[m] / agg['seconds'], 4) if agg['seconds'] else None
            agg['seconds'] = round(agg['seconds'], 2)
    return {'schema': SCHEMA, 'metrics': list(METRICS), 'weighting': 'time-weighted over clips (mir_eval.chord)',
            'sets': per_set, 'clips': clips_out}


def print_summary(result: dict) -> None:
    for set_id, bucket in result['sets'].items():
        extra = f" (no chords in {bucket['no_chords']} runs)" if bucket['no_chords'] else ''
        print(f"{set_id}: {bucket['clips']} clips{extra}")
        for index, agg in sorted(bucket['by_annotation'].items()):
            label = agg['data_source'] or f'annotation {index}'
            print(f"  {label}: " + ', '.join(f"{m} {agg[m]}" for m in METRICS))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('refs')
    r.add_argument('--guitarset', required=True)
    r.add_argument('--manifest', required=True)
    r.add_argument('--out', required=True)
    s = sub.add_parser('score')
    s.add_argument('--sets', required=True)
    s.add_argument('--chords', required=True)
    s.add_argument('--runs', required=True)
    s.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.cmd == 'refs':
        write_refs(Path(args.guitarset), Path(args.manifest), Path(args.out))
    else:
        result = score(Path(args.sets), Path(args.chords), Path(args.runs))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True), encoding='utf-8')
        print_summary(result)


if __name__ == '__main__':
    main()

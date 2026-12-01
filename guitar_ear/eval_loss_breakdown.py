"""Where are notes lost? Stage-by-stage diagnostics for an eval-v1 run (EVALUATION.md 3, 7.1).

Reads results.json (from score_transcription.py score), the reference JSONs and the per-clip
.stages.json files, re-matches every stage with the scorer's own matcher (onset 50 ms, pitch
50 cents, no offset; EVALUATION.md 4.1) and reports:

  1. a compact per-stage table (note P/R/F1, TAB accuracy, TAB-F1) per set,
  2. the clips with the lowest final F1 per set, with their stage F1s,
  3. where reference notes are lost: missed by basic_pitch, then lost (and regained) at
     guitar_ear_gate, decoder and final, with a cause for each lost note, and the false
     positives at every stage.

Diagnostic only: nothing here is an eval-v1 headline metric, and it never changes results.json.
The per-clip TP it recomputes must equal results.json, else it stops (different data or matcher).

Usage:
  python guitar_ear/eval_loss_breakdown.py --results <out>/results.json --sets <sets> --runs <runs> --out <out>
writes <out>/loss_breakdown.json and <out>/LOSS_BREAKDOWN.md and prints the markdown.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import score_transcription as st  # noqa: E402

NOTE_STAGES = st.NOTE_STAGES  # basic_pitch, guitar_ear_gate, decoder, final
TRANSITIONS = tuple(zip(NOTE_STAGES, NOTE_STAGES[1:]))  # (prev, stage)
CAUSES = ('merged', 'onset_moved', 'pitch_changed', 'removed')
NEAR_ONSET_S = st.ONSET_TOLERANCE  # 0.05
MOVED_ONSET_S = 0.200
WORST_N = 10


# ---------------------------------------------------------------------------
# per-clip analysis
# ---------------------------------------------------------------------------

def stage_pairs(ref: list[dict], est: list[dict]) -> list[tuple[int, int]]:
    """Exactly the scorer's onset-only matching (same arrays, same matcher)."""
    ref_iv, ref_hz, _ = st.to_arrays(ref)
    est_iv, est_hz, _ = st.to_arrays(est)
    return st.match_notes(ref_iv, ref_hz, est_iv, est_hz, offset_ratio=None)


def classify_lost(ref_note: dict, est: list[dict], matched_est: set[int]) -> str:
    """Why a reference note has no match at this stage.

    merged        an estimate with the same pitch starts within 50 ms but is matched to another ref note
    onset_moved   an estimate with the same pitch starts 50-200 ms away (e.g. moved by quantisation)
    pitch_changed an estimate with another pitch starts within 50 ms (wrong pitch / octave)
    removed       nothing nearby
    """
    start, midi = float(ref_note['start']), int(ref_note['midi'])
    same_near = same_moved = other_near = False
    for j, e in enumerate(est):
        d = round(abs(float(e['start']) - start), st.N_DECIMALS)  # rounded like mir_eval 0.8.2
        same = int(round(float(e['midi']))) == midi
        if same and d <= NEAR_ONSET_S:
            same_near = same_near or j in matched_est
        elif same and d <= MOVED_ONSET_S:
            same_moved = True
        elif not same and d <= NEAR_ONSET_S:
            other_near = True
    if same_near:
        return 'merged'
    if same_moved:
        return 'onset_moved'
    if other_near:
        return 'pitch_changed'
    return 'removed'


def _causes() -> dict[str, int]:
    return {c: 0 for c in CAUSES}


def analyse_clip(ref: list[dict], stages: dict[str, list[dict]]) -> dict:
    """Per-clip counts: matched ref sets per stage, transitions with causes, false positives."""
    matched: dict[str, set[int]] = {}
    out: dict[str, Any] = {'n_ref': len(ref), 'stages': {}, 'transitions': {}}
    for stage in NOTE_STAGES:
        est = stages[stage]
        pairs = stage_pairs(ref, est)
        matched[stage] = {r for r, _ in pairs}
        matched_est = {e for _, e in pairs}
        out['stages'][stage] = {'n_est': len(est), 'tp': len(pairs), 'fp': len(est) - len(pairs),
                                'fn': len(ref) - len(pairs)}
        if stage == NOTE_STAGES[0]:
            causes = _causes()
            for r in range(len(ref)):
                if r not in matched[stage]:
                    causes[classify_lost(ref[r], est, matched_est)] += 1
            out['missed_at_basic_pitch'] = {'count': len(ref) - len(pairs), 'causes': causes}
        else:
            prev = NOTE_STAGES[NOTE_STAGES.index(stage) - 1]
            lost = matched[prev] - matched[stage]
            causes = _causes()
            for r in sorted(lost):
                causes[classify_lost(ref[r], est, matched_est)] += 1
            out['transitions'][stage] = {'from': prev, 'lost': len(lost),
                                         'regained': len(matched[stage] - matched[prev]), 'causes': causes}
    return out


def _add(acc: dict, part: dict) -> None:
    for k, v in part.items():
        if isinstance(v, dict):
            _add(acc.setdefault(k, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            acc[k] = acc.get(k, 0) + v
        else:
            acc.setdefault(k, v)


def loss_breakdown(results: dict, sets_dir: Path, runs_dir: Path) -> dict:
    per_set: dict[str, dict] = {}
    clips_out = []
    for clip in results['clips']:
        if not all(s in clip['stages'] for s in NOTE_STAGES):
            continue  # e.g. a *-no-guitar-ear run scores final only
        set_id, clip_id = clip['set'], clip['clip_id']
        ref = st.load_reference(sets_dir / set_id / 'refs' / f'{clip_id}.json')['notes']
        with open(runs_dir / set_id / 'pipeline' / f'{clip_id}.stages.json', 'r', encoding='utf-8-sig') as handle:
            stages = json.load(handle)
        row = analyse_clip(ref, {s: stages[s] for s in NOTE_STAGES})
        for stage in NOTE_STAGES:
            want = clip['stages'][stage].get('tp')
            if want is not None and row['stages'][stage]['tp'] != want:
                raise RuntimeError(f'{set_id}/{clip_id} {stage}: TP {row["stages"][stage]["tp"]} != results.json {want} '
                                   '(different references, stage files or matcher)')
        clips_out.append({'set': set_id, 'clip_id': clip_id, **row})
        entry = per_set.setdefault(set_id, {'n_clips': 0})
        entry['n_clips'] += 1
        _add(entry, row)
    for entry in per_set.values():
        tp_bp = entry['stages']['basic_pitch']['tp']
        chain = tp_bp + sum(entry['transitions'][s]['regained'] - entry['transitions'][s]['lost']
                            for s in NOTE_STAGES[1:])
        entry['chain_check'] = chain == entry['stages']['final']['tp']
    order = {s: i for i, s in enumerate(st.SET_ORDER)}
    return {'spec': results.get('spec'), 'label': results.get('label'), 'date': results.get('date'),
            'matcher': (results.get('provenance') or {}).get('matcher'),
            'sets': {k: per_set[k] for k in sorted(per_set, key=lambda s: (order.get(s, 99), s))},
            'clips': clips_out}


# ---------------------------------------------------------------------------
# tables from results.json
# ---------------------------------------------------------------------------

def _pooled(agg: dict, metric: str):
    return (agg.get(metric) or {}).get('pooled')


def _sum_counts(results: dict, set_id: str, stage: str) -> dict[str, int]:
    acc: dict[str, int] = {}
    for clip in results['clips']:
        if clip['set'] == set_id and stage in clip['stages']:
            for k in ('n_ref', 'n_est', 'tab_correct', 'tab_pairs'):
                acc[k] = acc.get(k, 0) + int(clip['stages'][stage].get(k, 0))
    return acc


def stage_rows(results: dict) -> list[dict]:
    rows = []
    for set_id, entry in results['sets'].items():
        for stage in NOTE_STAGES + ('solver_only',):
            agg = entry['stages'].get(stage)
            if agg is None:
                continue
            row = {'set': set_id, 'stage': stage, 'n_ref': agg.get('n_ref'), 'n_est': agg.get('n_est'),
                   'precision': _pooled(agg, 'precision'), 'recall': _pooled(agg, 'recall'),
                   'f1': _pooled(agg, 'f1'), 'f1_mean': (agg.get('f1') or {}).get('mean'),
                   'tab_accuracy': _pooled(agg, 'tab_accuracy'), 'tab_f1': _pooled(agg, 'tab_f1'),
                   'tab_f1_derived': False}
            if stage == 'solver_only':
                # Not an eval-v1 metric: F1 with TP = correctly placed notes, est = solver outputs.
                c = _sum_counts(results, set_id, stage)
                row['tab_f1'] = st.prf(c.get('tab_correct', 0), c.get('n_est', 0), c.get('n_ref', 0))[2]
                row['tab_f1_derived'] = True
                row['placed_share'] = _pooled(agg, 'placed_share')
            rows.append(row)
    return rows


def worst_clips(results: dict, n: int = WORST_N) -> dict[str, list[dict]]:
    solver = {c['clip_id']: c['stages']['solver_only'].get('tab_accuracy')
              for c in results['clips'] if c['set'] == 'clean' and 'solver_only' in c['stages']}
    out: dict[str, list[dict]] = {}
    for set_id in results['sets']:
        clips = [c for c in results['clips'] if c['set'] == set_id and 'final' in c['stages']]
        clips.sort(key=lambda c: (c['stages']['final'].get('f1', 0.0), c['clip_id']))
        rows = []
        for c in clips[:n]:
            s = c['stages']
            stem = c['clip_id'].split('__')[0]
            rows.append({'clip_id': c['clip_id'], 'duration': c.get('duration'), 'n_ref': s['final'].get('n_ref'),
                         **{f'f1_{k}': (s.get(k) or {}).get('f1') for k in NOTE_STAGES},
                         'recall_final': s['final'].get('recall'), 'precision_final': s['final'].get('precision'),
                         'tab_accuracy': s['final'].get('tab_accuracy'), 'solver_tab_accuracy': solver.get(stem)})
        out[set_id] = rows
    return out


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------

def _f(x, digits: int = 3) -> str:
    return '—' if x is None else f'{x:.{digits}f}'


def _pct(a: int, b: int) -> str:
    return f'{a} ({100.0 * a / b:.1f}%)' if b else f'{a}'


def render(results: dict, breakdown: dict, worst: dict[str, list[dict]], rows: list[dict]) -> str:
    L = [f"# Stage diagnostics — {results.get('date')}-{results.get('label')} ({results.get('spec')})", '']
    if (results.get('provenance') or {}).get('matcher') != st.MATCHER_MIR_EVAL:
        L += ['**Fallback matcher: not comparable (EVALUATION.md 8.3.7).**', '']
    if results.get('invalid'):
        L += [f"**{len(results['invalid'])} invalid clip(s); run valid: no.** "
              + ', '.join(f"{r['set']}/{r['clip_id']} ({r['reason']})" for r in results['invalid']), '']
    L += ['## Per-stage table (pooled)', '',
          '| Set | Stage | n_ref | n_est | P | R | F1 | F1 mean | TAB acc | TAB-F1 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        tab_f1 = _f(r['tab_f1']) + (' *' if r['tab_f1_derived'] else '')
        L.append(f"| {r['set']} | {r['stage']} | {r['n_ref']} | {r['n_est'] if r['n_est'] is not None else '—'} | "
                 f"{_f(r['precision'])} | {_f(r['recall'])} | {_f(r['f1'])} | {_f(r['f1_mean'])} | "
                 f"{_f(r['tab_accuracy'])} | {tab_f1} |")
    L += ['', 'TAB is defined only for `final` and `solver_only` (earlier stages carry no string/fret). '
          '`*` solver_only TAB-F1 is derived here (TP = correctly placed notes), not an eval-v1 metric.', '']

    L += [f'## Lowest final F1 ({WORST_N} per set)', '']
    for set_id, items in worst.items():
        L += [f'### {set_id}', '',
              '| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for w in items:
            L.append(f"| {w['clip_id']} | {_f(w['duration'], 1)} | {w['n_ref']} | {_f(w['f1_basic_pitch'])} | "
                     f"{_f(w['f1_guitar_ear_gate'])} | {_f(w['f1_decoder'])} | {_f(w['f1_final'])} | "
                     f"{_f(w['precision_final'])} | {_f(w['recall_final'])} | {_f(w['tab_accuracy'])} | "
                     f"{_f(w['solver_tab_accuracy'])} |")
        L.append('')

    L += ['## Where notes are lost', '',
          'Reference notes, followed stage by stage (onset 50 ms, pitch 50 cents). `lost at X` = matched at the '
          'previous stage, unmatched at X; `regained` = the reverse. Percentages are of n_ref.', '',
          '| Set | clips | n_ref | missed by basic_pitch | matched at basic_pitch | lost at guitar_ear_gate | '
          'lost at decoder | lost at final | regained | matched at final |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for set_id, e in breakdown['sets'].items():
        n = e['n_ref']
        t = e['transitions']
        regained = sum(t[s]['regained'] for s in NOTE_STAGES[1:])
        L.append(f"| {set_id} | {e['n_clips']} | {n} | {_pct(e['missed_at_basic_pitch']['count'], n)} | "
                 f"{_pct(e['stages']['basic_pitch']['tp'], n)} | {_pct(t['guitar_ear_gate']['lost'], n)} | "
                 f"{_pct(t['decoder']['lost'], n)} | {_pct(t['final']['lost'], n)} | {_pct(regained, n)} | "
                 f"{_pct(e['stages']['final']['tp'], n)} |")
    L += ['', 'Cause of each miss/loss: `merged` = a same-pitch estimate within 50 ms is matched to another '
          'reference note; `onset_moved` = same pitch 50–200 ms away; `pitch_changed` = another pitch within 50 ms; '
          '`removed` = nothing nearby.', '',
          '| Set | Where | count | merged | onset_moved | pitch_changed | removed |', '|---|---|---|---|---|---|---|']
    for set_id, e in breakdown['sets'].items():
        m = e['missed_at_basic_pitch']
        L.append(f"| {set_id} | missed by basic_pitch | {m['count']} | "
                 + ' | '.join(str(m['causes'][c]) for c in CAUSES) + ' |')
        for stage in NOTE_STAGES[1:]:
            tr = e['transitions'][stage]
            L.append(f"| {set_id} | lost at {stage} | {tr['lost']} | "
                     + ' | '.join(str(tr['causes'][c]) for c in CAUSES) + ' |')
    L += ['', 'False positives (estimates with no reference match) per stage:', '',
          '| Set | Stage | n_est | TP | FP | FP share of estimates |', '|---|---|---|---|---|---|']
    for set_id, e in breakdown['sets'].items():
        for stage in NOTE_STAGES:
            s = e['stages'][stage]
            share = s['fp'] / s['n_est'] if s['n_est'] else None
            L.append(f"| {set_id} | {stage} | {s['n_est']} | {s['tp']} | {s['fp']} | {_f(share)} |")
    L.append('')
    return '\n'.join(L)


def build_report(results: dict, sets_dir: Path, runs_dir: Path) -> tuple[dict, str]:
    breakdown = loss_breakdown(results, sets_dir, runs_dir)
    worst = worst_clips(results)
    rows = stage_rows(results)
    payload = dict(breakdown, stage_table=rows, worst_clips=worst)
    return payload, render(results, breakdown, worst, rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Stage-by-stage loss diagnostics for an eval-v1 run.')
    parser.add_argument('--results', required=True)
    parser.add_argument('--sets', required=True)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    with open(args.results, 'r', encoding='utf-8') as handle:
        results = json.load(handle)
    payload, text = build_report(results, Path(args.sets), Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'loss_breakdown.json').write_bytes(
        (json.dumps(st._clean_nan(payload), indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))
    (out / 'LOSS_BREAKDOWN.md').write_bytes(text.encode('utf-8'))
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

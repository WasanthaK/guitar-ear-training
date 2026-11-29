"""pytest for guitar_ear/score_transcription.py (docs/EVALUATION.md 3-5, 8.3, 9).

Without mir_eval installed, run with EVAL_ALLOW_FALLBACK_MATCHER=1 (the parity test is then
skipped). The CI workflow installs mir_eval==0.8.2 and sets EVAL_REQUIRE_MIR_EVAL=1 so the
parity test cannot be skipped there.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

import score_transcription as st


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}


def note(start, midi, string=None, fret=None, dur=0.4):
    if string is not None and fret is None:
        fret = midi - OPEN[string]
    return {'start': start, 'end': start + dur, 'midi': midi, 'string': string, 'fret': fret}


def ref_notes():
    return [note(0.5, 52, 6), note(1.0, 55, 3), note(1.5, 64, 1), note(2.0, 57, 5), note(2.5, 62, 2)]


def score(ref, est, tab=True):
    return st.score_note_stage(ref, est, with_tab=tab)[0]


def have_mir_eval() -> bool:
    try:
        import mir_eval.transcription  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# note metrics (4.1, 4.2)
# ---------------------------------------------------------------------------

def test_exact_match_f1_one():
    m = score(ref_notes(), ref_notes())
    assert m['tp'] == 5 and m['f1'] == 1.0 and m['precision'] == 1.0 and m['recall'] == 1.0
    assert m['f1_off'] == 1.0
    assert m['tab_accuracy'] == 1.0 and m['tab_f1'] == 1.0
    assert m['onset_err_ms'] == 0.0
    assert m['playable_share'] == 1.0


def test_all_wrong_pitch_one_semitone():
    est = [dict(n, midi=n['midi'] + 1) for n in ref_notes()]
    m = score(ref_notes(), est)
    assert m['tp'] == 0 and m['f1'] == 0.0 and m['precision'] == 0.0
    assert 'tab_accuracy' not in m  # undefined: no pairs
    assert 'onset_err_ms' not in m


def test_onset_shift_60ms_is_miss_and_inside_tolerance_is_hit():
    ref = ref_notes()
    assert score(ref, [dict(n, start=n['start'] + 0.060, end=n['end'] + 0.060) for n in ref])['f1'] == 0.0
    inside = score(ref, [dict(n, start=n['start'] + 0.049, end=n['end'] + 0.049) for n in ref])
    assert inside['f1'] == 1.0
    assert inside['onset_err_ms'] == pytest.approx(49.0)
    assert score(ref, [dict(n, start=n['start'] - 0.051, end=n['end'] - 0.051) for n in ref])['f1'] == 0.0


def test_onset_exactly_50ms_is_hit_despite_float_error():
    ref = [note(1.0, 60, 2)]
    est = [note(1.05, 60, 2)]  # 1.05 - 1.0 = 0.05000000000000004
    assert score(ref, est)['tp'] == 1


def test_wrong_string_right_pitch_tab_zero():
    ref = ref_notes()
    est = copy.deepcopy(ref)
    est[1] = note(1.0, 55, 4)   # G on the D string, fret 5
    est[2] = note(1.5, 64, 2)   # e on the B string, fret 5
    m = score(ref, est)
    assert m['f1'] == 1.0
    assert m['tab_pairs'] == 5 and m['tab_correct'] == 3
    assert m['tab_accuracy'] == pytest.approx(0.6)
    one = score([note(1.0, 55, 3)], [note(1.0, 55, 4)])
    assert one['f1'] == 1.0 and one['tab_accuracy'] == 0.0 and one['tab_f1'] == 0.0


def test_null_est_string_counts_wrong_and_null_ref_string_skipped():
    ref = [note(0.5, 52, 6), {'start': 1.0, 'end': 1.4, 'midi': 30, 'string': None, 'fret': None}]
    est = [{'start': 0.5, 'end': 0.9, 'midi': 52, 'string': None, 'fret': None},
           {'start': 1.0, 'end': 1.4, 'midi': 30, 'string': 6, 'fret': 0}]
    m = score(ref, est)
    assert m['tp'] == 2 and m['tab_pairs'] == 1 and m['tab_correct'] == 0


def test_duplicate_estimates_match_once():
    ref = [note(1.0, 60, 2)]
    est = [note(1.0, 60, 2), note(1.01, 60, 2)]
    m = score(ref, est)
    assert m['tp'] == 1 and m['precision'] == 0.5 and m['recall'] == 1.0
    assert m['f1'] == pytest.approx(2 / 3)


def test_empty_sides():
    m = score(ref_notes(), [])
    assert m['tp'] == 0 and m['precision'] == 0.0 and m['f1'] == 0.0 and 'playable_share' not in m
    m = score([], ref_notes())
    assert m['tp'] == 0 and m['recall'] == 0.0


def test_offset_secondary_metric():
    ref = [note(1.0, 60, 2, dur=1.0)]
    # tolerance = max(0.2 * 1.0, 0.05) = 0.2 s
    assert score(ref, [note(1.0, 60, 2, dur=1.19)])['tp_off'] == 1
    m = score(ref, [note(1.0, 60, 2, dur=1.3)])
    assert m['tp'] == 1 and m['tp_off'] == 0 and m['f1_off'] == 0.0
    short = [note(1.0, 60, 2, dur=0.1)]  # tolerance = max(0.02, 0.05) = 0.05
    assert score(short, [note(1.0, 60, 2, dur=0.14)])['tp_off'] == 1
    assert score(short, [note(1.0, 60, 2, dur=0.16)])['tp_off'] == 0


def test_zero_length_notes_are_extended_and_counted():
    ref = [{'start': 1.0, 'end': 1.0, 'midi': 60, 'string': 2, 'fret': 1}]
    m = score(ref, ref)
    assert m['n_end_fixed'] == 2 and m['tp'] == 1


def test_pitch_tolerance_quarter_tone_boundary():
    iv = np.array([[1.0, 1.5]])
    hz = st.midi_to_hz([60])
    assert len(st.match_notes(iv, hz, iv, hz * 2 ** (49.9 / 1200))) == 1
    assert len(st.match_notes(iv, hz, iv, hz * 2 ** (50.1 / 1200))) == 0


def test_maximum_matching_beats_greedy():
    # est0 matches ref0 and ref1, est1 only ref0: greedy est0->ref0 gives 1, maximum is 2.
    ref = [note(0.10, 60, 2), note(0.16, 60, 2)]
    est = [note(0.13, 60, 2), note(0.06, 60, 2)]
    pairs = st.fallback_match_notes(*st.to_arrays(ref)[:2], *st.to_arrays(est)[:2], offset_ratio=None)
    assert sorted(pairs) == [(0, 1), (1, 0)]
    assert score(ref, est)['tp'] == 2


# ---------------------------------------------------------------------------
# fallback matcher parity (skipped without mir_eval)
# ---------------------------------------------------------------------------

def _random_case(rng, n_ref, n_est):
    rs = np.sort(rng.uniform(0, 5, n_ref))
    ref_iv = np.stack([rs, rs + rng.uniform(0.01, 1.0, n_ref)], axis=1)
    ref_hz = st.midi_to_hz(rng.integers(55, 62, n_ref))
    pick = rng.integers(0, n_ref, n_est)
    es = ref_iv[pick, 0] + rng.normal(0, 0.04, n_est)
    es = np.clip(es, 0, None)
    est_iv = np.stack([es, es + rng.uniform(0.01, 1.0, n_est)], axis=1)
    est_hz = ref_hz[pick] * 2 ** (rng.normal(0, 40, n_est) / 1200)
    return ref_iv, ref_hz, est_iv, est_hz


def test_fallback_matcher_parity_with_mir_eval():
    if not have_mir_eval():
        if os.environ.get('EVAL_REQUIRE_MIR_EVAL') == '1':
            pytest.fail('mir_eval required for the parity test (EVAL_REQUIRE_MIR_EVAL=1)')
        pytest.skip('mir_eval not installed')
    import mir_eval
    import mir_eval.transcription as t
    assert mir_eval.__version__ == st.MIR_EVAL_PIN
    rng = np.random.default_rng(7)
    for case in range(300):
        args = _random_case(rng, int(rng.integers(1, 25)), int(rng.integers(1, 25)))
        for kwargs in ({'offset_ratio': None}, {'offset_ratio': 0.2, 'offset_min_tolerance': 0.05}):
            kw = dict(onset_tolerance=0.05, pitch_tolerance=50.0, strict=False, **kwargs)
            expected = [(int(r), int(e)) for r, e in t.match_notes(*args, **kw)]
            got = [(int(r), int(e)) for r, e in st.fallback_match_notes(*args, **kw)]
            assert got == expected, (case, kwargs)


# ---------------------------------------------------------------------------
# playable (4.3), solver_only, reference
# ---------------------------------------------------------------------------

def test_playable_rules():
    chord = [note(1.0, 48, 5, 3), note(1.01, 52, 4, 2), note(1.02, 55, 3, 0), note(1.03, 60, 2, 1), note(1.04, 64, 1, 0)]
    assert all(st.playable_flags(chord))  # C major open chord
    wide = [note(1.0, 45 + 1, 5, 1), note(1.02, 50 + 6, 4, 6)]  # span 5
    assert st.playable_flags(wide) == [False, False]
    ok_span = [note(1.0, 46, 5, 1), note(1.02, 55, 4, 5)]  # span 4
    assert st.playable_flags(ok_span) == [True, True]
    same_string = [note(1.0, 60, 2, 1), note(1.03, 62, 2, 3)]
    assert st.playable_flags(same_string) == [False, False]
    later = [note(1.0, 60, 2, 1), note(1.051, 62, 2, 3)]  # 51 ms: separate groups
    assert st.playable_flags(later) == [True, True]
    wrong_fret = [{'start': 1.0, 'end': 1.4, 'midi': 60, 'string': 2, 'fret': 2}]
    assert st.playable_flags(wrong_fret) == [False]
    null = [{'start': 1.0, 'end': 1.4, 'midi': 60, 'string': None, 'fret': None}]
    assert st.playable_flags(null) == [False]
    assert st.playable_flags([note(1.0, 88, 1, 24)]) == [True]
    assert st.playable_flags([{'start': 1.0, 'end': 1.4, 'midi': 89, 'string': 1, 'fret': 25}]) == [False]


def test_solver_only_scoring():
    ref = ref_notes() + [{'start': 3.0, 'end': 3.4, 'midi': 30, 'string': None, 'fret': None}]
    out = [{'start': n['start'], 'end': n['end'], 'midi': n['midi'],
            'guitar': None if n['string'] is None else {'string': n['string'], 'fret': n['fret']}} for n in ref]
    out[0]['guitar'] = {'string': 5, 'fret': 7}  # E3 on A string
    out[1]['guitar'] = None
    m = st.score_solver(ref, out)
    assert m['tab_pairs'] == 5 and m['tab_correct'] == 3 and m['tab_accuracy'] == pytest.approx(0.6)
    assert m['n_placed'] == 4 and m['placed_share'] == pytest.approx(4 / 6)
    assert m['n_playable'] == 4 and m['playable_share'] == pytest.approx(4 / 6)
    with pytest.raises(st.ClipInvalid, match='solver_length_mismatch'):
        st.score_solver(ref, out[:-1])
    bad = copy.deepcopy(out)
    bad[2]['midi'] = 65
    with pytest.raises(st.ClipInvalid, match='solver_midi_mismatch'):
        st.score_solver(ref, bad)


def test_reference_playable():
    m = st.score_reference(ref_notes())
    assert m['n_playable'] == 5 and m['playable_share'] == 1.0


# ---------------------------------------------------------------------------
# aggregation + bootstrap (4.4)
# ---------------------------------------------------------------------------

def test_bootstrap_indices_deterministic_and_per_spec():
    a = st.bootstrap_indices(7)
    b = st.bootstrap_indices(7)
    assert a.shape == (1000, 7) and np.array_equal(a, b)
    expected = np.random.default_rng(20261129).integers(0, 7, size=(1000, 7))
    assert np.array_equal(a, expected)


def test_aggregate_stage_pooled_mean_and_ci():
    clips = []
    for tp, n_est, n_ref in ((5, 5, 5), (0, 4, 4), (2, 4, 2)):
        p, r, f = st.prf(tp, n_est, n_ref)
        clips.append({'n_ref': n_ref, 'n_est': n_est, 'tp': tp, 'tp_off': tp, 'precision': p, 'recall': r,
                      'f1': f, 'precision_off': p, 'recall_off': r, 'f1_off': f})
    idx = st.bootstrap_indices(3)
    agg = st.aggregate_stage('decoder', clips, [1.0, -3.0, 5.0], idx)
    again = st.aggregate_stage('decoder', copy.deepcopy(clips), [1.0, -3.0, 5.0], idx)
    assert agg == again
    assert agg['n_ref'] == 11 and agg['n_est'] == 13
    assert agg['precision']['pooled'] == pytest.approx(7 / 13)
    assert agg['recall']['pooled'] == pytest.approx(7 / 11)
    f1s = [c['f1'] for c in clips]
    assert agg['f1']['mean'] == pytest.approx(np.mean(f1s))
    assert agg['f1']['median'] == pytest.approx(np.median(f1s))
    assert agg['f1']['n_clips_defined'] == 3
    stats = np.array(f1s)[idx].mean(axis=1)
    assert agg['f1']['ci95_mean'] == pytest.approx(list(np.percentile(stats, [2.5, 97.5])))
    lo, hi = agg['f1']['ci95_pooled']
    assert lo <= agg['f1']['pooled'] <= hi
    assert agg['onset_err_ms'] == {'median_pooled': 1.0}
    assert 'tab_accuracy' not in agg  # not a final stage


def test_undefined_metric_uses_defined_clips_only():
    base = {'n_ref': 2, 'n_est': 2, 'tp': 2, 'tp_off': 2, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0,
            'precision_off': 1.0, 'recall_off': 1.0, 'f1_off': 1.0, 'tab_f1': 1.0, 'n_playable': 2,
            'playable_share': 1.0}
    c1 = dict(base, tab_pairs=2, tab_correct=1, tab_accuracy=0.5)
    c2 = dict(base, tab_pairs=0, tab_correct=0)
    agg = st.aggregate_stage('final', [c1, c2], [], st.bootstrap_indices(2))
    assert agg['tab_accuracy']['n_clips_defined'] == 1
    assert agg['tab_accuracy']['mean'] == 0.5 and agg['tab_accuracy']['pooled'] == 0.5


# ---------------------------------------------------------------------------
# full run on a synthetic sets/runs layout
# ---------------------------------------------------------------------------

def _wj(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf-8')


def make_run(tmp: Path, *, shift=0.0, unavailable=(), missing_stages=(), bad_midi=(), solver_missing=()):
    sets, runs = tmp / 'sets', tmp / 'runs'
    clips = []
    for set_id, suffix, ratio in (('clean', '', None), ('mix-m06', '__m06', -6.0), ('mix-m12', '__m12', -12.0)):
        for k in range(4):
            stem = f'05_Test{k}-100-C_comp'
            clip_id = stem + suffix
            notes = [note(0.5 + 0.7 * i + 0.01 * k, 50 + ((i + k) % 7), 4) for i in range(6)]
            ref = {'clip_id': clip_id, 'source': 'guitarset' if ratio is None else 'guitarset+babyslakh',
                   'ratio_db': ratio, 'sample_rate': 44100, 'duration': 5.0, 'notes': notes, 'spec': 'eval-v1'}
            _wj(sets / set_id / 'refs' / f'{clip_id}.json', ref)
            clips.append({'set': set_id, 'clip_id': clip_id})
            est = [dict(n, start=n['start'] + shift, end=n['end'] + shift) for n in notes[: 6 - (k % 3)]]
            if clip_id in bad_midi:
                est[0] = dict(est[0], midi=60.5)
            stages = {'basic_pitch': est + [note(4.5, 70)], 'guitar_ear_gate': est, 'decoder': est,
                      'final': [dict(n, string=3, fret=n['midi'] - 55) if i == 0 and n['midi'] >= 55 else n
                                for i, n in enumerate(est)]}
            stages = {s: [dict(n, string=None, fret=None) for n in v] if s != 'final' else v
                      for s, v in stages.items()}
            out = {'engine': 'phase2d-test', 'notes': [],
                   'summary': {'guitarEar': {'available': clip_id not in unavailable, 'model': 'guitar-ear-v0.2d'}}}
            _wj(runs / set_id / 'pipeline' / f'{clip_id}.json', out)
            if clip_id not in missing_stages:
                _wj(runs / set_id / 'pipeline' / f'{clip_id}.stages.json', stages)
            if set_id == 'clean' and clip_id not in solver_missing:
                solver = {'notes': [{'start': n['start'], 'end': n['end'], 'midi': n['midi'],
                                     'guitar': {'string': n['string'], 'fret': n['fret']}} for n in notes]}
                _wj(runs / 'clean' / 'solver' / f'{clip_id}.json', solver)
    _wj(sets / 'manifest.json', {'spec': 'eval-v1', 'split': 'test', 'clips': clips})
    (runs / 'wall.txt').write_text('﻿wall_seconds=42\n', encoding='utf-8')
    return sets, runs


def test_score_run_schema_and_outputs(tmp_path):
    sets, runs = make_run(tmp_path)
    res = st.score_run(sets, runs, '2026-12-02-unit-test')
    assert res['label'] == 'unit-test' and res['date'] == '2026-12-02'
    assert st.validate_results(st._clean_nan(res)) == []
    assert res['valid'] is True and res['invalid'] == []
    assert res['provenance']['wall_seconds'] == 42
    assert res['provenance']['matcher'] in (st.MATCHER_MIR_EVAL, st.MATCHER_FALLBACK)
    assert res['provenance']['matcher'] == (st.MATCHER_MIR_EVAL if have_mir_eval() else st.MATCHER_FALLBACK)
    assert len(set(res['provenance']['set_manifest_sha256'].values())) == 1
    clean = res['sets']['clean']
    assert clean['n_clips'] == 4
    assert list(clean['stages']) == ['basic_pitch', 'guitar_ear_gate', 'decoder', 'final', 'solver_only', 'reference']
    assert 'solver_only' not in res['sets']['mix-m06']['stages']
    final = clean['stages']['final']
    # clips k=0..3 drop k%3 notes of 6: recall 6/6, 5/6, 4/6, 6/6; precision 1.
    assert final['recall']['pooled'] == pytest.approx(21 / 24)
    assert final['precision']['pooled'] == 1.0
    assert final['tab_accuracy']['n_clips_defined'] == 4
    assert 'tab_accuracy' not in clean['stages']['decoder']
    assert clean['stages']['basic_pitch']['precision']['pooled'] == pytest.approx(21 / 25)
    assert clean['stages']['solver_only']['tab_accuracy']['pooled'] == 1.0
    assert clean['stages']['reference']['playable_share']['pooled'] == 1.0
    assert set(clean['stages']['solver_only']) == {'n_ref', 'n_est', 'tab_accuracy', 'placed_share', 'playable_share'}
    st.write_outputs(res, tmp_path / 'out')
    loaded = json.loads((tmp_path / 'out' / 'results.json').read_text(encoding='utf-8'))
    assert st.validate_results(loaded) == []
    summary = (tmp_path / 'out' / 'SUMMARY.md').read_text(encoding='utf-8')
    assert summary.startswith('# unit-test — 2026-12-02 (eval-v1)')
    assert '| clean | final |' in summary and '| clean | solver_only | — |' in summary
    assert 'Median onset error (final, pooled): clean 0.000 ms' in summary
    # deterministic: rescoring gives identical results (minus nothing)
    res2 = st.score_run(sets, runs, '2026-12-02-unit-test')
    assert st.results_text(res2) == st.results_text(res)


def test_invalid_clips_listed_and_run_invalid(tmp_path):
    sets, runs = make_run(tmp_path, unavailable={'05_Test1-100-C_comp__m06'},
                          missing_stages={'05_Test2-100-C_comp__m12'}, bad_midi={'05_Test0-100-C_comp'},
                          solver_missing={'05_Test3-100-C_comp'})
    res = st.score_run(sets, runs, 'broken-run', date='2026-12-03')
    reasons = {(r['set'], r['clip_id']): r['reason'] for r in res['invalid']}
    assert reasons == {
        ('clean', '05_Test0-100-C_comp'): 'bad_midi',
        ('clean', '05_Test3-100-C_comp'): 'solver_output_missing',
        ('mix-m06', '05_Test1-100-C_comp__m06'): 'guitar_ear_unavailable',
        ('mix-m12', '05_Test2-100-C_comp__m12'): 'stages_missing',
    }
    assert res['valid'] is False
    assert res['sets']['clean']['n_clips'] == 2 and res['sets']['mix-m06']['n_clips'] == 3
    assert st.validate_results(st._clean_nan(res)) == []


def test_no_guitar_ear_label_scores_final_only(tmp_path):
    sets, runs = make_run(tmp_path, unavailable={'05_Test1-100-C_comp'})
    res = st.score_run(sets, runs, '2026-12-02-baseline-no-guitar-ear')
    assert res['valid'] is True
    assert list(res['sets']['clean']['stages']) == ['final', 'solver_only', 'reference']
    assert res['provenance']['cli'].endswith('--no-guitar-ear')


def test_validate_results_rejects_bad_shapes(tmp_path):
    sets, runs = make_run(tmp_path)
    res = st._clean_nan(st.score_run(sets, runs, '2026-12-02-unit-test'))
    bad = copy.deepcopy(res)
    del bad['provenance']['scorer_sha256']
    assert any('scorer_sha256' in e for e in st.validate_results(bad))
    bad = copy.deepcopy(res)
    bad['config']['onset_tolerance_s'] = 0.1
    assert any('config' in e for e in st.validate_results(bad))
    bad = copy.deepcopy(res)
    bad['sets']['clean']['stages']['decoder']['tab_accuracy'] = bad['sets']['clean']['stages']['final']['tab_accuracy']
    assert any('not defined for stage' in e for e in st.validate_results(bad))
    bad = copy.deepcopy(res)
    bad['valid'] = False
    assert any('valid' in e for e in st.validate_results(bad))
    bad = copy.deepcopy(res)
    bad['sets']['clean']['stages']['final']['f1']['ci95_mean'] = [0.1]
    assert st.validate_results(bad)


# ---------------------------------------------------------------------------
# compare (8.3, 8.4)
# ---------------------------------------------------------------------------

def _as_mir_eval(res):
    res = st._clean_nan(copy.deepcopy(res))
    res['provenance']['matcher'] = st.MATCHER_MIR_EVAL
    res['provenance']['mir_eval'] = st.MIR_EVAL_PIN
    return res


def test_compare_paired_bootstrap(tmp_path):
    sa, ra = make_run(tmp_path / 'a', shift=0.0)
    sb, rb = make_run(tmp_path / 'b', shift=0.0)
    a = _as_mir_eval(st.score_run(sa, ra, '2026-12-02-model-a'))
    b = _as_mir_eval(st.score_run(sb, rb, '2026-12-02-model-b'))
    b['provenance']['set_manifest_sha256'] = a['provenance']['set_manifest_sha256']
    code, lines, rows = st.compare_results(a, b)
    assert code == 0
    assert all(r['verdict'] == 'no detectable difference' and r['delta_f1_mean'] == 0 for r in rows)
    assert lines[-1].startswith('DECISION (8.4.2): keep A')
    # B strictly better on every clip -> CI entirely above 0 -> "better"
    b2 = copy.deepcopy(b)
    for c in b2['clips']:
        c['stages']['final']['f1'] = min(1.0, c['stages']['final']['f1'] + 0.1)
        for cc in a['clips']:
            if (cc['set'], cc['clip_id']) == (c['set'], c['clip_id']) and cc['stages']['final']['f1'] >= 1.0:
                cc['stages']['final']['f1'] = 0.95
    code, lines, rows = st.compare_results(a, b2)
    assert code == 0 and all(r['verdict'] == 'better' for r in rows)
    assert all(r['ci95'][0] > 0 for r in rows)
    assert lines[-1].startswith('DECISION (8.4.2): adopt B')


def test_compare_not_comparable(tmp_path):
    sets, runs = make_run(tmp_path)
    res = st.score_run(sets, runs, '2026-12-02-model-a')
    a = _as_mir_eval(res)
    b = copy.deepcopy(a)
    b['label'] = 'model-b'
    assert st.compare_results(a, b)[0] == 0
    fb = copy.deepcopy(b)
    fb['provenance']['matcher'] = st.MATCHER_FALLBACK
    code, lines, _ = st.compare_results(a, fb)
    assert code == 1 and lines[0].startswith('NOT COMPARABLE: ') and 'fallback' in lines[0]
    for mutate, word in (
        (lambda r: r.update(valid=False), 'not valid'),
        (lambda r: r['provenance'].update(scorer_sha256='x'), 'scorer_sha256'),
        (lambda r: r['provenance'].update(node='v20.1.0'), 'Node major'),
        (lambda r: r['provenance'].update(npm_packages={'x': '1'}), 'npm_packages'),
        (lambda r: r['provenance'].update(set_manifest_sha256={'clean': 'y'}), 'set_manifest'),
        (lambda r: r['clips'].pop(), 'clip list'),
        (lambda r: r.update(label='model-a'), 'same label'),
    ):
        m = copy.deepcopy(b)
        mutate(m)
        code, lines, _ = st.compare_results(a, m)
        assert code == 1 and word in lines[0], word
    m = copy.deepcopy(b)
    m['provenance']['npm_packages'] = {'x': '1'}
    assert st.compare_results(a, m, allow_package_change=True)[0] == 0


# ---------------------------------------------------------------------------
# ci gate (6)
# ---------------------------------------------------------------------------

def test_ci_layout_and_gate(tmp_path):
    fixtures, runs = tmp_path / 'fx', tmp_path / 'runs'
    for clip_id in ('ci-funk-comp', 'ci-jazz-comp', 'ci-rock-solo'):
        notes = [note(0.5 + 0.5 * i, 50 + i, 4) for i in range(8)]
        _wj(fixtures / f'{clip_id}.ref.json', {'clip_id': clip_id, 'source': 'guitarset', 'ratio_db': None,
                                               'sample_rate': 44100, 'duration': 10.0, 'notes': notes})
        _wj(fixtures / f'{clip_id}.notes_in.json', {'notes': [{k: n[k] for k in ('start', 'end', 'midi')} for n in notes]})
        (fixtures / f'{clip_id}.wav').write_bytes(b'RIFF')
        _wj(runs / f'{clip_id}.json', {'engine': 'e', 'summary': {'guitarEar': {'available': True, 'model': 'm'}}})
        _wj(runs / f'{clip_id}.stages.json', {s: notes for s in st.NOTE_STAGES})
        _wj(runs / 'solver' / f'{clip_id}.json',
            {'notes': [dict(n, guitar={'string': n['string'], 'fret': n['fret']}) for n in notes]})
    out = tmp_path / 'ci-results.json'
    assert st.main(['ci', '--fixtures', str(fixtures), '--runs', str(runs), '--out', str(out)]) == 0
    baseline = json.loads(out.read_text(encoding='utf-8'))
    assert st.validate_results(baseline) == []
    assert baseline['sets']['ci']['n_clips'] == 3
    assert st.main(['ci', '--fixtures', str(fixtures), '--runs', str(runs), '--baseline', str(out)]) == 0
    # a drop in final TAB accuracy > 0.05 fails the gate
    worse = copy.deepcopy(baseline)
    worse['sets']['ci']['stages']['final']['tab_accuracy']['pooled'] = 0.9
    ok, msgs = st.ci_gate(worse, baseline)
    assert not ok and any('tab_accuracy' in m for m in msgs)
    # a rise > 0.03 only warns
    stale = copy.deepcopy(baseline)
    stale['sets']['ci']['stages']['final']['f1']['pooled'] = 0.9
    ok, msgs = st.ci_gate(baseline, stale)
    assert ok and any(m.startswith('::warning::baseline stale') for m in msgs)
    # scorer change requires a re-baseline
    other = copy.deepcopy(baseline)
    other['provenance']['scorer_sha256'] = '0' * 64
    assert st.ci_gate(baseline, other)[0] is False


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------

def test_cli_arg_parsing():
    p = st.build_parser()
    a = p.parse_args(['score', '--sets', 'S', '--runs', 'R', '--label', '2026-12-02-x', '--product-repo', 'P',
                      '--out', 'O'])
    assert (a.command, a.sets, a.runs, a.label, a.product_repo, a.out) == ('score', 'S', 'R', '2026-12-02-x', 'P', 'O')
    a = p.parse_args(['compare', 'A.json', 'B.json'])
    assert (a.command, a.a, a.b, a.package_change_tested) == ('compare', 'A.json', 'B.json', False)
    a = p.parse_args(['ci', '--fixtures', 'F', '--runs', 'R', '--baseline', 'B'])
    assert (a.fixtures, a.runs, a.baseline) == ('F', 'R', 'B')
    for bad in (['score', '--sets', 'S'], ['compare', 'A.json'], ['ci', '--runs', 'R'], [], ['nope']):
        with pytest.raises(SystemExit):
            p.parse_args(bad)


def test_parse_label():
    assert st.parse_label('2026-12-02-baseline-phase2d') == ('baseline-phase2d', '2026-12-02')
    assert st.parse_label('baseline', '2026-01-01') == ('baseline', '2026-01-01')
    with pytest.raises(ValueError):
        st.parse_label('Bad_Label')


def test_compare_cli_exit_code(tmp_path, capsys):
    sets, runs = make_run(tmp_path)
    res = st._clean_nan(st.score_run(sets, runs, '2026-12-02-model-a'))
    pa, pb = tmp_path / 'a.json', tmp_path / 'b.json'
    pa.write_text(json.dumps(res), encoding='utf-8')
    pb.write_text(json.dumps(dict(res, label='model-b')), encoding='utf-8')
    code = st.main(['compare', str(pa), str(pb)])
    out = capsys.readouterr().out
    if res['provenance']['matcher'] == st.MATCHER_FALLBACK:
        assert code == 1 and out.startswith('NOT COMPARABLE: ')
    else:
        assert code == 0

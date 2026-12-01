"""pytest for guitar_ear/eval_loss_breakdown.py and guitar_ear/eval_hosted.py (EVALUATION.md 7.1).

Without mir_eval installed, run with EVAL_ALLOW_FALLBACK_MATCHER=1 (same as test_eval_scoring.py).
The shard/merge test runs a fake CLI (this file, as a script) instead of node, in the exact
layout the hosted workflow uses, then scores and diagnoses the merged outputs.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

import eval_hosted as eh
import eval_loss_breakdown as lb
import score_transcription as st
from test_eval_scoring import make_run, note


# ---------------------------------------------------------------------------
# loss breakdown on one hand-made clip
# ---------------------------------------------------------------------------

def _strip(notes):
    return [dict(n, string=None, fret=None) for n in notes]


def staged_clip():
    ref = [note(0.5, 52, 6), note(1.0, 55, 3), note(1.5, 64, 1), note(2.0, 57, 5), note(2.5, 62, 2),
           note(3.0, 60, 2), note(3.0, 60, 3)]  # unison pair at 3.0 s (two strings)
    bp = _strip([ref[0], ref[1], ref[2], ref[3], ref[4], dict(ref[5]),
                 note(4.0, 70)])                          # 1 FP; ref[6] (unison) merged into one est
    bp[0] = dict(bp[0], midi=64)                          # ref[0] octave error -> missed, pitch_changed
    gate = [bp[1], bp[2], bp[4], bp[5]]                   # gate removes both FPs and ref[3] -> lost, removed
    dec = [dict(n, start=n['start'] + 0.1, end=n['end'] + 0.1) if n['start'] == 1.5 else n
           for n in gate]                                 # decoder moves ref[2] by 100 ms -> onset_moved
    dec.append(dict(bp[3]))                               # ... and brings ref[3] back -> regained
    final = [dict(n, string=3, fret=n['midi'] - 55) for n in dec if n['start'] != 2.5]  # solver drops ref[4]
    return ref, {'basic_pitch': bp, 'guitar_ear_gate': gate, 'decoder': dec, 'final': final}


def test_analyse_clip_counts_and_causes():
    ref, stages = staged_clip()
    row = lb.analyse_clip(ref, stages)
    assert row['n_ref'] == 7
    s = row['stages']
    assert (s['basic_pitch']['tp'], s['basic_pitch']['fp'], s['basic_pitch']['n_est']) == (5, 2, 7)
    assert row['missed_at_basic_pitch'] == {'count': 2, 'causes': {'merged': 1, 'onset_moved': 0,
                                                                   'pitch_changed': 1, 'removed': 0}}
    t = row['transitions']
    assert t['guitar_ear_gate']['lost'] == 1 and t['guitar_ear_gate']['causes']['removed'] == 1
    assert t['guitar_ear_gate']['regained'] == 0
    assert s['guitar_ear_gate']['fp'] == 0  # the octave error and the stray note are gone
    assert t['decoder']['lost'] == 1 and t['decoder']['causes']['onset_moved'] == 1
    assert t['decoder']['regained'] == 1
    assert t['final']['lost'] == 1 and t['final']['causes']['removed'] == 1
    # chain: 5 - 1 - 1 + 1 - 1 = 3 matched at final
    assert s['final']['tp'] == 3
    for stage in lb.NOTE_STAGES:  # identical to the scorer's TP
        assert s[stage]['tp'] == len(lb.stage_pairs(ref, stages[stage]))
        assert s[stage]['tp'] == st.score_note_stage(ref, stages[stage], with_tab=False)[0]['tp']


def test_classify_lost_boundaries():
    r = note(1.0, 60)
    assert lb.classify_lost(r, [note(1.05, 60)], {0}) == 'merged'
    assert lb.classify_lost(r, [note(1.05, 60)], set()) == 'removed'  # unmatched same-near cannot happen; never "merged"
    assert lb.classify_lost(r, [note(1.2, 60)], set()) == 'onset_moved'
    assert lb.classify_lost(r, [note(1.21, 60)], set()) == 'removed'
    assert lb.classify_lost(r, [note(0.97, 72)], set()) == 'pitch_changed'
    assert lb.classify_lost(r, [], set()) == 'removed'


# ---------------------------------------------------------------------------
# report from a scored synthetic run (make_run from test_eval_scoring)
# ---------------------------------------------------------------------------

def test_build_report_on_scored_run(tmp_path):
    sets, runs = make_run(tmp_path)
    res = st.score_run(sets, runs, '2026-12-02-baseline-phase2d-hosted')
    st.write_outputs(res, tmp_path / 'out')
    results = json.loads((tmp_path / 'out' / 'results.json').read_text(encoding='utf-8'))
    payload, text = lb.build_report(results, sets, runs)
    clean = payload['sets']['clean']
    assert clean['n_clips'] == 4 and clean['n_ref'] == 24
    assert clean['stages']['final']['tp'] == results['sets']['clean']['stages']['final']['n_ref'] - 3
    assert clean['stages']['basic_pitch']['fp'] == 4  # one extra estimate per clip
    assert all(e['chain_check'] for e in payload['sets'].values())
    rows = {(r['set'], r['stage']): r for r in payload['stage_table']}
    assert rows[('clean', 'solver_only')]['tab_f1'] == 1.0 and rows[('clean', 'solver_only')]['tab_f1_derived']
    assert rows[('clean', 'basic_pitch')]['tab_accuracy'] is None
    assert rows[('clean', 'final')]['recall'] == pytest.approx(21 / 24)
    worst = payload['worst_clips']['clean']
    assert [w['clip_id'] for w in worst][:1] == ['05_Test2-100-C_comp']  # drops 2 of 6 notes
    assert worst[0]['f1_final'] == pytest.approx(0.8)
    assert len(payload['worst_clips']) == 3
    for heading in ('## Per-stage table (pooled)', '## Lowest final F1', '## Where notes are lost',
                    '| clean | solver_only |', 'False positives'):
        assert heading in text
    assert lb.main(['--results', str(tmp_path / 'out' / 'results.json'), '--sets', str(sets),
                    '--runs', str(runs), '--out', str(tmp_path / 'out')]) == 0
    assert json.loads((tmp_path / 'out' / 'loss_breakdown.json').read_text(encoding='utf-8'))['label'] == \
        'baseline-phase2d-hosted'


def test_report_refuses_mismatched_tp(tmp_path):
    sets, runs = make_run(tmp_path)
    res = json.loads(st.results_text(st.score_run(sets, runs, '2026-12-02-x-phase2d')))
    res['clips'][0]['stages']['final']['tp'] += 1
    with pytest.raises(RuntimeError, match='TP'):
        lb.loss_breakdown(res, sets, runs)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def fake_sets(root: Path, n_stems: int = 6) -> Path:
    """Sets folder in build_eval_sets.py layout (WAVs are placeholders: the fake CLI never reads them)."""
    clips = []
    for set_id, suffix, ratio in (('clean', '', None), ('mix-m06', '__m06', -6.0), ('mix-m12', '__m12', -12.0)):
        for k in range(n_stems):
            clip_id = f'05_Style{k}-100-C_{"comp" if k % 2 else "solo"}{suffix}'
            notes = [note(0.5 + 0.6 * i, 50 + ((i + k) % 7), 4) for i in range(5)]
            ref = {'clip_id': clip_id, 'source': 'guitarset' if ratio is None else 'guitarset+babyslakh',
                   'ratio_db': ratio, 'sample_rate': 44100, 'duration': 10.0 + 7 * k, 'notes': notes, 'spec': 'eval-v1'}
            ref_bytes = json.dumps(ref).encode('utf-8')
            for sub, payload in (('refs', ref_bytes),
                                 ('notes_in', json.dumps({'notes': [{k2: n[k2] for k2 in ('start', 'end', 'midi')}
                                                                    for n in notes]}).encode('utf-8'))):
                p = root / set_id / sub / f'{clip_id}.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
            wav = root / set_id / 'wav' / f'{clip_id}.wav'
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b'RIFF-placeholder')
            clips.append({'set': set_id, 'clip_id': clip_id, 'wav': f'{set_id}/wav/{clip_id}.wav',
                          'wav_sha256': hashlib.sha256(wav.read_bytes()).hexdigest(),
                          'ref_sha256': hashlib.sha256(ref_bytes).hexdigest(), 'duration': ref['duration'],
                          'backing_track': None, 'backing_offset_s': None, 'truncated': False})
    order = {'clean': 0, 'mix-m06': 1, 'mix-m12': 2}
    clips.sort(key=lambda c: (order[c['set']], c['clip_id']))
    (root / 'manifest.json').write_text(json.dumps({'spec': 'eval-v1', 'split': 'test', 'clips': clips}, indent=2),
                                        encoding='utf-8')
    return root


def test_select_clips_and_subset(tmp_path):
    manifest = json.loads((fake_sets(tmp_path / 'sets') / 'manifest.json').read_text(encoding='utf-8'))
    full, subset = eh.select_clips(manifest, 'clean+mixed', '')
    assert len(full) == 18 and subset is False
    full6, subset6 = eh.select_clips(manifest, 'clean+mixed', '6')  # N == all stems -> not a subset
    assert subset6 is False and len(full6) == 18
    clean, subset = eh.select_clips(manifest, 'clean', None)
    assert len(clean) == 6 and subset is True and {c['set'] for c in clean} == {'clean'}
    two, _ = eh.select_clips(manifest, 'clean+mixed', 2)
    stems = sorted(c['clip_id'] for c in manifest['clips'] if c['set'] == 'clean')
    assert sorted(c['clip_id'] for c in two if c['set'] == 'clean') == [stems[0], stems[3]]  # spread, not first two
    assert sorted(c['clip_id'] for c in two if c['set'] == 'mix-m12') == [stems[0] + '__m12', stems[3] + '__m12']
    for bad in ('0', '7', 'x', '-1'):
        with pytest.raises(ValueError):
            eh.select_clips(manifest, 'clean', bad)
    with pytest.raises(ValueError):
        eh.select_clips(manifest, 'mixed', '')


def test_balance_shards_covers_every_clip_once():
    clips = [{'set': 'clean', 'clip_id': f'c{i:02d}', 'duration': float(d)}
             for i, d in enumerate([60, 55, 40, 33, 30, 28, 20, 15, 12, 10, 10, 9, 8])]
    shards = eh.balance_shards(clips, 6)
    assert len(shards) == 6
    ids = [c['clip_id'] for s in shards for c in s]
    assert sorted(ids) == sorted(c['clip_id'] for c in clips) and len(ids) == len(set(ids))
    loads = [sum(c['duration'] for c in s) for s in shards]
    assert max(loads) <= 60 + 1e-9  # the longest clip alone bounds the makespan here
    assert eh.balance_shards(clips, 6) == shards  # deterministic
    assert len(eh.balance_shards(clips[:2], 6)) == 2


def test_make_plan_scoring_manifest(tmp_path):
    sets = fake_sets(tmp_path / 'sets')
    full = eh.make_plan(sets / 'manifest.json', 'clean+mixed', '', tmp_path / 'plan_full')
    assert full['subset'] is False
    assert (tmp_path / 'plan_full' / 'scoring-manifest.json').read_bytes() == (sets / 'manifest.json').read_bytes()
    assert full['scoring_manifest_sha256'] == full['full_manifest_sha256']
    assert full['content_sha256_full'] == full['content_sha256_selected']
    sub = eh.make_plan(sets / 'manifest.json', 'clean', '3', tmp_path / 'plan_sub')
    assert sub['subset'] is True and sub['n_clips'] == 3 and len(sub['shards']) == 3
    scoring = json.loads((tmp_path / 'plan_sub' / 'scoring-manifest.json').read_text(encoding='utf-8'))
    assert scoring['hosted_subset_of'] == sub['full_manifest_sha256'] and len(scoring['clips']) == 3
    assert sub['scoring_manifest_sha256'] != sub['full_manifest_sha256']
    assert sub['content_sha256_full'] == full['content_sha256_full']


# ---------------------------------------------------------------------------
# shard -> artifact merge -> score -> diagnostics, with a fake CLI
# ---------------------------------------------------------------------------

FAIL_CLIP = '05_Style1-100-C_comp__m06'


def fake_cli(argv: list[str]) -> int:
    """Stands in for `node tools/transcribe.mjs`: perfect notes from the reference."""
    assert argv[0] == 'tools/transcribe.mjs'
    args = argv[1:]
    if args[0] == '--notes-in':
        notes_in, out = Path(args[1]), Path(args[2])
        ref = json.loads((notes_in.parent.parent / 'refs' / notes_in.name).read_text(encoding='utf-8'))
        notes = [{'start': n['start'], 'end': n['end'], 'midi': n['midi'],
                  'guitar': {'string': n['string'], 'fret': n['fret']}} for n in ref['notes']]
        out.write_text(json.dumps({'engine': 'notes-in-fretboard-solver', 'notes': notes}), encoding='utf-8')
        return 0
    wav, out = Path(args[0]), Path(args[1])
    assert args[2:] == ['--instrument', 'guitar', '--dump-stages']
    ref = json.loads((wav.parent.parent / 'refs' / (wav.stem + '.json')).read_text(encoding='utf-8'))
    est = ref['notes']
    stages = {'basic_pitch': _strip(est) + [note(9.0, 80)], 'guitar_ear_gate': _strip(est),
              'decoder': _strip(est[:-1]), 'final': est[:-1]}
    out.write_text(json.dumps({'engine': 'fake', 'notes': est[:-1],
                               'summary': {'guitarEar': {'available': True, 'model': 'guitar-ear-v0.2d'}}}),
                   encoding='utf-8')
    if wav.stem == FAIL_CLIP:
        print('simulated crash after writing the result', file=sys.stderr)
        return 1
    out.with_name(wav.stem + '.stages.json').write_text(json.dumps(stages), encoding='utf-8')
    return 0


def test_shard_merge_score_simulation(tmp_path):
    sets = fake_sets(tmp_path / 'sets')
    plan_dir = tmp_path / 'plan'
    plan = eh.make_plan(sets / 'manifest.json', 'clean+mixed', '', plan_dir, max_shards=3)
    assert len(plan['shards']) == 3
    ext = tmp_path / 'product' / 'extension'
    ext.mkdir(parents=True)
    node = [sys.executable, str(Path(__file__).resolve())]
    # each shard writes into its own folder, as on separate runners
    for entry in plan['shards']:
        o = tmp_path / f"shard{entry['index']}"
        status = eh.run_shard(plan, entry['index'], sets, o / 'runs', o / 'hosted', ext, node=node, timeout=60)
        assert status['planned_clips'] == len(entry['clips'])
    # actions/download-artifact merge-multiple: one tree; no file may come from two shards
    merged = tmp_path / 'merged'
    seen: dict[str, int] = {}
    for entry in plan['shards']:
        src = tmp_path / f"shard{entry['index']}"
        for f in src.rglob('*'):
            if f.is_file():
                rel = f.relative_to(src).as_posix()
                assert rel not in seen, f'{rel} written by shards {seen[rel]} and {entry["index"]}'
                seen[rel] = entry['index']
        shutil.copytree(src, merged, dirs_exist_ok=True)
    assert not [p for p in merged.rglob('*') if p.suffix not in ('.json', '.log', '') and p.is_file()]
    # the failed clip's partial output was deleted, so the scorer will list it as invalid
    assert not (merged / 'runs' / 'mix-m06' / 'pipeline' / f'{FAIL_CLIP}.json').exists()
    assert len(list((merged / 'runs' / 'clean' / 'solver').glob('*.json'))) == 6

    score_sets = tmp_path / 'score-sets'
    shutil.copytree(sets, score_sets, ignore=shutil.ignore_patterns('wav'))  # the sets-json artifact: no audio
    hosted, problems = eh.merge(plan, plan_dir, score_sets, merged / 'runs', merged / 'hosted',
                                extra={'inputs': {'sets': 'clean+mixed'}})
    assert problems == []
    assert hosted['inputs'] == {'sets': 'clean+mixed'}
    fails = [f for s in hosted['shards'] for f in s['failures']]
    assert [(f['set'], f['clip_id'], f['exit']) for f in fails] == [('mix-m06', FAIL_CLIP, 1)]
    wall = (merged / 'runs' / 'wall.txt').read_text(encoding='utf-8')
    assert wall.startswith('wall_seconds=')

    res = st.score_run(score_sets, merged / 'runs', '2026-12-02-baseline-phase2d-hosted')
    assert res['invalid'] == [{'set': 'mix-m06', 'clip_id': FAIL_CLIP, 'reason': 'output_missing'}]
    assert res['valid'] is False
    assert res['provenance']['set_manifest_sha256']['clean'] == plan['full_manifest_sha256']
    assert res['sets']['clean']['n_clips'] == 6 and res['sets']['mix-m06']['n_clips'] == 5
    final = res['sets']['clean']['stages']['final']
    assert final['precision']['pooled'] == 1.0 and final['recall']['pooled'] == pytest.approx(0.8)
    assert res['sets']['clean']['stages']['solver_only']['tab_accuracy']['pooled'] == 1.0
    payload, text = lb.build_report(json.loads(st.results_text(res)), score_sets, merged / 'runs')
    clean = payload['sets']['clean']
    assert clean['transitions']['decoder']['lost'] == 6 and clean['transitions']['decoder']['causes']['removed'] == 6
    assert clean['stages']['basic_pitch']['fp'] == 6 and clean['stages']['final']['fp'] == 0
    assert 'mix-m06/' + FAIL_CLIP in text  # invalid clip named in the report


def test_merge_reports_missing_shard_and_env_mismatch(tmp_path):
    sets = fake_sets(tmp_path / 'sets', n_stems=2)
    plan = eh.make_plan(sets / 'manifest.json', 'clean', '', tmp_path / 'plan', max_shards=2)
    hosted_dir = tmp_path / 'hosted'
    env = {'product_commit': 'a' * 40, 'node': 'v22.1.0', 'npm_packages': {}, 'tfjs': '4.0.0',
           'guitar_ear_onnx_sha256': 'x', 'manifest_sha256': plan['full_manifest_sha256'], 'python': '3.11.9'}
    eh.write_json(hosted_dir / 'shard-0.json', {'shard': 0, 'planned_clips': 1, 'audio_seconds': 1, 'elapsed_seconds': 1,
                                                'cli_seconds': 1, 'failures': [], 'runs': [], 'environment': env})
    _, problems = eh.merge(plan, tmp_path / 'plan', sets, tmp_path / 'runs', hosted_dir)
    assert any('shard 1: status file missing' in p for p in problems)
    eh.write_json(hosted_dir / 'shard-1.json', {'shard': 1, 'planned_clips': 1, 'audio_seconds': 1, 'elapsed_seconds': 1,
                                                'cli_seconds': 1, 'failures': [], 'runs': [],
                                                'environment': dict(env, node='v22.2.0')})
    _, problems = eh.merge(plan, tmp_path / 'plan', sets, tmp_path / 'runs', hosted_dir)
    assert len(problems) == 1 and problems[0].startswith('node differs')
    # subset: the scoring manifest is installed, the full one kept beside it
    assert (sets / 'manifest.full.json').is_file()
    assert st.sha256_file(sets / 'manifest.json') == plan['scoring_manifest_sha256']


def test_find_version_in_npm_tree():
    tree = {'dependencies': {'@spotify/basic-pitch': {'version': '1.0.1', 'dependencies': {
        '@tensorflow/tfjs': {'version': '4.22.0'}}}}}
    assert eh._find_version(tree, '@tensorflow/tfjs') == '4.22.0'
    assert eh._find_version({}, '@tensorflow/tfjs') is None


if __name__ == '__main__':  # fake CLI entry point for test_shard_merge_score_simulation
    sys.exit(fake_cli(sys.argv[1:]))

"""pytest for guitar_ear/build_eval_sets.py and the held-out guard (docs/EVALUATION.md 1, 2, 6)."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import build_eval_sets as bes
from prepare_phase2c_mixes import stable_int
from prepare_phase2d_babyslakh import rms

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# mini JAMS
# ---------------------------------------------------------------------------

def obs(time, duration, value):
    return {'time': time, 'duration': duration, 'value': value, 'confidence': None}


def mini_jams(per_source: dict[int, list[dict]] | None = None, sources=(0, 1, 2, 3, 4, 5)) -> dict:
    per_source = per_source or {}
    anns = [{'namespace': 'pitch_contour', 'annotation_metadata': {'data_source': '0'}, 'data': []}]
    for s in sources:
        anns.append({'namespace': 'note_midi', 'annotation_metadata': {'data_source': str(s)},
                     'data': per_source.get(s, [])})
    return {'file_metadata': {'duration': 30.0}, 'annotations': anns}


def test_jams_string_mapping_data_source_5_is_string_1():
    jam = mini_jams({5: [obs(1.0, 0.5, 64.2)], 0: [obs(2.0, 0.5, 39.6)]})
    notes, stats = bes.reference_notes_from_jams(jam)
    notes, _ = bes.finalize_notes(notes)
    assert notes == [
        {'start': 1.0, 'end': 1.5, 'midi': 64, 'string': 1, 'fret': 0},
        {'start': 2.0, 'end': 2.5, 'midi': 40, 'string': 6, 'fret': 0},
    ]
    assert stats['tab_invalid'] == 0


def test_reference_rules_rounding_duplicates_overlaps_unisons_fret_range(tmp_path):
    jam = mini_jams({
        # s=1 (A, open 45) -> string 5
        1: [obs(0.1000004, 0.3, 50.0),        # fret 5
            obs(0.1004, 0.5, 50.4),           # duplicate (<1 ms, same midi), longer -> kept
            obs(0.3, 0.2, 52.5),              # floor(53.0) = 53 -> fret 8; overlaps previous -> truncate
            obs(5.0, 0.0, 44.0)],             # below open -> fret -1 -> tab_invalid; zero length -> +1 ms
        # s=2 (D, open 50) -> string 4: unison with the s=1 note at 0.1 (dt 30 ms)
        2: [obs(0.13, 0.4, 49.5)],            # floor(50.0) = 50 -> fret 0
        # s=5 (e, open 64): fret 25 -> invalid
        5: [obs(1.0, 0.2, 89.0), obs(1.2, 0.1, 64.49)],
    })
    raw, stats = bes.reference_notes_from_jams(jam)
    notes, truncated = bes.finalize_notes(raw)
    assert truncated is False
    assert stats == {'notes': 6, 'tab_invalid': 2, 'overlap_truncated': 1, 'duplicates_dropped': 1, 'unison_pairs': 1}
    assert notes == [
        {'start': 0.1004, 'end': 0.3, 'midi': 50, 'string': 5, 'fret': 5},
        {'start': 0.13, 'end': 0.53, 'midi': 50, 'string': 4, 'fret': 0},
        {'start': 0.3, 'end': 0.5, 'midi': 53, 'string': 5, 'fret': 8},
        {'start': 1.0, 'end': 1.2, 'midi': 89, 'string': None, 'fret': None},
        {'start': 1.2, 'end': 1.3, 'midi': 64, 'string': 1, 'fret': 0},
        {'start': 5.0, 'end': 5.001, 'midi': 44, 'string': None, 'fret': None},
    ]
    # file round trip through plain json (no jams package)
    path = tmp_path / '05_X.jams'
    path.write_text(json.dumps(jam), encoding='utf-8')
    assert bes.reference_notes_from_jams(bes.load_jams_json(path))[1] == stats


def test_duplicate_keeps_longer_when_first_is_longer_and_different_midi_is_not_duplicate():
    jam = mini_jams({3: [obs(1.0, 0.8, 60.0), obs(1.0005, 0.2, 60.0), obs(1.0005, 0.2, 61.0)]})
    raw, stats = bes.reference_notes_from_jams(jam)
    assert stats['duplicates_dropped'] == 1
    assert sorted((n['midi'], round(n['end'] - n['start'], 4)) for n in raw) == [(60, 0.001), (61, 0.2)]
    assert stats['overlap_truncated'] == 1


def test_cap_at_90_seconds():
    raw = [{'start': 89.5, 'end': 91.0, 'midi': 60, 'string': 2, 'fret': 1},
           {'start': 90.0, 'end': 90.5, 'midi': 62, 'string': 2, 'fret': 3},
           {'start': 1.23456789, 'end': 2.0, 'midi': 55, 'string': 3, 'fret': 0}]
    notes, truncated = bes.finalize_notes(raw)
    assert truncated is True
    assert notes == [{'start': 1.234568, 'end': 2.0, 'midi': 55, 'string': 3, 'fret': 0},
                     {'start': 89.5, 'end': 90.0, 'midi': 60, 'string': 2, 'fret': 1}]
    audio, cut = bes.cap_audio(np.zeros(int(90.5 * 44100), dtype=np.float32))
    assert cut and audio.size == 90 * 44100
    assert bes.cap_audio(np.zeros(100, dtype=np.float32))[1] is False


def test_sort_order_start_midi_string():
    raw = [{'start': 1.0, 'end': 1.5, 'midi': 60, 'string': 3, 'fret': 5},
           {'start': 1.0, 'end': 1.5, 'midi': 60, 'string': 2, 'fret': 1},
           {'start': 1.0, 'end': 1.5, 'midi': 55, 'string': None, 'fret': None}]
    notes, _ = bes.finalize_notes(raw)
    assert [(n['midi'], n['string']) for n in notes] == [(55, None), (60, 2), (60, 3)]


def test_jams_structure_checks():
    with pytest.raises(ValueError, match='6 note_midi'):
        bes.note_midi_annotations(mini_jams(sources=(0, 1, 2, 3, 4)))
    with pytest.raises(ValueError, match='data_source'):
        bes.note_midi_annotations(mini_jams(sources=(0, 1, 2, 3, 4, 4)))
    column = mini_jams()
    column['annotations'][1]['data'] = {'time': [1.0], 'duration': [0.5], 'value': [40.0], 'confidence': [None]}
    assert bes.reference_notes_from_jams(column)[0][0]['string'] == 6


def test_data_source_ordering_self_check():
    good = bes.note_midi_annotations(mini_jams({0: [obs(1, 0.1, 41.0)], 5: [obs(2, 0.1, 70.0)],
                                                1: [obs(3, 0.1, 47.0)]}))
    check = bes.check_data_source_ordering([good])
    assert check['in_range_assumed'] == 1.0
    reversed_ = bes.note_midi_annotations(mini_jams({5: [obs(1, 0.1, 41.0)], 0: [obs(2, 0.1, 70.0)],
                                                     4: [obs(3, 0.1, 47.0)]}))
    with pytest.raises(RuntimeError, match='ordering self-check'):
        bes.check_data_source_ordering([reversed_])


def test_notes_in_payload_strips_tab():
    notes = [{'start': 1.0, 'end': 1.5, 'midi': 60, 'string': 2, 'fret': 1}]
    assert bes.notes_in_payload(notes) == {'notes': [{'start': 1.0, 'end': 1.5, 'midi': 60}]}


# ---------------------------------------------------------------------------
# set builder maths on synthetic arrays (1.4)
# ---------------------------------------------------------------------------

def test_offset_candidates_and_dedup():
    assert bes.offset_candidates(1500, 0) == [round(j * 100) for j in range(16)]
    assert bes.offset_candidates(1000, 1000) == [0]
    assert bes.offset_candidates(1003, 1000) == [0, 1, 2, 3]
    c = bes.offset_candidates(10_000, 1_000)
    assert c[0] == 0 and c[-1] == 9_000 and len(c) == 16


def test_tile_short_backing():
    b = np.arange(3, dtype=np.float32)
    t = bes.tile_to_length(b, 7)
    assert t.size == 9 and np.array_equal(t, np.tile(b, 3))
    assert bes.tile_to_length(b, 3) is b


def test_choose_offset_skips_quiet_blocks_and_uses_stable_int():
    sr = 1000  # small rate keeps arrays short; block = 2 s = 2000 samples
    L = 4000
    backing = np.full(20_000, 0.1, dtype=np.float32)
    backing[0:3000] = 0.0  # quiet start: candidates overlapping it are invalid
    tiled, off = bes.choose_backing_offset(backing, L, 'clipA', 'Track00018', sample_rate=sr)
    cands = bes.offset_candidates(20_000, L)
    valid = [c for c in cands if all(rms(backing[c + i * 2000:c + (i + 1) * 2000]) >= 1e-3 for i in range(2))]
    assert 0 not in valid and off in valid
    assert off == valid[stable_int(f'eval-v1:20261129:clipA:Track00018') % len(valid)]
    assert bes.choose_backing_offset(backing, L, 'clipA', 'Track00018', sample_rate=sr)[1] == off
    # a quiet trailing partial block is ignored: 5000 samples = 2 full blocks + 1000 ignored
    window = np.full(5000, 0.1, dtype=np.float32)
    window[4000:] = 0.0
    assert bes.min_block_rms(window, 2000) >= 1e-3
    window[3000:4000] = 0.0  # inside the 2nd full block -> still >= 1e-3 (half loud)
    assert bes.min_block_rms(window, 2000) == pytest.approx(rms(window[2000:4000]))
    assert bes.min_block_rms(np.zeros(1999, dtype=np.float32), 2000) == math.inf


def test_choose_offset_none_valid_picks_highest_min_block_rms():
    sr = 1000
    backing = np.zeros(16_000, dtype=np.float32)
    backing[8000:12000] = 1e-4  # everything below 1e-3; loudest window starts at 8000
    _, off = bes.choose_backing_offset(backing, 4000, 'c', 't', sample_rate=sr)
    assert off == 8000


def test_choose_offset_tiles_short_backing():
    sr = 1000
    backing = (0.2 * np.sin(np.arange(3000))).astype(np.float32)
    tiled, off = bes.choose_backing_offset(backing, 7000, 'c', 't', sample_rate=sr)
    assert tiled.size == 9000 and 0 <= off <= 2000


def test_assign_backing_modulo_on_sorted_ids():
    ids = ['05_c', '05_a', '05_d', '05_b']
    got = bes.assign_backing(ids, ['T18', 'T19', 'T20'])
    assert got == {'05_a': 'T18', '05_b': 'T19', '05_c': 'T20', '05_d': 'T18'}


@pytest.mark.parametrize('ratio_db', [-6.0, -12.0])
def test_mix_ratio(ratio_db):
    rng = np.random.default_rng(0)
    guitar = (0.01 * rng.standard_normal(44100)).astype(np.float32)
    backing = (0.02 * rng.standard_normal(60000)).astype(np.float32)
    mixed = bes.build_mix(guitar, backing, 1000, ratio_db)
    crop = backing[1000:1000 + guitar.size]
    # no peak limit at this level: mixed = g*k + crop
    k = rms(crop) * 10 ** (ratio_db / 20) / rms(guitar)
    assert np.max(np.abs(mixed)) <= 0.98
    np.testing.assert_allclose(mixed, guitar * k + crop, rtol=1e-5, atol=1e-6)
    assert 20 * math.log10(rms(guitar * k) / rms(crop)) == pytest.approx(ratio_db, abs=1e-6)
    loud = bes.build_mix(guitar * 50, backing * 50, 0, ratio_db)
    assert np.max(np.abs(loud)) == pytest.approx(0.98, abs=1e-6)


def test_resample_16k_to_44k1_length():
    y = bes.resample_16k_to_44k1(np.zeros(16000, dtype=np.float32))
    assert y.dtype == np.float32 and y.size == 44100


def test_ci_excerpt():
    notes = [{'start': 2.0, 'end': 2.5, 'midi': 60, 'string': 2, 'fret': 1},
             {'start': 11.0, 'end': 13.0, 'midi': 62, 'string': 2, 'fret': 3},
             {'start': 11.5, 'end': 12.0, 'midi': 64, 'string': 1, 'fret': 0}]
    t0 = bes.excerpt_window(notes)
    assert t0 == 1.5
    ex = bes.excerpt_notes(notes, t0)
    assert [(n['start'], n['end']) for n in ex] == [(0.5, 1.0), (9.5, 10.0)]
    assert bes.excerpt_window([{'start': 0.2, 'end': 1, 'midi': 60}]) == 0.0
    audio = np.arange(44100 * 20, dtype=np.float32)
    cut = bes.excerpt_audio(audio, t0)
    assert cut.size == 441000 and cut[0] == round(1.5 * 44100)


# ---------------------------------------------------------------------------
# end-to-end set build with injected audio (no ffmpeg, no real data)
# ---------------------------------------------------------------------------

def _fake_guitarset(root: Path, player: str = '05', n: int = 60) -> None:
    ann = root / 'annotation'
    mic = root / 'audio_mono-mic'
    ann.mkdir(parents=True)
    mic.mkdir(parents=True)
    for k in range(n):
        stem = f'{player}_Style{k:02d}-100-C_{"comp" if k % 2 else "solo"}'
        notes = {s: [obs(0.2 + 0.3 * i + 0.01 * s, 0.25, 40 + 5 * s + (i % 5)) for i in range(4)] for s in range(6)}
        (ann / f'{stem}.jams').write_text(json.dumps(mini_jams(notes)), encoding='utf-8')
        (mic / f'{stem}_mic.wav').write_bytes(b'')
    # another player is ignored
    (ann / '00_Other-100-C_comp.jams').write_text(json.dumps(mini_jams()), encoding='utf-8')


def _fake_babyslakh(root: Path) -> None:
    for i in range(1, 21):
        track = root / 'babyslakh_16k' / f'Track{i:05d}'
        (track / 'stems').mkdir(parents=True)
        (track / 'metadata.yaml').write_text('stems:\n  S00:\n    inst_class: Piano\n', encoding='utf-8')


def _decode(path: Path) -> np.ndarray:
    seed = stable_int(path.name) % 1000
    t = np.arange(int(3.3 * 44100)) / 44100
    return (0.1 * np.sin(2 * np.pi * (200 + seed) * t)).astype(np.float32)


def _backing(track: Path) -> np.ndarray:
    rng = np.random.default_rng(int(track.name[-2:]))
    return (0.05 * rng.standard_normal(int(5.0 * 44100))).astype(np.float32)


def test_build_sets_end_to_end_deterministic(tmp_path):
    _fake_guitarset(tmp_path / 'gs')
    _fake_babyslakh(tmp_path / 'bs')
    m1 = bes.build_sets('test', tmp_path / 'gs', tmp_path / 'bs', tmp_path / 'out1', decode=_decode, load_backing=_backing)
    m2 = bes.build_sets('test', tmp_path / 'gs', tmp_path / 'bs', tmp_path / 'out2', decode=_decode, load_backing=_backing)
    assert m1['clips'] == m2['clips']
    assert len(m1['clips']) == 180 and m1['spec'] == 'eval-v1' and m1['split'] == 'test'
    assert [c['set'] for c in m1['clips']] == ['clean'] * 60 + ['mix-m06'] * 60 + ['mix-m12'] * 60
    pool = {c['backing_track'] for c in m1['clips'] if c['set'] != 'clean'}
    assert pool == {'Track00018', 'Track00019', 'Track00020'}
    first = [c for c in m1['clips'] if c['set'] == 'mix-m06']
    assert [c['backing_track'] for c in first[:4]] == ['Track00018', 'Track00019', 'Track00020', 'Track00018']
    m06 = {c['clip_id'][:-5]: c['backing_offset_s'] for c in m1['clips'] if c['set'] == 'mix-m06'}
    m12 = {c['clip_id'][:-5]: c['backing_offset_s'] for c in m1['clips'] if c['set'] == 'mix-m12'}
    assert m06 == m12  # same offset for every ratio
    out = tmp_path / 'out1'
    stem = m1['clips'][0]['clip_id']
    ref = json.loads((out / 'clean' / 'refs' / f'{stem}.json').read_text(encoding='utf-8'))
    mix = json.loads((out / 'mix-m12' / 'refs' / f'{stem}__m12.json').read_text(encoding='utf-8'))
    assert ref['source'] == 'guitarset' and ref['ratio_db'] is None and ref['sample_rate'] == 44100
    assert mix['source'] == 'guitarset+babyslakh' and mix['ratio_db'] == -12.0 and mix['notes'] == ref['notes']
    assert mix['backing']['track'] == 'Track00018' and ref['duration'] == round(int(3.3 * 44100) / 44100, 6)
    assert len(ref['notes']) == 24 and all(n['string'] in range(1, 7) for n in ref['notes'])
    notes_in = json.loads((out / 'mix-m06' / 'notes_in' / f'{stem}__m06.json').read_text(encoding='utf-8'))
    assert set(notes_in['notes'][0]) == {'start', 'end', 'midi'}
    wav = out / 'clean' / 'wav' / f'{stem}.wav'
    assert bes.sha256_file(wav) == m1['clips'][0]['wav_sha256']
    assert bes.sha256_file(out / 'clean' / 'refs' / f'{stem}.json') == m1['clips'][0]['ref_sha256']
    import wave
    with wave.open(str(out / 'mix-m06' / 'wav' / f'{stem}__m06.wav'), 'rb') as h:
        assert (h.getnchannels(), h.getsampwidth(), h.getframerate()) == (1, 2, 44100)
    assert b'\r\n' not in (out / 'manifest.json').read_bytes()


def test_build_sets_requires_exact_counts(tmp_path):
    _fake_guitarset(tmp_path / 'gs', n=59)
    _fake_babyslakh(tmp_path / 'bs')
    with pytest.raises(RuntimeError, match='exactly 60'):
        bes.build_sets('test', tmp_path / 'gs', tmp_path / 'bs', tmp_path / 'o', decode=_decode, load_backing=_backing)
    gs2 = tmp_path / 'gs2'
    _fake_guitarset(gs2)
    bs2 = tmp_path / 'bs2'
    _fake_babyslakh(bs2)
    import shutil
    shutil.rmtree(bs2 / 'babyslakh_16k' / 'Track00020')
    with pytest.raises(RuntimeError, match='20 BabySlakh'):
        bes.build_sets('test', gs2, bs2, tmp_path / 'o2', decode=_decode, load_backing=_backing)


def test_build_ci(tmp_path):
    root = tmp_path / 'gs'
    (root / 'annotation').mkdir(parents=True)
    (root / 'mic').mkdir()
    for _, stem in bes.CI_CLIPS:
        notes = {0: [obs(2.0, 0.5, 40.0), obs(12.0, 0.5, 42.0)], 3: [obs(11.9, 0.5, 55.0)]}
        (root / 'annotation' / f'{stem}.jams').write_text(json.dumps(mini_jams(notes)), encoding='utf-8')
        (root / 'mic' / f'{stem}_mic.wav').write_bytes(b'')
    long = lambda p: (0.1 * np.sin(np.arange(20 * 44100) / 10)).astype(np.float32)  # noqa: E731
    rows = bes.build_ci(root, tmp_path / 'ci', decode=long)
    assert [r['clip_id'] for r in rows] == ['ci-rock-solo', 'ci-funk-comp', 'ci-jazz-comp']
    ref = json.loads((tmp_path / 'ci' / 'ci-rock-solo.ref.json').read_text(encoding='utf-8'))
    assert ref['duration'] == 10.0 and ref['excerpt_start_s'] == 1.5
    assert [(n['start'], n['midi']) for n in ref['notes']] == [(0.5, 40)]
    assert (tmp_path / 'ci' / 'ci-rock-solo.notes_in.json').exists()
    assert (tmp_path / 'ci' / 'ATTRIBUTION.md').read_text(encoding='utf-8').startswith('Audio excerpts and annotations')
    (root / 'annotation' / f'{bes.CI_CLIPS[0][1]}.jams').unlink()
    with pytest.raises(RuntimeError, match='CI source tracks missing'):
        bes.build_ci(root, tmp_path / 'ci2', decode=long)


def test_builder_cli_parsing():
    a = bes.parse_args(['--split', 'test', '--guitarset', 'G', '--babyslakh', 'B', '--out', 'O'])
    assert (a.split, a.ci, a.guitarset, a.babyslakh, a.out) == ('test', False, 'G', 'B', 'O')
    a = bes.parse_args(['--ci', '--guitarset', 'G', '--out', 'O'])
    assert a.ci and a.split is None
    for bad in (['--split', 'test', '--guitarset', 'G', '--out', 'O'],
                ['--split', 'train', '--guitarset', 'G', '--babyslakh', 'B', '--out', 'O'],
                ['--ci', '--split', 'val', '--guitarset', 'G', '--out', 'O'],
                ['--guitarset', 'G', '--out', 'O']):
        with pytest.raises(SystemExit):
            bes.parse_args(bad)


# ---------------------------------------------------------------------------
# held-out guard (1.3)
# ---------------------------------------------------------------------------

def _load_data_module():
    if importlib.util.find_spec('torch') is None:  # stub torch so data.py imports without it
        torch = types.ModuleType('torch')
        torch.utils = types.ModuleType('torch.utils')
        torch.utils.data = types.ModuleType('torch.utils.data')
        torch.utils.data.Dataset = object
        torch.Tensor = object
        sys.modules.setdefault('torch', torch)
        sys.modules.setdefault('torch.utils', torch.utils)
        sys.modules.setdefault('torch.utils.data', torch.utils.data)
    spec = importlib.util.spec_from_file_location('guitar_ear_data_under_test', HERE / 'data.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_load_manifest_held_out_guard(tmp_path):
    data = _load_data_module()
    manifest = tmp_path / 'm.jsonl'
    rows = [{'audio': f'{s}.wav', 'split': s, 'snr_db': 3} for s in ('train', 'val', 'test', 'test')]
    manifest.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    assert [i.audio for i in data.load_manifest(manifest, 'train')] == ['train.wav']
    assert len(data.load_manifest(manifest, 'val')) == 1
    with pytest.raises(ValueError, match='held out'):
        data.load_manifest(manifest, 'test')
    with pytest.raises(ValueError):
        data.load_manifest(manifest, 'test', allow_test=False)
    assert len(data.load_manifest(manifest, 'test', allow_test=True)) == 2


def test_only_evaluation_scripts_pass_allow_test():
    users = sorted(p.name for p in HERE.glob('*.py')
                   if 'allow_test=True' in p.read_text(encoding='utf-8')
                   and not p.name.startswith('test_') and p.name != 'data.py')
    assert users == ['evaluate.py', 'evaluate_phase2_presence.py']
    for trainer in ('train.py', 'train_phase2.py', 'training_memory_smoke.py'):
        assert 'allow_test' not in (HERE / trainer).read_text(encoding='utf-8')

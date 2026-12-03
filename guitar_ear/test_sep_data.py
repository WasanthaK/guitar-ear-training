"""Tests for the separator P0 data prep (download_slakh.py, download_guitar_techs.py, prepare_sep_cache.py).

Synthetic, tiny fixtures only: a fake Slakh tar.gz with metadata.yaml + short WAV stems, fake
GuitarSet / Guitar-TECHS / NSynth / BabySlakh folders. Needs numpy, scipy, pytest and either
soundfile or ffmpeg (for FLAC). No network.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.error
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import download_slakh as dl  # noqa: E402
import prepare_sep_cache as psc  # noqa: E402

pytestmark = pytest.mark.skipif(psc._sf is None and shutil.which('ffmpeg') is None,
                                reason='needs soundfile or ffmpeg for FLAC')


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def wav_bytes(x: np.ndarray, sr: int, channels: int = 1) -> bytes:
    pcm = np.round(np.clip(x, -1, 1) * 32767).astype('<i2')
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def tone(freq: float, seconds: float, sr: int, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(round(seconds * sr))) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def metadata_yaml(uuid: str, stems: dict[str, dict]) -> str:
    lines = [f'UUID: {uuid}', 'audio_dir: stems', 'midi_dir: MIDI', 'normalized: true', 'overall_gain: 0.5',
             'stems:']
    for sid, info in stems.items():
        lines.append(f'  {sid}:')
        for k, v in info.items():
            if isinstance(v, bool):
                v = 'true' if v else 'false'
            lines.append(f'    {k}: {v}')
    lines.append('target_peak: -1.0')
    return '\n'.join(lines) + '\n'


STD_STEMS = {
    'S00': {'audio_rendered': True, 'inst_class': 'Guitar', 'is_drum': False, 'program_num': 26,
            'midi_program_name': 'Electric Guitar (jazz)', 'plugin_name': 'x.nkm'},
    'S01': {'audio_rendered': True, 'inst_class': 'Piano', 'is_drum': False, 'program_num': 0},
    'S02': {'audio_rendered': True, 'inst_class': 'Bass', 'is_drum': False, 'program_num': 33},
    'S03': {'audio_rendered': True, 'inst_class': 'Drums', 'is_drum': True, 'program_num': 0},
    'S04': {'audio_rendered': True, 'inst_class': 'Synth Lead', 'is_drum': False, 'program_num': 81},
    'S05': {'audio_rendered': True, 'inst_class': 'Strings (continued)', 'is_drum': False, 'program_num': 48},
    'S06': {'audio_rendered': False, 'inst_class': 'Brass', 'is_drum': False, 'program_num': 56},
    'S07': {'audio_rendered': True, 'inst_class': 'Guitar', 'is_drum': False, 'program_num': 30},
}
STEM_FREQ = {'S00': 330.0, 'S01': 440.0, 'S02': 110.0, 'S03': 1000.0, 'S04': 880.0, 'S05': 660.0, 'S07': 990.0}
SR_SRC = 44100
SECONDS = 2.5


def add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def add_track(tf: tarfile.TarFile, split_dir: str, track: str, uuid: str, stems=STD_STEMS, mix: bool = True) -> None:
    base = f'slakh2100_flac_redux/{split_dir}/{track}'
    d = tarfile.TarInfo(base)
    d.type = tarfile.DIRTYPE
    tf.addfile(d)
    # stems before metadata, like a directory walk might produce
    for sid, info in stems.items():
        if info.get('audio_rendered') is False:
            continue
        add_bytes(tf, f'{base}/stems/{sid}.wav', wav_bytes(tone(STEM_FREQ.get(sid, 500.0), SECONDS, SR_SRC), SR_SRC))
    add_bytes(tf, f'{base}/MIDI/S00.mid', b'MThd')
    if mix:
        add_bytes(tf, f'{base}/mix.wav', wav_bytes(tone(100.0, SECONDS, SR_SRC), SR_SRC))
    add_bytes(tf, f'{base}/metadata.yaml', metadata_yaml(uuid, stems).encode('utf-8'))


def make_slakh_tar(path: Path, extra: list[tuple[str, str, str]] | None = None) -> Path:
    tracks = [
        ('train', 'Track00001', 'uuid-a'),
        ('train', 'Track00018', 'uuid-eval18'),     # eval backing: must be excluded
        ('validation', 'Track00002', 'uuid-b'),
        ('test', 'Track00019', 'uuid-eval19'),      # eval backing: must be excluded
        ('omitted', 'Track00003', 'uuid-a'),        # duplicate MIDI, omitted/: never used
        ('train', 'Track00004', 'uuid-b'),          # same Lakh UUID as validation Track00002 -> dropped
    ] + (extra or [])
    with tarfile.open(path, 'w:gz') as tf:
        for split_dir, track, uuid in tracks:
            add_track(tf, split_dir, track, uuid)
    return path


def read_flac(path: Path) -> np.ndarray:
    x, sr = psc.decode_audio(path)
    assert sr == psc.SR_OUT
    return x


def run_main(args: list[str]) -> int:
    return psc.main(args + ['--min-free-gb', '0', '--workers', '1'])


# ---------------------------------------------------------------------------
# Grouping and metadata
# ---------------------------------------------------------------------------

def test_stem_grouping_by_class_program_and_drum_flag():
    groups, not_rendered, mismatch = psc.group_stems(STD_STEMS)
    assert groups['guitar'] == ['S00', 'S07']
    assert groups['keys'] == ['S01']
    assert groups['bass'] == ['S02']
    assert groups['drums'] == ['S03']
    assert groups['synth_lead'] == ['S04']
    assert groups['other'] == ['S05']
    assert not_rendered == ['S06']
    assert mismatch == []
    # class wins; program only as fallback; drum flag wins over everything
    assert psc.stem_group({'inst_class': 'Chromatic Percussion', 'program_num': 9}) == 'keys'
    assert psc.stem_group({'inst_class': 'Organ', 'program_num': 19}) == 'keys'
    assert psc.stem_group({'inst_class': 'Synth Pad', 'program_num': 89}) == 'other'
    assert psc.stem_group({'inst_class': '', 'program_num': 27}) == 'guitar'
    assert psc.stem_group({'program_num': 24}) == 'guitar' and psc.stem_group({'program_num': 31}) == 'guitar'
    assert psc.stem_group({'program_num': 23}) == 'keys' and psc.stem_group({'program_num': 32}) == 'bass'
    assert psc.stem_group({'program_num': 80}) == 'synth_lead' and psc.stem_group({'program_num': 88}) == 'other'
    assert psc.stem_group({'inst_class': 'Guitar', 'is_drum': True, 'program_num': 25}) == 'drums'
    _, _, mm = psc.group_stems({'S00': {'inst_class': 'Guitar', 'program_num': 0}})
    assert mm == ['S00']


def test_metadata_fallback_parser_matches_yaml():
    text = metadata_yaml('abc123', STD_STEMS)
    fallback = psc._parse_metadata_fallback(text)
    assert fallback['UUID'] == 'abc123'
    assert fallback['stems']['S00']['inst_class'] == 'Guitar'
    assert fallback['stems']['S03']['is_drum'] is True
    assert fallback['stems']['S06']['audio_rendered'] is False
    assert fallback['stems']['S04']['program_num'] == 81
    if psc._yaml is not None:
        full = psc._yaml.safe_load(text)
        assert full['stems'] == fallback['stems'] and full['UUID'] == fallback['UUID']


def test_classify_member():
    assert psc.classify_member('slakh2100_flac_redux/train/Track00001/stems/S00.flac') == \
        ('train', 'Track00001', 'stems/S00.flac')
    assert psc.classify_member('slakh2100_flac_redux/omitted/Track00003/metadata.yaml')[0] == 'omitted'
    assert psc.classify_member('slakh2100_flac_redux/README.md') is None
    assert psc.classify_member('x/somewhere/Track00001/metadata.yaml') is None


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('sr,n', [(44100, 44100 * 2 + 1), (48000, 48000 + 7), (16000, 64000), (22050, 999)])
def test_resample_length(sr, n):
    x = np.random.default_rng(0).standard_normal(n).astype(np.float32) * 0.1
    y = psc.to_22k(x, sr)
    assert y.dtype == np.float32
    assert y.size == psc.expected_resampled_length(n, sr)
    if sr == 44100:
        assert y.size == -(-n // 2)


def test_block_rms_and_active_seconds():
    x = np.concatenate([np.full(22050, 0.5, np.float32), np.zeros(22050, np.float32), np.full(11025, 0.5, np.float32)])
    r = psc.block_rms(x)
    assert r.shape == (3,)
    assert r[0] == pytest.approx(0.5, rel=1e-5) and r[1] == 0 and r[2] == pytest.approx(0.5, rel=1e-5)
    assert psc.active_seconds(r, x.size, -60) == pytest.approx(1.5)


def test_flac_roundtrip(tmp_path):
    x = tone(440, 1.0, psc.SR_OUT, 0.5)
    psc.write_flac(tmp_path / 'a.flac', x)
    y = read_flac(tmp_path / 'a.flac')
    assert y.size == x.size
    assert np.max(np.abs(y - x)) < 1e-3
    assert not list(tmp_path.glob('*.part*'))


# ---------------------------------------------------------------------------
# Slakh end to end
# ---------------------------------------------------------------------------

@pytest.fixture()
def slakh_env(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    tar = make_slakh_tar(tmp_path / 'slakh.tar.gz')
    return root, tar


def test_slakh_prepare_groups_exclusions_and_report(slakh_env):
    root, tar = slakh_env
    rc = run_main(['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check'])
    assert rc == 0
    cache = root / 'cache22k'
    t1 = cache / 'slakh' / 'train' / 'Track00001'
    assert sorted(p.name for p in t1.glob('*.flac')) == sorted(f'{g}.flac' for g in psc.GROUPS)
    # excluded and omitted tracks never written
    assert not (cache / 'slakh' / 'train' / 'Track00018').exists()
    assert not (cache / 'slakh' / 'test' / 'Track00019').exists()
    assert not (cache / 'slakh' / 'omitted').exists()
    # resample length 44.1k -> 22.05k
    n_src = int(round(SECONDS * SR_SRC))
    guitar = read_flac(t1 / 'guitar.flac')
    assert guitar.size == psc.expected_resampled_length(n_src, SR_SRC) == -(-n_src // 2)
    # guitar group = S00 (330 Hz) + S07 (990 Hz), nothing else
    spec = np.abs(np.fft.rfft(guitar))
    freqs = np.fft.rfftfreq(guitar.size, 1 / psc.SR_OUT)
    top = sorted(freqs[np.argsort(spec)[-2:]].round())
    assert top == [330.0, 990.0]
    keys = read_flac(t1 / 'keys.flac')
    assert abs(np.fft.rfftfreq(keys.size, 1 / psc.SR_OUT)[np.argmax(np.abs(np.fft.rfft(keys)))] - 440) < 1
    activity = np.load(t1 / 'activity.npy')
    assert activity.shape == (6, 3) and activity.dtype == np.float32
    done = json.loads((t1 / 'done.json').read_text())
    assert done['stems_by_group']['guitar'] == ['S00', 'S07'] and done['not_rendered'] == ['S06']
    assert done['guitar_active_seconds']['-60dBFS'] == pytest.approx(SECONDS, abs=0.01)

    idx = {s: [json.loads(l) for l in (cache / 'index' / f'slakh_{s}.jsonl').read_text().splitlines()]
           for s in psc.SLAKH_SPLITS}
    assert [r['track_id'] for r in idx['train']] == ['Track00001']       # 00004 dropped (dup UUID), 00018 excluded
    assert [r['track_id'] for r in idx['validation']] == ['Track00002']
    assert idx['test'] == []

    report = json.loads((cache / 'DATA_REPORT.json').read_text())
    sl = report['sources']['slakh']
    assert sl['excluded_eval_backing']['found_in_dir'] == {'Track00018': 'train', 'Track00019': 'test',
                                                          'Track00020': None}
    assert sl['tracks_seen_per_dir'] == {'omitted': 1, 'test': 1, 'train': 3, 'validation': 1}
    assert sl['omitted_count'] == 1
    assert sl['duplicate_uuid_dropped'] == [{'track_id': 'Track00004', 'split': 'train', 'uuid': 'uuid-b',
                                             'kept': 'Track00002', 'kept_split': 'validation'}]
    assert sl['splits']['train']['items'] == 1
    assert sl['splits']['train']['guitar_active_hours_-60dBFS'] == pytest.approx(SECONDS / 3600, abs=1e-3)
    assert report['leakage_check'] == {'passed': True, 'problems': []}
    checks = report['gate_g0']['checks']
    assert checks['eval_backing_not_in_any_index'] and checks['omitted_skipped'] and checks['no_player05_in_any_index']
    assert checks['slakh_full_pass_completed'] and checks['guitar_active_hours_reported']
    assert checks['slakh_tar_md5_verified'] is False and report['gate_g0']['passed'] is False  # tests skip md5
    for name, sha in report['index_sha256'].items():
        assert hashlib.sha256((cache / name).read_bytes()).hexdigest() == sha
    assert report['disk']['cache22k_bytes'] > 0
    for key in ('spec', 'created_utc', 'sources', 'leakage_check', 'gate_g0', 'disk', 'index_sha256', 'args'):
        assert key in report
    assert not any((root / 'tmp' / 'sep_spool').rglob('*.wav'))


def test_slakh_resume_skips_done_tracks(slakh_env, monkeypatch):
    root, tar = slakh_env
    args = ['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check']
    assert run_main(args) == 0
    cache = root / 'cache22k'
    marker = cache / 'slakh' / 'train' / 'Track00001' / 'done.json'
    mtime = marker.stat().st_mtime_ns
    # simulate an interrupted track: its done marker is missing
    (cache / 'slakh' / 'validation' / 'Track00002' / 'done.json').unlink()
    calls = []
    real = psc.process_slakh_track

    def spy(*a, **k):
        calls.append(a[2])
        return real(*a, **k)

    monkeypatch.setattr(psc, 'process_slakh_track', spy)
    assert run_main(args) == 0
    assert calls == ['Track00002']
    assert marker.stat().st_mtime_ns == mtime
    state = json.loads((cache / 'slakh' / '_stream_state.json').read_text())
    assert state['processed_this_run']['resumed_done'] == 2      # Track00001 and Track00004


def test_failed_track_has_no_done_marker_and_exit_code(slakh_env, monkeypatch):
    root, tar = slakh_env
    real = psc.process_slakh_track

    def boom(spool, split, track_id, out_dir, excluded_uuids=()):
        if track_id == 'Track00001':
            shutil.rmtree(spool, ignore_errors=True)
            raise RuntimeError('decode failed')
        return real(spool, split, track_id, out_dir, excluded_uuids)

    monkeypatch.setattr(psc, 'process_slakh_track', boom)
    rc = run_main(['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check'])
    assert rc == 1
    assert not (root / 'cache22k' / 'slakh' / 'train' / 'Track00001' / 'done.json').exists()
    report = json.loads((root / 'cache22k' / 'DATA_REPORT.json').read_text())
    assert 'Track00001' in report['sources']['slakh']['last_stream_failures']
    assert report['gate_g0']['checks']['slakh_full_pass_completed'] is False


def test_tar_md5_sidecar_required(slakh_env):
    root, tar = slakh_env
    with pytest.raises(SystemExit, match='md5 verification sidecar'):
        run_main(['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh'])


def test_excluded_track_in_cache_fails_leakage(slakh_env):
    root, tar = slakh_env
    args = ['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check']
    assert run_main(args) == 0
    # a stale cache entry for an eval-backing track (e.g. from an older run)
    src = root / 'cache22k' / 'slakh' / 'train' / 'Track00001'
    bad = root / 'cache22k' / 'slakh' / 'train' / 'Track00020'
    shutil.copytree(src, bad)
    row = json.loads((bad / 'done.json').read_text())
    row['track_id'] = 'Track00020'
    (bad / 'done.json').write_text(json.dumps(row))
    assert run_main(args + ['--report-only']) == 2
    report = json.loads((root / 'cache22k' / 'DATA_REPORT.json').read_text())
    assert report['leakage_check']['passed'] is False
    assert any('Track00020' in p for p in report['leakage_check']['problems'])
    idx = (root / 'cache22k' / 'index' / 'slakh_train.jsonl').read_text()
    assert 'Track00020' not in idx


def test_leakage_check_flags_everything():
    ex = psc.EXCLUDED_TRACKS
    indices = {
        'slakh_train': [{'source': 'Slakh2100-redux', 'split': 'train', 'track_id': 'Track00019', 'uuid': 'u1'},
                        {'source': 'Slakh2100-redux', 'split': 'train', 'track_id': 'Track00100', 'uuid': 'ux'},
                        {'source': 'Slakh2100-redux', 'split': 'train', 'track_id': 'Track00007', 'uuid': 'u7'}],
        'slakh_test': [{'source': 'Slakh2100-redux', 'split': 'test', 'track_id': 'Track00008', 'uuid': 'u7'}],
        'guitarset_val': [{'source': 'GuitarSet', 'split': 'val', 'id': '05_Rock1_comp', 'player': '05',
                           'audio': 'guitarset/val/05_Rock1_comp.flac'}],
    }
    res = psc.leakage_check(indices, ex, frozenset({'ux'}))
    text = ' | '.join(res['problems'])
    assert not res['passed']
    assert 'Track00019' in text and 'shares Lakh UUID' in text and 'player 05' in text and 'u7 in both' in text


def test_dedup_uuid_priority():
    rows = [{'track_id': 'Track00010', 'split': 'train', 'uuid': 'u'},
            {'track_id': 'Track00011', 'split': 'test', 'uuid': 'u'},
            {'track_id': 'Track00012', 'split': 'test', 'uuid': 'u'},
            {'track_id': 'Track00013', 'split': 'train', 'uuid': 'v'}]
    keep, dropped = psc.dedup_uuid(rows)
    assert sorted(r['track_id'] for r in keep) == ['Track00011', 'Track00013']
    assert [d['track_id'] for d in dropped] == ['Track00010', 'Track00012']


# ---------------------------------------------------------------------------
# BabySlakh-derived exclusions
# ---------------------------------------------------------------------------

def make_babyslakh(root: Path, uuid18: str = 'uuid-eval18') -> Path:
    for i in range(1, 21):
        d = root / 'babyslakh_16k' / f'Track{i:05d}'
        (d / 'stems').mkdir(parents=True)
        uuid = uuid18 if i == 18 else f'baby-{i}'
        (d / 'metadata.yaml').write_text(metadata_yaml(uuid, {'S00': {'inst_class': 'Guitar', 'program_num': 25}}))
    return root


def test_babyslakh_pool_and_uuid_exclusion(tmp_path):
    baby = make_babyslakh(tmp_path / 'baby')
    ids, uuids = psc.babyslakh_exclusions(baby)
    assert ids == psc.EXCLUDED_TRACKS
    assert 'uuid-eval18' in uuids
    root = tmp_path / 'data'
    root.mkdir()
    # Track00050 in train reuses the Lakh MIDI of eval backing Track00018
    tar = make_slakh_tar(tmp_path / 's.tar.gz', extra=[('train', 'Track00050', 'uuid-eval18')])
    rc = run_main(['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check',
                   '--babyslakh', str(baby)])
    assert rc == 0
    d = root / 'cache22k' / 'slakh' / 'train' / 'Track00050'
    assert json.loads((d / 'done.json').read_text())['status'] == 'excluded_uuid'
    assert not list(d.glob('*.flac'))
    report = json.loads((root / 'cache22k' / 'DATA_REPORT.json').read_text())
    assert report['sources']['slakh']['excluded_eval_backing']['tracks_excluded_by_uuid'] == ['Track00050']
    assert 'Track00050' not in (root / 'cache22k' / 'index' / 'slakh_train.jsonl').read_text()


def test_babyslakh_pool_mismatch_fails(tmp_path, monkeypatch):
    baby = make_babyslakh(tmp_path / 'baby')
    monkeypatch.setattr(psc, 'EXCLUDED_TRACKS', frozenset({'Track00017', 'Track00018', 'Track00019'}))
    with pytest.raises(SystemExit, match='out of date'):
        psc.babyslakh_exclusions(baby)


def test_require_babyslakh_and_forbidden_root(tmp_path):
    root = tmp_path / 'ro' / 'data'
    root.mkdir(parents=True)
    with pytest.raises(SystemExit, match='required'):
        run_main(['--data-root', str(root), '--sources', 'slakh', '--require-babyslakh'])
    with pytest.raises(SystemExit, match='forbidden'):
        run_main(['--data-root', str(root), '--forbid-write-under', str(tmp_path / 'ro'), '--report-only'])
    with pytest.raises(SystemExit, match='overlaps'):
        run_main(['--data-root', str(root), '--guitarset', str(tmp_path / 'ro'), '--report-only'])
    with pytest.raises(SystemExit, match='does not exist'):
        run_main(['--data-root', str(tmp_path / 'missing'), '--report-only'])


# ---------------------------------------------------------------------------
# GuitarSet / Guitar-TECHS / NSynth
# ---------------------------------------------------------------------------

def make_guitarset(root: Path) -> Path:
    d = root / 'audio_mono-mic'
    d.mkdir(parents=True)
    for stem in ('00_BN1-129-Eb_comp', '03_Rock1-90-C#_solo', '04_Funk2-119-G_comp', '04_BN3-154-E_comp',
                 '05_Jazz1-130-D_comp'):
        (d / f'{stem}_mic.wav').write_bytes(wav_bytes(tone(196, 1.2, 44100), 44100))
    (root / 'annotation').mkdir()
    return root


def test_player05_assert():
    with pytest.raises(AssertionError):
        psc.assert_not_held_out('05_Jazz1-130-D_comp')
    with pytest.raises(AssertionError):
        psc.assert_not_held_out('some/dir/05_Jazz1-130-D_comp_mic.wav')
    psc.assert_not_held_out('04_Funk2-119-G_comp')
    assert psc.guitarset_split('05_x') is None
    assert psc.guitarset_split('04_x') == 'val' and psc.guitarset_split('02_x') == 'train'


def test_player05_never_processed(tmp_path):
    gs = make_guitarset(tmp_path / 'gs')
    files, stats = psc.collect_guitarset(gs)
    assert stats['player05_skipped'] == 1 and stats['known_bad_timing_skipped'] == 1
    assert all(not p.name.startswith('05_') for _, p in files)
    with pytest.raises(AssertionError):
        psc.process_file(str(gs / 'audio_mono-mic' / '05_Jazz1-130-D_comp_mic.wav'), str(tmp_path / 'o.flac'),
                         {'source': 'GuitarSet'})
    assert not (tmp_path / 'o.flac').exists()


def make_techs(root: Path) -> Path:
    root.mkdir(parents=True)
    with zipfile.ZipFile(root / 'P1_chords.zip', 'w') as zf:
        for member in ('P1_chords/audio/directinput/chord1_di.wav', 'P1_chords/audio/ampmic/chord1_amp.wav',
                       'P1_chords/audio/exo/chord1_exo.wav', 'P1_chords/audio/ego/chord1_ego.wav',
                       'P1_chords/audio/directinput/chord2_di.wav', 'P1_chords/audio/strange/chord1.wav'):
            zf.writestr(member, wav_bytes(tone(247, 0.8, 48000), 48000, channels=2))
        zf.writestr('P1_chords/midi/chord1.mid', b'MThd')
    return root


def make_nsynth(root: Path) -> Path:
    for split in ('valid', 'test'):
        d = root / f'nsynth-{split}'
        (d / 'audio').mkdir(parents=True)
        ex = {}
        for note, fam in ((f'keyboard_acoustic_000-060-100', 'keyboard'), ('guitar_electronic_001-060-100', 'guitar'),
                          ('vocal_synthetic_002-060-100', 'vocal'), ('bass_synthetic_003-040-100', 'bass')):
            note = f'{note}-{split}'
            ex[note] = {'instrument_family_str': fam, 'pitch': 60}
            (d / 'audio' / f'{note}.wav').write_bytes(wav_bytes(tone(262, 0.5, 16000), 16000))
        (d / 'examples.json').write_text(json.dumps(ex))
    return root


def test_guitarset_techs_nsynth_cache_and_report(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    gs = make_guitarset(tmp_path / 'GuitarSet')
    techs = make_techs(tmp_path / 'techs')
    ns = make_nsynth(tmp_path / 'NSynth')
    rc = run_main(['--data-root', str(root), '--sources', 'guitarset,techs,nsynth', '--guitarset', str(gs),
                   '--techs-dir', str(techs), '--nsynth', str(ns)])
    assert rc == 0
    cache = root / 'cache22k'
    assert sorted(p.name for p in (cache / 'guitarset' / 'train').glob('*.flac')) == \
        ['00_BN1-129-Eb_comp.flac', '03_Rock1-90-C#_solo.flac']
    assert sorted(p.name for p in (cache / 'guitarset' / 'val').glob('*.flac')) == ['04_Funk2-119-G_comp.flac']
    assert not list(cache.rglob('05_*'))
    y = read_flac(cache / 'guitarset' / 'train' / '00_BN1-129-Eb_comp.flac')
    assert y.size == psc.expected_resampled_length(int(round(1.2 * 44100)), 44100)

    techs_rows = [json.loads(l) for s in ('train', 'val')
                  for l in (cache / 'index' / f'techs_{s}.jsonl').read_text().splitlines()]
    assert sorted(r['channel'] for r in techs_rows) == ['amp', 'di', 'di', 'exo']
    # all channels of one recording share a split
    chord1 = {r['split'] for r in techs_rows if r['recording'] == 'P1_chords/chord1'}
    assert len(chord1) == 1
    t = read_flac(cache / techs_rows[0]['audio'])
    assert t.size == psc.expected_resampled_length(int(round(0.8 * 48000)), 48000)

    ns_rows = [json.loads(l) for l in (cache / 'index' / 'nsynth_valid.jsonl').read_text().splitlines()]
    assert sorted(r['family'] for r in ns_rows) == ['bass', 'keyboard']

    report = json.loads((cache / 'DATA_REPORT.json').read_text())
    gsr = report['sources']['guitarset']['splits']
    assert gsr['train']['items'] == 2 and gsr['val']['items'] == 1
    assert gsr['train']['guitar_active_hours_-60dBFS'] == pytest.approx(2.4 / 3600, abs=1e-3)
    assert report['run_stats']['guitarset']['player05_skipped'] == 1
    assert report['run_stats']['techs']['skipped_ego'] == 1
    assert report['run_stats']['techs']['skipped_unknown_channel'] == 1
    assert report['sources']['nsynth']['families_per_split']['test'] == {'bass': 1, 'keyboard': 1}
    assert report['leakage_check']['passed'] is True
    assert not (root / 'tmp' / 'sep_spool' / 'techs').exists()

    # rerun: everything resumed, nothing reprocessed
    rc = run_main(['--data-root', str(root), '--sources', 'guitarset,techs,nsynth', '--guitarset', str(gs),
                   '--techs-dir', str(techs), '--nsynth', str(ns)])
    assert rc == 0
    report = json.loads((cache / 'DATA_REPORT.json').read_text())
    assert report['run_stats']['guitarset']['processed_this_run'] == 0
    assert report['run_stats']['guitarset']['resumed'] == 3
    assert report['run_stats']['techs'].get('processed_this_run', 0) == 0
    assert report['run_stats']['nsynth']['resumed'] == 4


def test_techs_channel_and_key():
    assert psc.techs_channel('P1/audio/directinput/x_di.wav') == 'di'
    assert psc.techs_channel('P1/audio/micamp/x.wav') == 'amp'
    assert psc.techs_channel('P1/audio/exocentric/x.wav') == 'exo'
    assert psc.techs_channel('P1/audio/egocentric/x.wav') == 'ego'
    assert psc.techs_channel('P1/audio/x.wav') is None
    assert psc.techs_recording_key('P2_scales.zip', 'a/b/scale_C_di.wav') == \
        psc.techs_recording_key('P2_scales.zip', 'a/c/scale_C_amp.wav') == 'P2_scales/scale_c'


def test_workers_pool_matches_inline(slakh_env, tmp_path):
    root, tar = slakh_env
    rc = psc.main(['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check',
                   '--workers', '2', '--min-free-gb', '0'])
    assert rc == 0
    idx = (root / 'cache22k' / 'index' / 'slakh_train.jsonl').read_text()
    assert 'Track00001' in idx and 'Track00018' not in idx


# ---------------------------------------------------------------------------
# Downloads (no network: fake opener)
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, data: bytes, status: int, fail_after: int | None = None):
        self._buf = io.BytesIO(data)
        self.status = status
        self.headers = {'Content-Length': str(len(data))}
        self._fail_after = fail_after
        self._sent = 0

    def read(self, n: int) -> bytes:
        if self._fail_after is not None and self._sent >= self._fail_after:
            raise ConnectionResetError('simulated drop')
        chunk = self._buf.read(n if self._fail_after is None else min(n, self._fail_after - self._sent))
        self._sent += len(chunk)
        return chunk

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def make_opener(payload: bytes, fail_first_after: int | None, honour_range: bool = True):
    calls = []

    def opener(req):
        rng = req.headers.get('Range')
        calls.append(rng)
        start = int(rng.split('=')[1].rstrip('-')) if (rng and honour_range) else 0
        if rng and honour_range and start >= len(payload):
            raise urllib.error.HTTPError(req.full_url, 416, 'range', {}, None)
        fail = fail_first_after if len(calls) == 1 else None
        return FakeResponse(payload[start:], 206 if (rng and honour_range) else 200, fail)
    return opener, calls


@pytest.mark.parametrize('honour_range', [True, False])
def test_resumable_download_resumes_and_verifies(tmp_path, honour_range):
    payload = bytes(range(256)) * 40000
    md5 = hashlib.md5(payload).hexdigest()
    opener, calls = make_opener(payload, fail_first_after=3_000_000, honour_range=honour_range)
    target = tmp_path / 'f.tar.gz'
    got = dl.resumable_download('http://x/f', target, md5, len(payload), retries=3, opener=opener,
                                sleep=lambda s: None)
    assert got == md5 and target.read_bytes() == payload
    assert calls[0] is None and calls[1] == 'bytes=3000000-'
    assert dl.verified_marker_ok(target, md5)
    assert not (tmp_path / 'f.tar.gz.part').exists()


def test_resumable_download_md5_mismatch(tmp_path):
    payload = b'abc' * 1000
    opener, _ = make_opener(payload, None)
    with pytest.raises(RuntimeError, match='MD5 mismatch'):
        dl.resumable_download('http://x/f', tmp_path / 'f', '0' * 32, len(payload), retries=1, opener=opener,
                              sleep=lambda s: None)
    assert not (tmp_path / 'f').exists() and not (tmp_path / 'f.part').exists()


def test_download_slakh_skip_if_present(tmp_path, monkeypatch):
    target = tmp_path / dl.EXPECTED_NAME
    target.write_bytes(b'not the real archive')
    with pytest.raises(SystemExit, match='md5'):
        dl.main(['--out', str(tmp_path), '--skip-if-present'])
    monkeypatch.setattr(dl, 'EXPECTED_MD5', hashlib.md5(b'not the real archive').hexdigest())
    assert dl.main(['--out', str(tmp_path), '--skip-if-present']) == 0
    assert dl.verified_marker_ok(target, dl.EXPECTED_MD5)


def test_guitar_techs_constants():
    import download_guitar_techs as dgt
    assert dgt.RECORD_ID == 14963133 and dgt.LICENCE == 'CC-BY-4.0'
    assert len(dgt.EXPECTED_FILES) == 9
    assert all(len(v) == 32 and int(v, 16) >= 0 for v in dgt.EXPECTED_FILES.values())
    assert dl.RECORD_ID == 4599666 and dl.EXPECTED_MD5 == 'f4b71b6c45ac9b506f59788456b3f0c4'


# --- resilience: progress-aware retries and parallel segments (fix after run 46806547446) ---

def make_range_opener(payload: bytes, drop_every: int | None = None, honour_bounded: bool = True,
                      max_drops: int = 10**9):
    """Serves `bytes=a-` and `bytes=a-b` ranges; drops each connection after `drop_every` bytes."""
    state = {'drops': 0, 'calls': []}
    lock = __import__('threading').Lock()

    def opener(req):
        rng = req.headers.get('Range')
        with lock:
            state['calls'].append(rng)
        if rng is None:
            with lock:
                drop = drop_every if (drop_every is not None and state['drops'] < max_drops) else None
                if drop is not None:
                    state['drops'] += 1
            return FakeResponse(payload, 200, drop)
        a, _, b = rng.split('=')[1].partition('-')
        start = int(a)
        end = int(b) + 1 if b else len(payload)
        if b and not honour_bounded:
            return FakeResponse(payload, 200, None)
        with lock:
            drop = drop_every if (drop_every is not None and state['drops'] < max_drops) else None
            if drop is not None and end - start > drop:
                state['drops'] += 1
            else:
                drop = None
        return FakeResponse(payload[start:end], 206, drop)
    return opener, state


def test_retries_do_not_count_attempts_that_made_progress(tmp_path):
    payload = bytes(range(256)) * 20000  # ~5 MB
    md5 = hashlib.md5(payload).hexdigest()
    opener, state = make_range_opener(payload, drop_every=300_000)  # ~17 drops, retries=3
    target = tmp_path / 'f.tar.gz'
    assert dl.resumable_download('http://x/f', target, md5, len(payload), retries=3, opener=opener,
                                 sleep=lambda s: None) == md5
    assert state['drops'] > 3 and target.read_bytes() == payload


def test_gives_up_after_consecutive_stalls(tmp_path):
    payload = b'x' * 1_000_000

    def opener(req):
        return FakeResponse(payload, 206 if req.headers.get('Range') else 200, fail_after=0)
    with pytest.raises(ConnectionResetError):
        dl.resumable_download('http://x/f', tmp_path / 'f', None, len(payload), retries=3, opener=opener,
                              sleep=lambda s: None)


@pytest.mark.parametrize('connections', [2, 4])
def test_parallel_download_resumes_existing_part(tmp_path, connections, monkeypatch):
    monkeypatch.setattr(dl, 'CHUNK', 64 * 1024)
    payload = bytes((i * 7) % 251 for i in range(3_000_000))
    md5 = hashlib.md5(payload).hexdigest()
    target = tmp_path / 'f.tar.gz'
    part = tmp_path / 'f.tar.gz.part'
    part.write_bytes(payload[:700_000])  # what an earlier single-stream run left behind
    monkeypatch.setattr(dl, '_load_or_make_plan', _small_plan(dl._load_or_make_plan))
    opener, state = make_range_opener(payload, drop_every=200_000)
    assert dl.resumable_download('http://x/f', target, md5, len(payload), retries=3, opener=opener,
                                 sleep=lambda s: None, connections=connections) == md5
    assert target.read_bytes() == payload
    assert not list(tmp_path.glob('*.seg*')) and not (tmp_path / 'f.tar.gz.part.plan.json').exists()
    first_ranges = [c for c in state['calls'] if c]
    assert any(c.startswith('bytes=700000-') for c in first_ranges)  # kept the 700 kB already on disk


def _small_plan(real):
    """Lift the 256 MiB minimum segment size so the tests can split a few MB."""
    def plan(part, total, connections):
        plan_file = dl._plan_path(part)
        if plan_file.exists():
            return real(part, total, connections)
        have = dl._file_size(part)
        step = (total - have) // connections
        bounds = [have + i * step for i in range(connections)] + [total]
        segs = [[0, bounds[1]]] + [[bounds[i], bounds[i + 1]] for i in range(1, connections)]
        plan_file.write_text(__import__('json').dumps({'total': total, 'segments': segs}), encoding='utf-8')
        return segs
    return plan


def test_parallel_join_survives_interruption(tmp_path, monkeypatch):
    payload = bytes((i * 13) % 251 for i in range(2_000_000))
    md5 = hashlib.md5(payload).hexdigest()
    target = tmp_path / 'f.tar.gz'
    part = tmp_path / 'f.tar.gz.part'
    monkeypatch.setattr(dl, '_load_or_make_plan', _small_plan(dl._load_or_make_plan))
    segs = dl._load_or_make_plan(part, len(payload), 3)
    # Simulate: all segments downloaded, join interrupted half-way through segment 2's copy.
    part.write_bytes(payload[:segs[1][0] + 1234])
    for k in (1, 2):
        dl._seg_path(part, k).write_bytes(payload[segs[k][0]:segs[k][1]])
    opener, _ = make_range_opener(payload)
    assert dl.resumable_download('http://x/f', target, md5, len(payload), retries=2, opener=opener,
                                 sleep=lambda s: None, connections=3) == md5
    assert target.read_bytes() == payload


def test_parallel_falls_back_when_bounded_range_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, '_load_or_make_plan', _small_plan(dl._load_or_make_plan))
    payload = bytes(range(256)) * 4000
    md5 = hashlib.md5(payload).hexdigest()
    opener, _ = make_range_opener(payload, honour_bounded=False)
    target = tmp_path / 'f'
    assert dl.resumable_download('http://x/f', target, md5, len(payload), retries=2, opener=opener,
                                 sleep=lambda s: None, connections=4) == md5
    assert target.read_bytes() == payload and not list(tmp_path.glob('*.seg*'))


# --- archive order: the real Slakh2100-redux tar interleaves tracks (run 47018118884) ---

def make_interleaved_slakh_tar(path: Path) -> Path:
    """Track00001's stems, then Track00002 fully, then Track00001's metadata and last stem,
    then the excluded Track00018 split around a Track00002 MIDI file."""
    def members(split_dir, track, uuid):
        base = f'slakh2100_flac_redux/{split_dir}/{track}'
        out = []
        for sid, info in STD_STEMS.items():
            if info.get('audio_rendered') is False:
                continue
            out.append((f'{base}/stems/{sid}.wav',
                        wav_bytes(tone(STEM_FREQ.get(sid, 500.0), SECONDS, SR_SRC), SR_SRC)))
        out.append((f'{base}/MIDI/S00.mid', b'MThd'))
        out.append((f'{base}/metadata.yaml', metadata_yaml(uuid, STD_STEMS).encode('utf-8')))
        return out
    t1 = members('train', 'Track00001', 'uuid-a')
    t2 = members('validation', 'Track00002', 'uuid-b')
    t18 = members('train', 'Track00018', 'uuid-eval18')
    order = t1[:4] + t2[:3] + t18[:2] + t2[3:] + t1[4:] + t18[2:]
    with tarfile.open(path, 'w:gz') as tf:
        for name, data in order:
            add_bytes(tf, name, data)
    return path


def test_slakh_interleaved_archive_is_streamed_completely(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    tar = make_interleaved_slakh_tar(tmp_path / 'slakh.tar.gz')
    rc = run_main(['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check'])
    assert rc == 0
    cache = root / 'cache22k'
    for split, track in (('train', 'Track00001'), ('validation', 'Track00002')):
        done = json.loads((cache / 'slakh' / split / track / 'done.json').read_text())
        assert done['status'] == 'ok' and done['missing_stem_files'] == []
        assert done['stems_by_group']['guitar'] == ['S00', 'S07']
    assert not (cache / 'slakh' / 'train' / 'Track00018').exists()
    state = json.loads((cache / 'slakh' / '_stream_state.json').read_text())
    assert state['failures'] == {}
    assert state['archive_order'].get('interleaved_returns', 0) >= 2
    assert state['archive_order'].get('incomplete_at_end', 0) == 0
    assert state['tracks_seen_per_dir']['train'] == 2 and state['tracks_seen_per_dir']['validation'] == 1


def test_partial_done_marker_from_old_streamer_is_reprocessed(slakh_env, monkeypatch):
    root, tar = slakh_env
    args = ['--data-root', str(root), '--slakh-tar', str(tar), '--sources', 'slakh', '--skip-tar-md5-check']
    assert run_main(args) == 0
    marker = root / 'cache22k' / 'slakh' / 'train' / 'Track00001' / 'done.json'
    row = json.loads(marker.read_text())
    row['missing_stem_files'] = ['S07']  # what the old contiguous-only streamer could leave behind
    marker.write_text(json.dumps(row))
    calls = []
    real = psc.process_slakh_track
    monkeypatch.setattr(psc, 'process_slakh_track', lambda *a, **k: (calls.append(a[2]), real(*a, **k))[1])
    assert run_main(args) == 0
    assert calls == ['Track00001']
    assert json.loads(marker.read_text())['missing_stem_files'] == []


def test_track_without_metadata_fails_at_end_of_archive(tmp_path):
    path = tmp_path / 'slakh.tar.gz'
    base = 'slakh2100_flac_redux/train/Track00001'
    with tarfile.open(path, 'w:gz') as tf:
        add_bytes(tf, f'{base}/stems/S00.wav', wav_bytes(tone(330.0, SECONDS, SR_SRC), SR_SRC))
    root = tmp_path / 'data'
    root.mkdir()
    rc = run_main(['--data-root', str(root), '--slakh-tar', str(path), '--sources', 'slakh', '--skip-tar-md5-check'])
    assert rc == 1
    state = json.loads((root / 'cache22k' / 'slakh' / '_stream_state.json').read_text())
    assert 'metadata.yaml missing' in state['failures']['Track00001']
    assert state['archive_order']['incomplete_at_end'] == 1

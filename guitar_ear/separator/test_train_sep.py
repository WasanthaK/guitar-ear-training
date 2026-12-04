"""P2 tests (numpy): data mixing and eval sets. Torch parts: test_train_sep_torch.py.

    python -m pytest -v guitar_ear/separator
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip('scipy')

from guitar_ear.separator import data as sd  # noqa: E402
from guitar_ear.separator import eval_sets as es  # noqa: E402
from guitar_ear.separator.conftest import SR, tone, write_index  # noqa: E402

if shutil.which('ffmpeg') is None and sd._sf is None:  # pragma: no cover
    pytest.skip('needs soundfile or ffmpeg for FLAC', allow_module_level=True)


# ---------------------------------------------------------------- data (numpy)
def test_window_starts():
    a = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
    assert list(sd.window_starts(a, 3)) == [0]
    assert sd.window_starts(np.ones(5, bool)).size == 0


def test_reader_pads_and_speed_length(cache):
    r = sd.AudioReader(cache)
    x = r.read('guitarset/train/00_BN1-129-Eb_comp.flac', 9 * SR - 100, 1000)
    assert x.shape == (1000,) and np.all(x[100:] == 0) and np.any(x[:100] != 0)
    for s in (0.94, 1.0, 1.06):
        y = sd.read_speed(r, 'guitarset/train/00_BN1-129-Eb_comp.flac', 0, sd.CHUNK, s)
        assert y.shape == (sd.CHUNK,) and np.isfinite(y).all()
    # 1.06 = faster = higher pitch
    y = sd.read_speed(r, 'guitarset/train/00_BN1-129-Eb_comp.flac', 0, sd.CHUNK, 1.06)
    f = np.fft.rfftfreq(y.size, 1 / SR)[np.argmax(np.abs(np.fft.rfft(y)))]
    assert abs(f - 196 * 1.06) < 2


def test_sources_and_leakage_guards(cache, tmp_path):
    src = sd.SepSources.load(cache)
    s = src.summary()
    assert s['slakh_tracks'] == 4 and s['slakh_with_guitar_windows'] == 3
    assert s['guitarset_files'] == 1 and s['techs_files'] == 1 and s['nsynth_notes'] == 3
    bad = tmp_path / 'c'
    shutil.copytree(cache, bad)
    rows = [json.loads(l) for l in (bad / 'index' / 'guitarset_train.jsonl').read_text().splitlines()]
    rows[0]['id'] = '05_SS3-98-C_solo'
    write_index(bad, 'guitarset_train', rows)
    with pytest.raises(ValueError, match='player 05'):
        sd.SepSources.load(bad)
    rows = [json.loads(l) for l in (bad / 'index' / 'slakh_train.jsonl').read_text().splitlines()]
    rows[0]['split'] = 'test'
    write_index(bad, 'slakh_train', rows)
    with pytest.raises(ValueError, match='split'):
        sd.SepSources.load(bad)


@pytest.mark.parametrize('mode', range(len(sd.MODES)))
def test_every_mode_without_aug(cache, mode):
    mixer = sd.Mixer(sd.SepSources.load(cache), sd.AugConfig.none())
    ex = mixer.example(np.random.default_rng(mode), mode=mode)
    mix, tgt = ex['mix'], ex['target']
    assert mix.shape == tgt.shape == (sd.CHUNK,) and mix.dtype == np.float32
    assert np.isfinite(mix).all() and np.abs(mix).max() <= sd.PEAK + 1e-6
    assert abs(20 * np.log10(sd.rms(mix)) + 20) < 0.5 or np.abs(mix).max() >= sd.PEAK - 1e-4   # loudness -20 dBFS
    if sd.MODES[mode] == 'm5_backing_only':
        assert ex['silent'] and ex['hard_neg'] and not tgt.any()
    else:
        assert not ex['silent'] and sd.rms(tgt) > 1e-4
        backing = mix - tgt
        assert sd.rms(backing) > 1e-4
        ratio = 20 * np.log10(sd.rms(tgt) / sd.rms(backing))
        assert -18.5 <= ratio <= 12.5            # plan 2.4 ratio range (no augmentation)
    assert ex['hard_neg'] == (sd.MODES[mode] in ('m5_backing_only', 'm6_confusable'))


def test_m1_native_keeps_alignment(cache):
    """M1 without augmentation: target is the track's own guitar at the same window."""
    mixer = sd.Mixer(sd.SepSources.load(cache), sd.AugConfig.none())
    ex = mixer.example(np.random.default_rng(3), mode=0)
    f = np.fft.rfftfreq(sd.CHUNK, 1 / SR)
    peak = f[np.argmax(np.abs(np.fft.rfft(ex['target'])))]
    assert min(abs(peak - (330 + s)) for s in range(3)) < 1.0
    b = np.abs(np.fft.rfft(ex['mix'] - ex['target']))
    assert b[np.argmin(np.abs(f - peak))] < 0.01 * b.max()   # no guitar left in the backing


def test_augmented_examples_are_deterministic_and_finite(cache):
    mixer = sd.Mixer(sd.SepSources.load(cache))
    seen = set()
    for k in range(24):
        a = mixer.example(sd.example_rng(1, 0, 0, k))
        b = mixer.example(sd.example_rng(1, 0, 0, k))
        assert np.array_equal(a['mix'], b['mix']) and np.array_equal(a['target'], b['target'])
        assert np.isfinite(a['mix']).all() and np.abs(a['mix']).max() <= sd.PEAK + 1e-5
        seen.add(a['mode'])
    assert len(seen) >= 4
    c = mixer.example(sd.example_rng(1, 0, 1, 0))
    assert not np.array_equal(c['mix'], mixer.example(sd.example_rng(1, 0, 0, 0))['mix'])


def test_mixer_pickles_without_reader(cache):
    import pickle
    mixer = sd.Mixer(sd.SepSources.load(cache))
    _ = mixer.reader
    m2 = pickle.loads(pickle.dumps(mixer))
    assert m2._reader is None and m2.example(np.random.default_rng(0))['mix'].shape == (sd.CHUNK,)


def test_dsp_helpers():
    rng = np.random.default_rng(0)
    ir = sd.synth_rir(rng, rt60=0.5)
    assert ir[0] == 1.0 and ir.size == int(0.6 * SR)
    x = tone(1000, 2.0)
    for b, a in (sd._peaking(1000, 6.0, 1.0), sd._shelf(200, 6.0, False), sd._shelf(4000, -6.0, True)):
        assert np.isfinite(sd.sps.lfilter(b, a, x)).all()
    b, a = sd._peaking(1000, 6.0, 1.0)
    y = sd.sps.lfilter(b, a, x)
    assert abs(20 * np.log10(sd.rms(y[SR:]) / sd.rms(x[SR:])) - 6.0) < 0.3
    g = sd.compressor_gain(np.concatenate([x * 0.05, x * 2]), rng)
    assert g.max() <= 1.0 and g[-SR:].mean() < g[:SR].mean()


# ---------------------------------------------------------------- eval sets (numpy)
def test_eval_sets_deterministic_and_metrics(cache):
    v1 = es.build_val_slakh(cache, n=6)
    v2 = es.build_val_slakh(cache, n=6)
    assert len(v1) == 6 and v1.labels == v2.labels and np.array_equal(v1.mix, v2.mix)
    r = es.sdr_report(v1.mix, v1.target, v1.target)
    assert r['usdr_db'] > 60 and r['sdri_db'] > 50
    r = es.sdr_report(v1.mix, v1.target, v1.mix)
    assert abs(r['sdri_db']) < 1e-9
    leak = es.build_leak(cache, n=4)
    assert len(leak) == 4 and not leak.target.any()
    rep = es.leak_report(leak.mix, leak.mix * 0.1, leak.labels)
    assert abs(rep['all']['leak_db'] + 20.0) < 1e-6
    assert set(rep) - {'all'} <= set(es.LEAK_CLASSES)




# ---------------------------------------------------------------- onnx_separate numpy DSP
def test_numpy_stft_roundtrip_and_shape():
    from guitar_ear.separator import onnx_separate as osep
    x = tone(220, 6.0)[: sd.CHUNK].astype(np.float64) + 0.1 * tone(3100, 6.0)[: sd.CHUNK]
    X = osep.stft(x)
    assert X.shape == (1024, 259)
    y = osep.istft(X, sd.CHUNK)
    assert np.max(np.abs(y - x)) < 1e-4   # Nyquist bin dropped by the contract


def test_separate_any_rate_keeps_length_with_identity_chunk():
    from guitar_ear.separator import onnx_separate as osep

    class Identity(osep.Separator):
        def __init__(self):
            pass

        def chunk(self, x, _k=0):
            return osep.istft(osep.stft(x), x.shape[-1])

    x = tone(440, 7.3).astype(np.float64)
    x44 = np.repeat(x, 2)  # crude 44.1 kHz version
    y = Identity().separate(x44, 44100)
    assert y.shape == x44.shape
    mid = slice(44100, -44100)
    assert np.corrcoef(y[mid], x44[mid])[0, 1] > 0.99


def test_wav_io_roundtrip(tmp_path):
    from guitar_ear.separator import onnx_separate as osep
    x = tone(330, 1.0).astype(np.float64)
    osep.write_pcm16(tmp_path / 'a.wav', x, 44100)
    y, sr = osep.read_mono(tmp_path / 'a.wav')
    assert sr == 44100 and np.max(np.abs(y - x)) < 1e-4


def test_listen_writes_tracks_and_report(tmp_path):
    from guitar_ear.separator import listen
    from guitar_ear.separator import onnx_separate as osep

    class Half:
        def separate(self, x, sr):
            return 0.5 * x

    src = tmp_path / 'in'
    src.mkdir()
    x = np.repeat(tone(330, 12.0), 2).astype(np.float64) * 0.5
    osep.write_pcm16(src / 'My Song (live).wav', x, 44100)
    (src / 'notes.txt').write_text('ignored')
    osep.write_pcm16(src / 'silent.wav', np.zeros(44100 * 2), 44100)
    rep = listen.run(Half(), src, tmp_path / 'out', 600)
    assert [s['file'] for s in rep['songs']] == ['My Song (live).wav']
    assert rep['skipped'][0]['file'] == 'silent.wav'
    song = rep['songs'][0]
    assert song['folder'] == 'My_Song_live' and abs(song['guitar_share_db'] + 6.02) < 0.05
    assert len(song['guitar_share_db_per_10s']) == 1     # 12 s = one full 10 s block
    for name in ('mix', 'guitar', 'backing'):
        y, sr = osep.read_mono(tmp_path / 'out' / 'My_Song_live' / f'{name}.wav')
        assert sr == 44100 and y.size == x.size

"""P2 tests (torch): contract STFT, separate(), losses, EMA and a tiny CPU training run with resume.

    python -m pytest -v guitar_ear/separator
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip('scipy')

torch = pytest.importorskip('torch')
from guitar_ear.separator import data as sd  # noqa: E402
from guitar_ear.separator import sep_torch as st  # noqa: E402
from guitar_ear.separator import train as tr  # noqa: E402
from guitar_ear.separator.conftest import TINY, tone  # noqa: E402


def test_stft_contract_roundtrip():
    x = torch.from_numpy(np.stack([tone(220, 6.0)[: sd.CHUNK], tone(3000, 6.0)[: sd.CHUNK]]))
    X = st.stft(x)
    assert X.shape == (2, 1024, 259)
    y = st.istft(X, sd.CHUNK)
    assert torch.max(torch.abs(y - x)) < 1e-4


class OnesMask(torch.nn.Module):
    def __init__(self, value=0.5):
        super().__init__()
        self.v = value
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, spec):
        m = torch.zeros_like(spec)
        m[:, 0] = self.v
        return m + self.p, torch.zeros(spec.shape[0], spec.shape[-1]) + self.p


def test_separate_applies_mask_to_unscaled_spectrum():
    x = torch.from_numpy(tone(220, 6.0)[: sd.CHUNK])[None]
    for scale in (1.0, 0.01):
        est, *_ = st.separate(OnesMask(0.5), x * scale)
        assert torch.allclose(est, 0.5 * x * scale, atol=1e-5 * max(scale, 1e-2))


def test_loss_zero_for_perfect_estimate_and_silent_handling():
    mix = torch.from_numpy(np.stack([tone(220, 6.0)[: sd.CHUNK] + tone(110, 6.0)[: sd.CHUNK]] * 2))
    tgt = torch.from_numpy(np.stack([tone(220, 6.0)[: sd.CHUNK], np.zeros(sd.CHUNK, np.float32)]))
    S, X = st.stft(tgt), st.stft(mix)
    est = st.istft(S, sd.CHUNK)
    labels = st.presence_labels(S, X)
    pres = (labels * 2 - 1) * 20.0
    silent = torch.tensor([False, True])
    loss, parts = st.separation_loss(est, S, X, pres, mix, tgt, silent, silent)
    assert parts['rec'] < 1e-4 and parts['energy'] < 1e-4 and loss.item() < 1e-3
    # a silent target with output costs energy, twice as much when it is a hard negative
    off = torch.full_like(pres, -30.0)                      # presence correctly 'off': BCE ~ 0
    l1, p1 = st.separation_loss(mix, X, X, off, mix, torch.zeros_like(mix), torch.tensor([True, True]),
                                torch.tensor([False, False]))
    l2, _ = st.separation_loss(mix, X, X, off, mix, torch.zeros_like(mix), torch.tensor([True, True]),
                               torch.tensor([True, True]))
    assert p1['energy'] == pytest.approx(1.0, abs=1e-4) and p1['bce'] < 1e-6
    assert l1.item() == pytest.approx(1.0, abs=1e-3) and l2.item() == pytest.approx(2.0, abs=1e-3)


def test_lr_schedule_and_g2():
    assert tr.lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert tr.lr_at(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert tr.lr_at(100, 1.0, 10, 100) == pytest.approx(0.0, abs=1e-9)
    rows = [{'loss': 1.0 - i / 100, 'examples_per_s': 30.0} for i in range(40)]
    g = tr.g2_checks(rows, 4, torch.device('cpu'))
    assert g['checks']['batch_ge_4'] and g['checks']['loss_falls'] and not g['checks']['examples_per_s_ge_25']


def test_tiny_training_run_and_resume(cache, tmp_path):
    out, run = tmp_path / 'ckpt', tmp_path / 'run'
    common = ['--cache', str(cache), '--out', str(out), '--preset', 'c_ftx', '--config-json', json.dumps(TINY),
              '--batch', '2', '--effective-batch', '2', '--workers', '0', '--val-every', '4', '--val-n', '2',
              '--leak-n', '2', '--log-every', '1', '--plan-examples', '64', '--device', 'cpu']
    assert tr.main(common + ['--run-dir', str(run / 'a'), '--max-examples', '8']) == 0
    s = json.loads((run / 'a' / 'run_summary.json').read_text())
    assert s['final_examples'] == 8 and s['final_step'] == 4 and s['batch'] == 2 and s['accum'] == 1
    assert (out / 'latest.pt').exists() and (out / 'best.pt').exists()
    vals = [json.loads(l) for l in (run / 'a' / 'val_log.jsonl').read_text().splitlines()]
    assert len(vals) >= 2 and 'sep-val-slakh' in vals[0] and 'all' in vals[0]['sep-leak']
    rows = [json.loads(l) for l in (run / 'a' / 'train_log.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and all(np.isfinite(r['loss']) for r in rows)
    assert set(s['gate_g2']['checks']) == {'batch_ge_4', 'loss_falls', 'examples_per_s_ge_25'}
    # second session resumes from latest.pt
    assert tr.main(common + ['--run-dir', str(run / 'b'), '--max-examples', '12']) == 0
    s2 = json.loads((run / 'b' / 'run_summary.json').read_text())
    assert s2['resumed_from_step'] == 4 and s2['session'] == 1 and s2['final_examples'] == 12
    # a different architecture in the same --out is refused
    other = dict(TINY, bottleneck_dim=32)
    bad = [a if a != json.dumps(TINY) else json.dumps(other) for a in common]
    with pytest.raises(SystemExit, match='different config'):
        tr.main(bad + ['--run-dir', str(run / 'c'), '--max-examples', '14'])


def test_ema_tracks_and_copies():
    m = torch.nn.Linear(2, 2)
    ema = tr.EMA(m, 0.5)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    m2 = torch.nn.Linear(2, 2)
    ema.copy_to(m2)
    assert torch.allclose(m2.weight, m.weight - 0.5)


# ---------------------------------------------------------------- P3: numpy pipeline == torch pipeline, export
def test_numpy_stft_matches_torch():
    from guitar_ear.separator import onnx_separate as osep
    x = np.random.default_rng(0).standard_normal(sd.CHUNK) * 0.1
    Xn = osep.stft(x)
    Xt = st.stft(torch.from_numpy(x[None]).float())[0].numpy()
    assert np.max(np.abs(Xn - Xt)) < 1e-3 * np.max(np.abs(Xt))
    Y = Xn * 0.5
    yn = osep.istft(Y, sd.CHUNK)
    yt = st.istft(torch.from_numpy(Y[None]).to(torch.complex64), sd.CHUNK)[0].numpy()
    assert np.max(np.abs(yn - yt)) < 1e-4


def test_export_checkpoint_and_onnx_pipeline_match_torch(tmp_path, cache):
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from guitar_ear.separator import export_checkpoint as ec
    from guitar_ear.separator import onnx_separate as osep
    from guitar_ear.separator.model import build_model
    cfg = tr.build_config(tr.parse_args(['--cache', 'x', '--out', 'x', '--run-dir', 'x',
                                         '--config-json', json.dumps(TINY)]))
    net = build_model(cfg, seed=3)
    ckpt = tmp_path / 'best.pt'
    torch.save({'ema': net.state_dict(), 'config': cfg.to_json(), 'step': 7, 'examples': 56}, ckpt)
    out = tmp_path / 'export'
    assert ec.main(['--checkpoint', str(ckpt), '--name', 'gsep-test', '--out-dir', str(out),
                    '--cache', str(cache), '--val-n', '2']) == 0
    rep = json.loads((out / 'export_report.json').read_text())
    assert rep['params'] > 0 and rep['checkpoint_meta']['examples'] == 56
    q = rep['quality']
    assert abs(q['fp32_vs_torch_sdri_db']) < 0.05      # numpy/ORT pipeline == training pipeline
    sums = (out / 'SHA256SUMS').read_text().split()
    assert sums[1] == 'gsep-test.fp32.onnx' and sums[3] == 'gsep-test.int8.onnx'
    card = (out / 'MODEL_CARD.md').read_text()
    assert 'CC BY 4.0' in card and 'CC BY-NC 4.0' in card and rep['licence'] == 'CC BY-NC 4.0'
    # end to end on a 44.1 kHz WAV through the CLI
    x = np.repeat(tone(330, 8.0), 2) * 0.5
    osep.write_pcm16(tmp_path / 'in.wav', x, 44100)
    assert osep.main(['--model', str(out / 'gsep-test.int8.onnx'), str(tmp_path / 'in.wav'), str(tmp_path / 'o.wav')]) == 0
    y, sr = osep.read_mono(tmp_path / 'o.wav')
    assert sr == 44100 and y.shape == x.shape and np.isfinite(y).all()

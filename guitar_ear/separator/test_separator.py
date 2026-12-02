"""Separator model tests. Torch/ONNX tests skip cleanly when those packages are missing.

    python -m pytest -v guitar_ear/separator
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from guitar_ear.separator import model as sepm  # noqa: E402


# ---------------------------------------------------------------- torch-free
def test_contract_constants():
    assert (sepm.SAMPLE_RATE, sepm.N_FFT, sepm.HOP, sepm.N_BINS) == (22050, 2048, 512, 1024)
    assert sepm.CHUNK_SAMPLES == 132096 and sepm.N_FRAMES == 259


def test_plan_preset_matches_section_3_2():
    cfg = sepm.get_config('c')
    assert cfg.in_channels == 8 and cfg.band_bins == 256
    assert cfg.enc_channels == (24, 32, 48, 64)
    assert cfg.bottleneck_dim == 96 and cfg.n_heads == 4 and cfg.n_dual_path == 2
    assert cfg.tdf_bf == 8 and cfg.freq_module == 'gru'
    assert cfg.level_freqs == (256, 128, 64, 32) and cfg.bottleneck_freqs == 16


def test_analytic_param_count_in_plan_budget():
    for name in ('c', 'c_ftx'):
        params = sepm.analytic_counts(sepm.get_config(name))['params']
        assert 2_000_000 <= params <= 3_000_000, (name, params)
        assert params * 4 / 1e6 <= 12.0          # plan: <= 12 MB fp32


def test_c_small_meets_mac_budget():
    assert sepm.analytic_counts(sepm.get_config('c_small'))['gmac_per_audio_second'] <= 1.0


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        sepm.SeparatorConfig(freq_module='lstm')
    with pytest.raises(ValueError):
        sepm.SeparatorConfig(blocks_per_level=(1, 1))
    with pytest.raises(ValueError):
        sepm.get_config('nope')


# ---------------------------------------------------------------- torch
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason='torch not installed')


@needs_torch
@pytest.mark.parametrize('name', sorted(sepm.PRESETS))
def test_forward_shapes(name):
    net = sepm.build_model(name, seed=1).eval()
    x = torch.randn(1, 2, 1024, 259)
    with torch.inference_mode():
        mask, presence, ptf = net(x)
    assert mask.shape == (1, 2, 1024, 259)
    assert presence.shape == (1, 259)
    assert ptf.shape == (1, 128, 259)
    assert float(mask.abs().max()) <= 2.0
    assert torch.isfinite(mask).all() and torch.isfinite(presence).all()


@needs_torch
@pytest.mark.parametrize('name', sorted(sepm.PRESETS))
def test_torch_params_equal_analytic(name):
    cfg = sepm.get_config(name)
    assert sepm.count_parameters(sepm.build_model(cfg)) == sepm.analytic_counts(cfg)['params']


@needs_torch
def test_c_param_count_in_range():
    n = sepm.count_parameters(sepm.build_model('c'))
    assert 2_000_000 <= n <= 3_000_000


@needs_torch
def test_seeded_init_is_deterministic():
    a = sepm.build_model('c_small', seed=7).state_dict()
    b = sepm.build_model('c_small', seed=7).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@needs_torch
def test_export_is_deterministic(tmp_path):
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from guitar_ear.separator import export_onnx

    shas = []
    for run in ('a', 'b'):
        out = tmp_path / run
        report = export_onnx.main(['--variant', 'c_small', '--out-dir', str(out)])
        row = report['variants'][0]
        assert row['params_torch'] == row['params_analytic']
        assert row['input'] == {'spec': [1, 2, 1024, 259]}
        assert row['outputs']['mask'] == [1, 2, 1024, 259]
        assert row['opset'] >= 17
        assert 'STFT' not in row['fp32']['op_types']
        assert row['fp32']['mb'] <= 15 and row['int8']['mb'] <= row['fp32']['mb']
        shas.append((_sha(out / 'sep-c_small.fp32.onnx'), _sha(out / 'sep-c_small.int8.onnx')))
    assert shas[0] == shas[1]

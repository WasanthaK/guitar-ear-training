"""Chunking contract v1 (numpy only): python -m pytest guitar_ear/separator/test_chunking.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from guitar_ear.separator import chunking as ch  # noqa: E402

FIXTURE = REPO_ROOT / 'bench' / 'separator' / 'test' / 'fixtures' / 'chunking_v1.json'


def test_constants_match_plan():
    assert ch.CHUNK == 132096 == 258 * 512
    assert ch.OVERLAP == 33024 and ch.HOP == 99072
    assert ch.HOP + ch.OVERLAP == ch.CHUNK


def test_ninety_seconds_is_21_chunks():
    p = ch.plan_chunks(22050 * 90)
    assert p.n_chunks == 21
    assert p.pad_left == ch.OVERLAP and p.pad_right >= ch.OVERLAP
    assert p.padded_len == p.n + p.pad_left + p.pad_right == p.starts[-1] + ch.CHUNK
    assert p.model_input_seconds() == pytest.approx(125.8, abs=0.1)


@pytest.mark.parametrize('n', [1, 7, 1000, 66048, 132096, 132097, 250000, 661500])
def test_plan_invariants(n):
    p = ch.plan_chunks(n)
    assert p.pad_right >= ch.OVERLAP
    # one chunk fewer would not cover the signal plus the right overlap
    assert (p.n_chunks - 1) * ch.HOP + ch.CHUNK >= n + 2 * ch.OVERLAP
    if p.n_chunks > 1:
        assert (p.n_chunks - 2) * ch.HOP + ch.CHUNK < n + 2 * ch.OVERLAP


def test_weights_sum_to_one_inside_signal():
    n = 22050 * 20 + 123
    p = ch.plan_chunks(n)
    w = ch.crossfade_weights()
    wsum = np.zeros(p.padded_len)
    for s in p.starts:
        wsum[s:s + ch.CHUNK] += w
    np.testing.assert_allclose(wsum[p.pad_left:p.pad_left + n], 1.0, atol=1e-12)


def test_reflect_pad_matches_numpy():
    x = np.random.default_rng(0).standard_normal(5000)
    np.testing.assert_array_equal(ch.reflect_pad(x, 300, 400), np.pad(x, (300, 400), mode='reflect'))


@pytest.mark.parametrize('n', [1, 1000, 132096, 22050 * 13 + 5])
def test_identity_reconstructs_exactly(n):
    x = np.random.default_rng(n).standard_normal(n)
    y = ch.overlap_add(x, lambda c, k: c)
    np.testing.assert_allclose(y, x, atol=1e-12)


def test_per_chunk_gain_crossfades_linearly():
    n = 22050 * 15
    x = np.ones(n)
    y = ch.overlap_add(x, lambda c, k: c * (k + 1))
    p = ch.plan_chunks(n)
    assert np.all(np.diff(y) >= -1e-12)           # monotone ramp between chunk gains
    assert y[0] == pytest.approx(1.0) and y[-1] <= p.n_chunks + 1e-9
    # middle of chunk 1 (outside every overlap) is exactly gain 2
    mid = p.starts[1] + ch.CHUNK // 2 - p.pad_left
    assert y[mid] == pytest.approx(2.0)


def test_fixture_is_current():
    """The JS test reads the same fixture; regenerate with `python guitar_ear/separator/chunking.py`."""
    assert json.loads(FIXTURE.read_text(encoding='utf-8')) == ch.fixture()

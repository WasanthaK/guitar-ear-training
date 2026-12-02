"""Chunking contract v1 for the separator (docs/SEPARATOR_PLAN.md section 7.3). numpy only.

Shared by Python (later `separate_onnx.py`) and JS (bench/separator/chunking.mjs, later the
product). The two implementations are checked against the same fixture,
bench/separator/test/fixtures/chunking_v1.json.

    chunk   = 132,096 samples (258 hops of 512 at 22.05 kHz, 5.99 s)
    overlap =  33,024 samples (25 %), hop = 99,072 samples
    padding = reflect, `overlap` samples on the left, and on the right enough to complete the
              last chunk (always >= overlap)
    weights = linear cross-fade: ramp up over the first `overlap` samples, (n + 0.5) / overlap,
              ramp down over the last `overlap`, so overlapping ramps sum to exactly 1; the
              outer ramps fall entirely inside the padding
    output  = sum_k w * y_k, divided by sum_k w (a no-op inside the signal, kept for safety),
              cropped back to the input length
    The per-chunk RMS scaling of the model input is undone on the output by the caller
    (the mask is applied to the unscaled spectrum).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

CHUNK = 132096
OVERLAP = CHUNK // 4          # 33,024
HOP = CHUNK - OVERLAP         # 99,072
CONTRACT = 'sep-chunking-v1'


@dataclass(frozen=True)
class ChunkPlan:
    n: int
    chunk: int
    hop: int
    overlap: int
    n_chunks: int
    pad_left: int
    pad_right: int
    padded_len: int

    @property
    def starts(self) -> list[int]:
        return [k * self.hop for k in range(self.n_chunks)]

    def model_input_seconds(self, sample_rate: int = 22050) -> float:
        return self.n_chunks * self.chunk / sample_rate


def plan_chunks(n: int, chunk: int = CHUNK, overlap: int = OVERLAP) -> ChunkPlan:
    if n < 1:
        raise ValueError('signal must have at least one sample')
    if not 0 <= overlap < chunk:
        raise ValueError('need 0 <= overlap < chunk')
    hop = chunk - overlap
    pad_left = overlap
    n_chunks = max(1, math.ceil((n + 2 * overlap - chunk) / hop) + 1)
    padded_len = (n_chunks - 1) * hop + chunk
    pad_right = padded_len - n - pad_left
    return ChunkPlan(n, chunk, hop, overlap, n_chunks, pad_left, pad_right, padded_len)


def reflect_index(i: int, length: int) -> int:
    """numpy 'reflect' (edge not repeated), folded repeatedly for pads longer than the signal."""
    if length == 1:
        return 0
    period = 2 * length - 2
    i = abs(i) % period
    return period - i if i >= length else i


def reflect_pad(x: np.ndarray, left: int, right: int) -> np.ndarray:
    n = x.shape[0]
    idx = np.arange(-left, n + right, dtype=np.int64)
    if n == 1:
        return x[np.zeros_like(idx)]
    period = 2 * n - 2
    idx = np.abs(idx) % period
    idx = np.where(idx >= n, period - idx, idx)
    return x[idx]


def crossfade_weights(chunk: int = CHUNK, overlap: int = OVERLAP) -> np.ndarray:
    w = np.ones(chunk, dtype=np.float64)
    if overlap:
        ramp = (np.arange(overlap, dtype=np.float64) + 0.5) / overlap
        w[:overlap] = ramp
        w[chunk - overlap:] = ramp[::-1]
    return w


def overlap_add(x: np.ndarray, process: Callable[[np.ndarray, int], np.ndarray],
                chunk: int = CHUNK, overlap: int = OVERLAP) -> np.ndarray:
    """Run `process(chunk_samples, k)` on every chunk and cross-fade the results."""
    x = np.asarray(x, dtype=np.float64)
    plan = plan_chunks(x.shape[0], chunk, overlap)
    padded = reflect_pad(x, plan.pad_left, plan.pad_right)
    w = crossfade_weights(chunk, overlap)
    acc = np.zeros(plan.padded_len, dtype=np.float64)
    wsum = np.zeros(plan.padded_len, dtype=np.float64)
    for k, s in enumerate(plan.starts):
        y = np.asarray(process(padded[s:s + chunk], k), dtype=np.float64)
        if y.shape != (chunk,):
            raise ValueError(f'process returned shape {y.shape}, expected ({chunk},)')
        acc[s:s + chunk] += w * y
        wsum[s:s + chunk] += w
    sl = slice(plan.pad_left, plan.pad_left + plan.n)
    return acc[sl] / np.maximum(wsum[sl], 1e-12)


def chunk_rms(x: np.ndarray, floor: float = 1e-5) -> float:
    return max(float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))), floor)


def fixture() -> dict:
    """Numbers both implementations must reproduce (bench/separator/test/fixtures/chunking_v1.json)."""
    w = crossfade_weights()
    cases = []
    for n in (1, 2, 1000, CHUNK - 2 * OVERLAP, CHUNK, CHUNK + 1, 22050 * 30, 22050 * 90):
        p = plan_chunks(n)
        cases.append({'n': n, 'n_chunks': p.n_chunks, 'pad_left': p.pad_left,
                      'pad_right': p.pad_right, 'padded_len': p.padded_len,
                      'last_start': p.starts[-1]})
    small = np.arange(5, dtype=np.float64)
    return {
        'contract': CONTRACT, 'chunk': CHUNK, 'overlap': OVERLAP, 'hop': HOP,
        'cases': cases,
        'weights_at': {str(i): float(w[i]) for i in (0, 1, OVERLAP - 1, OVERLAP, HOP - 1, HOP,
                                                      CHUNK - 1)},
        'reflect_pad_small': {'x': small.tolist(), 'left': 7, 'right': 6,
                              'y': reflect_pad(small, 7, 6).tolist()},
    }


if __name__ == '__main__':
    import json
    print(json.dumps(fixture(), indent=2))

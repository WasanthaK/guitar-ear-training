"""Fixed separation-quality sets and metrics (docs/SEPARATOR_PLAN.md 5.1). numpy only.

    sep-val-slakh  Slakh `validation`, N x 5.99 s guitar-active excerpts, native mixes (guitar
                   group + the same track's backing groups, no augmentation), seed 20261202.
                   Used for checkpointing and curves.
    sep-leak       Slakh `validation` excerpts with the guitar group removed, labelled by the
                   dominant backing group (keys / bass / synth_lead / other / drums).
                   Leakage = 20 log10(output RMS / input RMS) per class; target <= -15 dB.

`sep-dev-gs` (eval-v1 dev mixes rebuilt with build_eval_sets) needs BabySlakh at 44.1 kHz and
is added in P3, before the first checkpoint choice that counts.

Metrics: uSDR = 10 log10(sum s^2 / sum (s - s_hat)^2) per clip; SDRi = uSDR(estimate) -
uSDR(mixture as the estimate). Reported as clip means.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from guitar_ear.separator.data import (ACTIVE_RMS, BACKING, BLOCK, CHUNK, GROUPS, AudioReader,
                                       SepSources, rms)

VAL_SEED = 20261202
LEAK_CLASSES = ('keys', 'bass', 'synth_lead', 'other', 'drums')


@dataclass
class EvalSet:
    name: str
    mix: np.ndarray          # float32 [N, CHUNK]
    target: np.ndarray       # float32 [N, CHUNK] (zeros for sep-leak)
    labels: list[str]        # per clip: track id (+ class for sep-leak)

    def __len__(self) -> int:
        return int(self.mix.shape[0])


def usdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-row uSDR in dB for [N, T] arrays."""
    ref = np.asarray(ref, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    num = np.sum(ref ** 2, axis=-1) + eps
    den = np.sum((ref - est) ** 2, axis=-1) + eps
    return 10.0 * np.log10(num / den)


def sdr_report(mix: np.ndarray, target: np.ndarray, est: np.ndarray) -> dict:
    s_est = usdr(target, est)
    s_mix = usdr(target, mix)
    return {'usdr_db': float(np.mean(s_est)), 'sdri_db': float(np.mean(s_est - s_mix)),
            'usdr_mix_db': float(np.mean(s_mix)), 'clips': int(len(s_est))}


def leak_report(mix: np.ndarray, est: np.ndarray, labels: list[str]) -> dict:
    out: dict[str, dict] = {}
    db = 20.0 * np.log10((np.sqrt(np.mean(np.asarray(est, np.float64) ** 2, axis=1)) + 1e-9) /
                         (np.sqrt(np.mean(np.asarray(mix, np.float64) ** 2, axis=1)) + 1e-9))
    classes = [lab.split(':')[-1] for lab in labels]
    for c in LEAK_CLASSES:
        sel = [i for i, k in enumerate(classes) if k == c]
        if sel:
            out[c] = {'leak_db': float(np.mean(db[sel])), 'clips': len(sel)}
    out['all'] = {'leak_db': float(np.mean(db)) if len(db) else 0.0, 'clips': int(len(db))}
    return out


def _excerpts(src: SepSources, n: int, seed: int, attr: str) -> list[tuple[int, int]]:
    """n (track index, start sample) pairs, spread over tracks: round-robin over a shuffled
    track order, one random qualifying window per visit. Deterministic for a given cache."""
    rng = np.random.default_rng(seed)
    tracks = [i for i, t in enumerate(src.slakh) if getattr(t, attr).size]
    if not tracks:
        return []
    order = list(rng.permutation(tracks))
    out: list[tuple[int, int]] = []
    used: set[tuple[int, int]] = set()
    k = 0
    while len(out) < n and k < 50 * n:
        i = int(order[k % len(order)])
        t = src.slakh[i]
        starts = getattr(t, attr)
        b = int(starts[rng.integers(0, starts.size)])
        k += 1
        if (i, b) in used:
            continue
        used.add((i, b))
        out.append((i, int(min(b * BLOCK, max(0, t.samples - CHUNK)))))
    return out


def build_val_slakh(cache: Path, n: int = 300, seed: int = VAL_SEED,
                    sources: SepSources | None = None) -> EvalSet:
    src = sources or SepSources.load(cache, slakh_split='validation', file_split='val')
    reader = AudioReader(Path(cache))
    pairs = _excerpts(src, n, seed, 'guitar_starts')
    mix = np.zeros((len(pairs), CHUNK), np.float32)
    tgt = np.zeros((len(pairs), CHUNK), np.float32)
    labels = []
    for j, (i, s) in enumerate(pairs):
        t = src.slakh[i]
        g = reader.read(t.group_path('guitar'), s, CHUNK)
        b = sum((reader.read(t.group_path(x), s, CHUNK) for x in BACKING if x in t.groups),
                np.zeros(CHUNK, np.float32))
        tgt[j], mix[j] = g, g + b
        labels.append(f'{t.dir.rsplit("/", 1)[-1]}@{s}')
    return EvalSet('sep-val-slakh', mix, tgt, labels)


def build_leak(cache: Path, n: int = 200, seed: int = VAL_SEED + 1,
               sources: SepSources | None = None) -> EvalSet:
    src = sources or SepSources.load(cache, slakh_split='validation', file_split='val')
    reader = AudioReader(Path(cache))
    pairs = _excerpts(src, n, seed, 'backing_starts')
    mix = np.zeros((len(pairs), CHUNK), np.float32)
    labels = []
    for j, (i, s) in enumerate(pairs):
        t = src.slakh[i]
        parts = {x: reader.read(t.group_path(x), s, CHUNK) for x in BACKING if x in t.groups}
        mix[j] = sum(parts.values(), np.zeros(CHUNK, np.float32))
        dom = max(parts, key=lambda x: rms(parts[x])) if parts else 'other'
        labels.append(f'{t.dir.rsplit("/", 1)[-1]}@{s}:{dom}')
    return EvalSet('sep-leak', mix, np.zeros_like(mix), labels)


def guitar_active_fraction(target: np.ndarray) -> float:
    """Share of 1 s blocks with target RMS above -40 dBFS (sanity number for reports)."""
    n = target.shape[-1] // BLOCK
    blocks = target[..., : n * BLOCK].reshape(*target.shape[:-1], n, BLOCK)
    return float(np.mean(np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=-1)) >= ACTIVE_RMS))


__all__ = ['EvalSet', 'build_val_slakh', 'build_leak', 'usdr', 'sdr_report', 'leak_report',
           'guitar_active_fraction', 'GROUPS', 'VAL_SEED']

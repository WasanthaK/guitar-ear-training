"""Shared fixtures for the P2 separator tests: a tiny synthetic P0 cache (FLAC via soundfile or ffmpeg)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'guitar_ear'))

SR = 22050  # = data.SR (data needs scipy; imported lazily so P1-only environments still collect)
TINY = {'enc_channels': [4, 4, 4, 4], 'bottleneck_dim': 16, 'n_heads': 2, 'blocks_per_level': [1, 1, 1, 1],
        'tfc_layers': 1, 'n_dual_path': 1, 'freq_module': 'transformer', 'presence_tf_bins': 0}


def tone(freq, seconds, amp=0.2, gate=None):
    t = np.arange(int(seconds * SR)) / SR
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if gate is not None:  # silence [a, b) seconds
        a, b = gate
        x[int(a * SR):int(b * SR)] = 0.0
    return x


def add_slakh(cache: Path, split: str, tid: str, seconds: float = 10.0, guitar: bool = True, seed: int = 0):
    import prepare_sep_cache as psc
    rng = np.random.default_rng(seed)
    d = cache / 'slakh' / split / tid
    groups = {
        'bass': tone(110 + seed, seconds, 0.2), 'keys': tone(440 + seed, seconds, 0.1),
        'drums': (rng.standard_normal(int(seconds * SR)) * 0.05).astype(np.float32),
    }
    if guitar:
        groups['guitar'] = tone(330 + seed, seconds, 0.2, gate=(7.0, 8.5))
    rows = []
    for g in psc.GROUPS:
        x = groups.get(g)
        if x is not None:
            psc.write_flac(d / f'{g}.flac', x)
        rows.append(psc.block_rms(x) if x is not None else np.zeros(int(np.ceil(seconds)), np.float32))
    np.save(d / 'activity.npy', np.stack(rows).astype(np.float32))
    return {'source': 'Slakh2100-redux', 'split': split, 'track_id': tid, 'uuid': f'u-{tid}',
            'dir': f'slakh/{split}/{tid}', 'groups': [g for g in psc.GROUPS if g in groups],
            'activity': f'slakh/{split}/{tid}/activity.npy', 'samples': int(seconds * SR)}


def add_file(cache: Path, source_dir: str, split: str, name: str, x: np.ndarray, extra: dict):
    import prepare_sep_cache as psc
    p = cache / source_dir / split / f'{name}.flac'
    psc.write_flac(p, x)
    np.save(p.with_name(name + '.rms.npy'), psc.block_rms(x))
    row = {'split': split, 'id': name, 'audio': f'{source_dir}/{split}/{name}.flac',
           'rms': f'{source_dir}/{split}/{name}.rms.npy', 'samples': int(x.size)}
    row.update(extra)
    return row


def write_index(cache: Path, name: str, rows):
    (cache / 'index').mkdir(parents=True, exist_ok=True)
    (cache / 'index' / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


@pytest.fixture(scope='module')
def cache(tmp_path_factory):
    c = tmp_path_factory.mktemp('cache22k')
    write_index(c, 'slakh_train', [add_slakh(c, 'train', f'Track0010{i}', seed=i) for i in range(3)] +
                [add_slakh(c, 'train', 'Track00109', guitar=False, seed=9)])
    write_index(c, 'slakh_validation', [add_slakh(c, 'validation', f'Track0020{i}', seed=10 + i) for i in range(2)])
    write_index(c, 'guitarset_train', [add_file(c, 'guitarset', 'train', '00_BN1-129-Eb_comp', tone(196, 9.0),
                                                {'source': 'GuitarSet', 'player': '00'})])
    write_index(c, 'guitarset_val', [add_file(c, 'guitarset', 'val', '04_BN1-129-Eb_comp', tone(200, 9.0),
                                              {'source': 'GuitarSet', 'player': '04'})])
    write_index(c, 'techs_train', [add_file(c, 'techs', 'train', 'P1_x', tone(247, 9.0), {'source': 'Guitar-TECHS',
                                                                                          'channel': 'di'})])
    write_index(c, 'nsynth_valid', [add_file(c, 'nsynth', 'valid', f'keyboard_{i}', tone(300 + 50 * i, 4.0),
                                             {'source': 'NSynth', 'family': 'keyboard'}) for i in range(3)])
    return c



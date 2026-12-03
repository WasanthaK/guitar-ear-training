"""Build the 22.05 kHz mono FLAC cache for the guitar separator (docs/SEPARATOR_PLAN.md 2, phase P0).

Sources and what is written under ``<data-root>/cache22k``:

- **Slakh2100-redux** (tar.gz streamed with ``tarfile`` mode ``r|*``; never fully extracted).
  Per track: ``slakh/<split>/<TrackXXXXX>/{guitar,bass,keys,drums,other,synth_lead}.flac``
  (group submixes, only groups present), ``activity.npy`` (float32 [6, n_blocks], RMS per
  group in 1 s blocks, rows in ``GROUPS`` order) and ``done.json`` (written last = done marker).
- **GuitarSet** mono mic, players 00-03 -> ``train``, 04 -> ``val``. Player 05 is never read
  (``assert_not_held_out``).
- **Guitar-TECHS** amp mic, exo mic and DI WAVs read one at a time from the zips;
  85/15 train/val per recording by ``stable_int``.
- **NSynth** valid/test non-guitar notes (families in ``NSYNTH_FAMILIES``).

Then ``index/*.jsonl`` (paths relative to cache22k, POSIX separators) and ``DATA_REPORT.json``
(gate G0: leakage checks, hours, counts, exclusions, disk, index checksums).

Leakage guards (plan 2.2), enforced in code:
1. ``EXCLUDED_TRACKS`` = Track00018-20 (eval-v1 backing) are skipped by ID in every split; with
   ``--babyslakh`` the eval pool is recomputed with ``build_eval_sets.babyslakh_pool`` and must
   equal ``EXCLUDED_TRACKS``, and Slakh tracks sharing a Lakh MIDI UUID with a pool track are
   excluded too. The directory each excluded track was found in is logged; the run fails if
   any excluded track appears in any index.
2. GuitarSet player 05 is asserted absent from every row.
3. ``omitted/`` is skipped; tracks whose Lakh MIDI UUID repeats are deduplicated
   (kept in the most held-out split: test > validation > train; lowest track ID within a split).

Resumable: every item has an atomically written done marker; reruns skip finished items. Safe
to stop at any point. Memory is bounded: one track (or file) per worker.

Usage (PowerShell, PC runner; every path is an argument):
    & $Py guitar_ear\\prepare_sep_cache.py --data-root D:\\guitar-ear-sep `
        --guitarset C:\\guitar-ear-data\\GuitarSet --nsynth C:\\guitar-ear-data\\NSynth `
        --babyslakh C:\\guitar-ear-data\\BabySlakh --forbid-write-under C:\\guitar-ear-data --workers 6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator

import numpy as np
from scipy.signal import resample_poly

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from prepare_guitarset import KNOWN_BAD_TIMINGS, split_for_track  # noqa: E402
from prepare_phase2c_mixes import stable_int  # noqa: E402
from prepare_phase2d_babyslakh import parse_stem_classes  # noqa: E402

try:  # optional; ffmpeg is the fallback for decode and encode
    import soundfile as _sf  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    _sf = None

try:
    import yaml as _yaml  # type: ignore
except Exception:  # pragma: no cover
    _yaml = None


SPEC = 'sep-cache-v1'
SR_OUT = 22050
BLOCK_SECONDS = 1.0
GROUPS = ('guitar', 'bass', 'keys', 'drums', 'other', 'synth_lead')
ACTIVE_DBFS = (-60.0, -40.0)          # guitar-active thresholds reported (block RMS, dBFS)
PEAK_LIMIT = 0.999                    # int16 FLAC: scale a track's groups together if a submix exceeds this

EXCLUDED_TRACKS = frozenset({'Track00018', 'Track00019', 'Track00020'})  # eval-v1 backing (plan 2.2.1)
SLAKH_SPLITS = ('train', 'validation', 'test')
SLAKH_DIRS = frozenset(SLAKH_SPLITS) | {'omitted'}
SLAKH_SPLIT_PRIORITY = {'test': 0, 'validation': 1, 'train': 2}  # dedup keeps the most held-out copy
SLAKH_TAR_NAME = 'slakh2100_flac_redux.tar.gz'
SLAKH_MD5 = 'f4b71b6c45ac9b506f59788456b3f0c4'
TRACK_RE = re.compile(r'^Track\d{5}$')
STEM_RE = re.compile(r'^S\d{2,3}\.(flac|wav)$', re.IGNORECASE)

HELD_OUT_PLAYER = '05'
GUITARSET_PLAYERS = {'train': ('00', '01', '02', '03'), 'val': ('04',)}
EXPECTED_GUITARSET = {'train': 240, 'val': 60 - len(KNOWN_BAD_TIMINGS)}

TECHS_VAL_PERCENT = 15
TECHS_CHANNELS_CACHED = ('amp', 'exo', 'di')    # plan 2.3: amp mic, exo mic, DI (ego not used)
TECHS_TOKENS = {
    'ego': ('ego', 'egocentric'),
    'exo': ('exo', 'exocentric'),
    'di': ('di', 'directinput', 'direct', 'dry'),
    'amp': ('amp', 'ampmic', 'micamp', 'amplifier', 'cab'),
}
NSYNTH_SPLITS = ('valid', 'test')
NSYNTH_FAMILIES = frozenset({'keyboard', 'mallet', 'organ', 'bass', 'string', 'synth_lead', 'brass', 'reed'})

# GM program families (0-based program numbers, 8 per family) -> group. Used only when a
# stem has no usable inst_class; inst_class is the primary key (as in parse_stem_classes).
PROGRAM_FAMILY_GROUP = {0: 'keys', 1: 'keys', 2: 'keys', 3: 'guitar', 4: 'bass', 10: 'synth_lead'}
CLASS_GROUP = {
    'guitar': 'guitar', 'bass': 'bass', 'piano': 'keys', 'chromatic percussion': 'keys',
    'organ': 'keys', 'synth lead': 'synth_lead', 'drums': 'drums',
}


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Leakage guards
# ---------------------------------------------------------------------------

def assert_not_held_out(stem: str) -> None:
    """GuitarSet player 05 is held out (EVALUATION 1.3): never cached, never indexed."""
    name = PurePosixPath(str(stem).replace('\\', '/')).name
    if name.startswith(HELD_OUT_PLAYER + '_'):
        raise AssertionError(f'GuitarSet player {HELD_OUT_PLAYER} is held out and must never be cached: {stem}')


def guitarset_split(stem: str) -> str | None:
    """train / val, or None for the held-out player (which callers must skip)."""
    split = split_for_track(stem)
    if split == 'test':
        return None
    player = stem.split('_', 1)[0]
    if player not in GUITARSET_PLAYERS[split]:
        raise ValueError(f'unexpected GuitarSet player {player!r} in {stem}')
    return split


# ---------------------------------------------------------------------------
# Slakh metadata and stem grouping
# ---------------------------------------------------------------------------

def _scalar(text: str) -> Any:
    v = text.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
        return v[1:-1]
    low = v.lower()
    if low in ('true', 'yes'):
        return True
    if low in ('false', 'no'):
        return False
    if low in ('null', '~', ''):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _parse_metadata_fallback(text: str) -> dict:
    """Minimal parser for the Slakh metadata.yaml layout (used only without PyYAML)."""
    out: dict[str, Any] = {}
    stems: dict[str, dict] = {}
    in_stems = False
    current: str | None = None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith('#'):
            continue
        if not raw.startswith(' '):
            in_stems = raw.strip() == 'stems:'
            current = None
            if not in_stems and ':' in raw:
                key, _, value = raw.partition(':')
                out[key.strip()] = _scalar(value)
            continue
        if not in_stems:
            continue
        m = re.match(r'^\s{2}(S\d+):\s*$', raw)
        if m:
            current = m.group(1)
            stems[current] = {}
            continue
        m = re.match(r'^\s{4,}([A-Za-z_]+):\s*(.*)$', raw)
        if m and current:
            stems[current][m.group(1)] = _scalar(m.group(2))
    out['stems'] = stems
    return out


def parse_metadata(text: str) -> dict:
    data = _yaml.safe_load(text) if _yaml is not None else _parse_metadata_fallback(text)
    if not isinstance(data, dict) or not isinstance(data.get('stems'), dict) or not data['stems']:
        raise ValueError('metadata.yaml has no stems mapping')
    return data


def group_for_program(program: int) -> str:
    return PROGRAM_FAMILY_GROUP.get(int(program) // 8, 'other')


def stem_group(info: dict) -> str:
    """Group for one Slakh stem: drums flag first, then inst_class, then GM program number."""
    if info.get('is_drum') in (True, 'true', 'True', 1):
        return 'drums'
    cls = str(info.get('inst_class') or '').strip().lower()
    if cls:
        return CLASS_GROUP.get(cls, 'other')
    program = info.get('program_num')
    if program is not None:
        try:
            return group_for_program(int(program))
        except (TypeError, ValueError):
            pass
    return 'other'


def group_stems(stems: dict[str, dict]) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """({group: [stem ids]}, [not rendered ids], [inst_class vs program family disagreements])."""
    groups: dict[str, list[str]] = {g: [] for g in GROUPS}
    not_rendered: list[str] = []
    mismatch: list[str] = []
    for sid in sorted(stems):
        info = stems[sid] or {}
        if info.get('audio_rendered') is False:
            not_rendered.append(sid)
            continue
        group = stem_group(info)
        groups[group].append(sid)
        if group != 'drums' and info.get('inst_class') and info.get('program_num') is not None:
            try:
                if group_for_program(int(info['program_num'])) != group and group in ('guitar', 'bass', 'keys', 'synth_lead'):
                    mismatch.append(sid)
            except (TypeError, ValueError):
                pass
    return groups, not_rendered, mismatch


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------

def _ffprobe_rate(path: Path) -> int | None:
    exe = shutil.which('ffprobe')
    if not exe:
        return None
    out = subprocess.run([exe, '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=sample_rate',
                          '-of', 'csv=p=0', str(path)], check=True, stdout=subprocess.PIPE, text=True).stdout
    return int(out.strip().splitlines()[0]) if out.strip() else None


def decode_audio(path: Path, expected_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Mono float32 at the file's native rate (soundfile, else ffmpeg)."""
    if _sf is not None:
        data, sr = _sf.read(str(path), dtype='float32', always_2d=True)
        return data.mean(axis=1).astype(np.float32, copy=False), int(sr)
    sr = _ffprobe_rate(path) or expected_sr
    if sr is None:
        raise RuntimeError(f'cannot determine sample rate of {path} (no soundfile, no ffprobe)')
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-f', 'f32le', '-acodec', 'pcm_f32le',
           '-ac', '1', '-ar', str(sr), 'pipe:1']
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    return np.frombuffer(proc.stdout, dtype='<f4').astype(np.float32), int(sr)


def to_22k(x: np.ndarray, sr: int) -> np.ndarray:
    """Polyphase resample to 22.05 kHz (44.1 kHz -> resample_poly(x, 1, 2), as in plan 2.3)."""
    if sr == SR_OUT:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(sr), SR_OUT)
    return resample_poly(x, SR_OUT // g, int(sr) // g).astype(np.float32)


def expected_resampled_length(n: int, sr: int) -> int:
    g = math.gcd(int(sr), SR_OUT)
    up, down = SR_OUT // g, int(sr) // g
    return -(-n * up // down)


def write_flac(path: Path, x: np.ndarray, sr: int = SR_OUT) -> None:
    """Atomic mono 16-bit FLAC write (soundfile, else ffmpeg)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.part.flac')
    pcm = np.round(np.clip(x, -1.0, 32767 / 32768) * 32768.0).astype('<i2')
    if _sf is not None:
        _sf.write(str(tmp), pcm, sr, subtype='PCM_16', format='FLAC')
    else:
        cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 's16le', '-ar', str(sr), '-ac', '1', '-i', 'pipe:0',
               '-c:a', 'flac', str(tmp)]
        subprocess.run(cmd, check=True, input=pcm.tobytes())
    os.replace(tmp, path)


def block_rms(x: np.ndarray, block: int = int(SR_OUT * BLOCK_SECONDS)) -> np.ndarray:
    """RMS of each `block`-sample block (last partial block uses its own length)."""
    n = int(x.size)
    nb = max(1, -(-n // block))
    padded = np.zeros(nb * block, dtype=np.float64)
    padded[:n] = x
    sums = np.square(padded).reshape(nb, block).sum(axis=1)
    counts = np.full(nb, block, dtype=np.float64)
    if n % block:
        counts[-1] = n % block
    if n == 0:
        counts[-1] = 1
    return np.sqrt(sums / counts).astype(np.float32)


def active_seconds(rms: np.ndarray, n_samples: int, dbfs: float) -> float:
    block = int(SR_OUT * BLOCK_SECONDS)
    lengths = np.full(rms.size, block, dtype=np.float64)
    if rms.size and n_samples % block:
        lengths[-1] = n_samples % block
    return float(lengths[rms >= 10.0 ** (dbfs / 20.0)].sum() / SR_OUT)


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def _active_dict(rms: np.ndarray, n: int) -> dict[str, float]:
    return {f'{int(db)}dBFS': round(active_seconds(rms, n, db), 3) for db in ACTIVE_DBFS}


# ---------------------------------------------------------------------------
# Slakh: per-track worker
# ---------------------------------------------------------------------------

def process_slakh_track(spool: str, split: str, track_id: str, out_dir: str,
                        excluded_uuids: Iterable[str] = ()) -> dict:
    """Decode, group, resample and write one spooled track. Runs in a worker process."""
    spool_p, out_p = Path(spool), Path(out_dir)
    try:
        meta_path = spool_p / 'metadata.yaml'
        if not meta_path.exists():
            raise RuntimeError(f'{track_id}: metadata.yaml missing in archive')
        meta = parse_metadata(meta_path.read_text(encoding='utf-8'))
        uuid = str(meta.get('UUID') or '')
        if uuid and uuid in set(excluded_uuids):
            # Same Lakh MIDI as an eval-v1 backing track: excluded, no audio written.
            row = {'track_id': track_id, 'split': split, 'uuid': uuid, 'status': 'excluded_uuid'}
            _write_json_atomic(out_p / 'done.json', row)
            return row
        stems = meta['stems']
        # Reuse the repo's existing parser as a cross-check of the guitar/non-guitar rule.
        legacy = parse_stem_classes(meta_path)
        for sid, cls in legacy.items():
            if str((stems.get(sid) or {}).get('inst_class', '')).strip() != cls.strip():
                raise RuntimeError(f'{track_id}/{sid}: inst_class mismatch between parsers ({cls!r})')
        grouping, not_rendered, mismatch = group_stems(stems)
        files = {p.stem: p for p in (spool_p / 'stems').glob('*') if STEM_RE.match(p.name)}
        acc: dict[str, np.ndarray] = {}
        missing: list[str] = []
        source_sr: set[int] = set()
        for group in GROUPS:
            for sid in grouping[group]:
                path = files.get(sid)
                if path is None:
                    missing.append(sid)
                    continue
                x, sr = decode_audio(path, expected_sr=44100)
                source_sr.add(sr)
                y = to_22k(x, sr)
                del x
                cur = acc.get(group)
                if cur is None:
                    acc[group] = y
                else:
                    if y.size > cur.size:
                        cur = np.pad(cur, (0, y.size - cur.size))
                    cur[:y.size] += y
                    acc[group] = cur
        if not acc:
            raise RuntimeError(f'{track_id}: no decodable stems')
        n = max(a.size for a in acc.values())
        peak = max(float(np.max(np.abs(a))) if a.size else 0.0 for a in acc.values())
        gain = PEAK_LIMIT / peak if peak > PEAK_LIMIT else 1.0
        rms_rows = []
        for group in GROUPS:
            a = acc.get(group)
            if a is None:
                rms_rows.append(np.zeros(max(1, -(-n // SR_OUT)), dtype=np.float32))
                continue
            if a.size < n:
                a = np.pad(a, (0, n - a.size))
            if gain != 1.0:
                a = a * np.float32(gain)
            write_flac(out_p / f'{group}.flac', a)
            rms_rows.append(block_rms(a))
        activity = np.stack(rms_rows).astype(np.float32)
        tmp = out_p / 'activity.part.npy'
        np.save(tmp, activity)
        os.replace(tmp, out_p / 'activity.npy')
        row = {
            'track_id': track_id, 'split': split, 'uuid': uuid, 'status': 'ok',
            'samples': int(n), 'sample_rate': SR_OUT, 'seconds': round(n / SR_OUT, 3),
            'source_sample_rates': sorted(source_sr), 'gain': round(gain, 6),
            'groups_present': [g for g in GROUPS if g in acc],
            'stems_by_group': {g: grouping[g] for g in GROUPS if grouping[g]},
            'inst_class': {sid: (stems[sid] or {}).get('inst_class') for sid in sorted(stems)},
            'program_num': {sid: (stems[sid] or {}).get('program_num') for sid in sorted(stems)},
            'not_rendered': not_rendered, 'missing_stem_files': missing, 'class_program_mismatch': mismatch,
            'guitar_active_seconds': _active_dict(activity[0], n),
            'activity_shape': list(activity.shape),
        }
        _write_json_atomic(out_p / 'done.json', row)  # done marker, last
        return row
    finally:
        shutil.rmtree(spool_p, ignore_errors=True)


# ---------------------------------------------------------------------------
# Slakh: tar streaming
# ---------------------------------------------------------------------------

@dataclass
class SpooledTrack:
    split_dir: str
    track_id: str
    spool: Path | None  # None = skipped (not spooled)
    reason: str = ''


def classify_member(name: str) -> tuple[str, str, str] | None:
    """('train'|'validation'|'test'|'omitted', 'TrackXXXXX', path inside the track) or None."""
    parts = [p for p in PurePosixPath(name.replace('\\', '/')).parts if p not in ('', '.')]
    for i, part in enumerate(parts):
        if TRACK_RE.match(part):
            split_dir = parts[i - 1] if i > 0 else ''
            if split_dir not in SLAKH_DIRS:
                return None
            return split_dir, part, '/'.join(parts[i + 1:])
    return None


def slakh_out_dir(cache: Path, split: str, track_id: str) -> Path:
    return cache / 'slakh' / split / track_id


def _expected_stems(meta_path: Path) -> set[str] | None:
    """Stem ids the archive should contain for this track (rendered ones), or None if unreadable."""
    try:
        stems = parse_metadata(meta_path.read_text(encoding='utf-8')).get('stems') or {}
    except Exception:
        return None
    return {sid for sid, info in stems.items() if (info or {}).get('audio_rendered') is not False}


def iter_slakh_tar(tar_path: Path, spool_root: Path, decide: Callable[[str, str], str],
                   stats: Counter | None = None) -> Iterator[SpooledTrack]:
    """Stream the archive once; spool metadata.yaml + stems of each kept track, yield it when complete.

    `decide(split_dir, track_id)` returns '' to keep, or a skip reason; it is called once per track.
    The Slakh2100-redux archive does NOT keep a track's members together (e.g. metadata.yaml of a
    track can come long after its stems), so a track is yielded as soon as its metadata.yaml and every
    rendered stem it lists are spooled. Tracks still incomplete at the end of the archive are yielded
    then, and the worker reports what is missing (no done marker if metadata.yaml never arrived).
    """
    stats = stats if stats is not None else Counter()
    open_tracks: dict[str, SpooledTrack] = {}
    have: dict[str, set[str]] = {}
    expected: dict[str, set[str] | None] = {}
    finished: set[str] = set()
    last_key = ''

    def complete(key: str) -> bool:
        exp = expected.get(key)
        return exp is not None and exp <= have[key]

    with tarfile.open(tar_path, mode='r|*') as tf:
        for member in tf:
            info = classify_member(member.name)
            if info is None:
                continue
            split_dir, track_id, rel = info
            key = f'{split_dir}/{track_id}'
            if key != last_key:
                if key in open_tracks or key in finished:
                    stats['interleaved_returns'] += 1
                last_key = key
            if key in finished:
                if member.isfile() and (rel == 'metadata.yaml' or
                                        (rel.startswith('stems/') and STEM_RE.match(rel[len('stems/'):]))):
                    stats['late_members_ignored'] += 1
                    log(f'WARNING {key}: {rel} arrived after the track was complete; ignored')
                continue
            current = open_tracks.get(key)
            if current is None:
                reason = decide(split_dir, track_id)
                spool = None
                if not reason:
                    spool = spool_root / f'{split_dir}_{track_id}'
                    shutil.rmtree(spool, ignore_errors=True)
                    (spool / 'stems').mkdir(parents=True)
                current = SpooledTrack(split_dir, track_id, spool, reason)
                if spool is None:
                    finished.add(key)  # skipped: nothing to spool, later members are irrelevant
                    yield current
                    continue
                open_tracks[key] = current
                have[key] = set()
            if not member.isfile():
                continue
            if rel == 'metadata.yaml':
                dest = current.spool / 'metadata.yaml'
            elif rel.startswith('stems/') and STEM_RE.match(rel[len('stems/'):]):
                dest = current.spool / 'stems' / rel[len('stems/'):]
            else:
                continue  # mix.flac, MIDI/, all_src.mid: not needed
            src = tf.extractfile(member)
            if src is None:
                continue
            with dest.open('wb') as handle:
                shutil.copyfileobj(src, handle, 4 * 1024 * 1024)
            if rel == 'metadata.yaml':
                expected[key] = _expected_stems(dest)
            else:
                have[key].add(PurePosixPath(rel).stem)
            if complete(key):
                finished.add(key)
                yield open_tracks.pop(key)
        for key in list(open_tracks):
            stats['incomplete_at_end'] += 1
            log(f'WARNING {key}: incomplete at end of archive (metadata.yaml '
                f'{"present" if key in expected else "missing"}); processing what arrived')
            finished.add(key)
            yield open_tracks.pop(key)


def run_pool(tasks: Iterable[tuple[Callable, tuple]], workers: int, on_result: Callable[[Any], None],
             on_error: Callable[[tuple, BaseException], None]) -> None:
    """Run (fn, args) tasks with at most 2 * workers in flight. workers <= 1 runs inline."""
    if workers <= 1:
        for fn, args in tasks:
            try:
                on_result(fn(*args))
            except Exception as exc:  # keep going; the item has no done marker and is retried next run
                on_error(args, exc)
        return
    in_flight: dict[Future, tuple] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def drain(block_until: int) -> None:
            while len(in_flight) > block_until:
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                for fut in done:
                    args = in_flight.pop(fut)
                    try:
                        on_result(fut.result())
                    except Exception as exc:
                        on_error(args, exc)
        for fn, args in tasks:
            in_flight[pool.submit(fn, *args)] = args
            drain(2 * workers - 1)
        drain(0)


def load_stream_state(cache: Path) -> dict:
    path = cache / 'slakh' / '_stream_state.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {}


def prepare_slakh(tar_path: Path, cache: Path, tmp: Path, workers: int, excluded_ids: frozenset[str],
                  excluded_uuids: frozenset[str], tar_md5_verified: bool = False) -> dict:
    spool_root = tmp / 'sep_spool' / 'slakh'
    shutil.rmtree(spool_root, ignore_errors=True)
    spool_root.mkdir(parents=True)
    seen_dirs: dict[str, str] = {}
    counts: Counter = Counter()
    excluded_found: dict[str, str] = {}
    omitted: list[str] = []
    failures: dict[str, str] = {}
    stream_stats: Counter = Counter()
    started = time.monotonic()

    def decide(split_dir: str, track_id: str) -> str:
        if track_id in seen_dirs:
            raise RuntimeError(f'{track_id} appears in both {seen_dirs[track_id]}/ and {split_dir}/')
        seen_dirs[track_id] = split_dir
        counts[f'seen:{split_dir}'] += 1
        if split_dir == 'omitted':
            omitted.append(track_id)
            return 'omitted'
        if track_id in excluded_ids:
            excluded_found[track_id] = split_dir
            log(f'EXCLUDED {track_id} (eval-v1 backing) found in {split_dir}/; skipped')
            return 'excluded'
        done = slakh_out_dir(cache, split_dir, track_id) / 'done.json'
        if done.exists():
            try:
                partial = bool(json.loads(done.read_text(encoding='utf-8')).get('missing_stem_files'))
            except (OSError, ValueError):
                partial = True
            if not partial:
                counts['resumed_done'] += 1
                return 'done'
            counts['redo_partial'] += 1
            done.unlink(missing_ok=True)
            log(f'{track_id}: earlier output had missing stems; reprocessing')
        return ''

    def tasks() -> Iterator[tuple[Callable, tuple]]:
        for item in iter_slakh_tar(tar_path, spool_root, decide, stream_stats):
            if item.spool is None:
                continue
            out = slakh_out_dir(cache, item.split_dir, item.track_id)
            yield process_slakh_track, (str(item.spool), item.split_dir, item.track_id, str(out),
                                        tuple(sorted(excluded_uuids)))

    def on_result(row: dict) -> None:
        counts[f'{row["status"]}:{row["split"]}'] += 1
        n = sum(v for k, v in counts.items() if k.startswith(('ok:', 'excluded_uuid:')))
        if n % 25 == 0:
            rate = n / max(1e-6, time.monotonic() - started) * 3600
            log(f'slakh progress: processed={n} resumed={counts["resumed_done"]} failed={len(failures)} '
                f'({rate:.0f} tracks/h)')

    def on_error(args: tuple, exc: BaseException) -> None:
        track_id = args[2]
        failures[track_id] = f'{type(exc).__name__}: {exc}'
        log(f'FAILED {track_id}: {failures[track_id]}')
        shutil.rmtree(args[0], ignore_errors=True)

    log(f'streaming {tar_path} (workers={workers})')
    run_pool(tasks(), workers, on_result, on_error)
    shutil.rmtree(spool_root, ignore_errors=True)
    state = {
        'tar': str(tar_path), 'tar_md5_verified': tar_md5_verified, 'completed_full_pass': True,
        'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'tracks_seen_per_dir': {d: counts[f'seen:{d}'] for d in sorted(SLAKH_DIRS)},
        'track_dirs': dict(sorted(seen_dirs.items())),
        'omitted_tracks': sorted(omitted),
        'excluded_found': {t: excluded_found.get(t) for t in sorted(excluded_ids)},
        'processed_this_run': {k: v for k, v in sorted(counts.items()) if not k.startswith('seen:')},
        'failures': failures,
        'archive_order': dict(stream_stats),
    }
    _write_json_atomic(cache / 'slakh' / '_stream_state.json', state)
    for t in sorted(excluded_ids):
        log(f'exclusion {t}: found in {excluded_found.get(t) or "not present in archive"}')
    return state


# ---------------------------------------------------------------------------
# Single-file sources (GuitarSet, Guitar-TECHS, NSynth)
# ---------------------------------------------------------------------------

def process_file(src: str, dst: str, row: dict, cleanup_src: bool = False, expected_sr: int | None = None) -> dict:
    """Decode one file -> 22.05 kHz mono FLAC + <name>.rms.npy + <name>.json (done marker, last)."""
    src_p, dst_p = Path(src), Path(dst)
    try:
        if row.get('source') == 'GuitarSet':
            assert_not_held_out(src_p.name)
        x, sr = decode_audio(src_p, expected_sr)
        y = to_22k(x, sr)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        gain = PEAK_LIMIT / peak if peak > PEAK_LIMIT else 1.0
        if gain != 1.0:
            y = y * np.float32(gain)
        write_flac(dst_p, y)
        rms = block_rms(y)
        tmp = dst_p.with_name(dst_p.stem + '.rms.part.npy')
        np.save(tmp, rms)
        os.replace(tmp, dst_p.with_name(dst_p.stem + '.rms.npy'))
        out = dict(row)
        out.update({'samples': int(y.size), 'sample_rate': SR_OUT, 'seconds': round(y.size / SR_OUT, 3),
                    'source_sample_rate': sr, 'gain': round(gain, 6), 'active_seconds': _active_dict(rms, y.size)})
        _write_json_atomic(dst_p.with_suffix('.json'), out)
        return out
    finally:
        if cleanup_src:
            src_p.unlink(missing_ok=True)


def _file_done(dst: Path) -> bool:
    return dst.with_suffix('.json').exists()


def _simple_errors(failures: dict) -> Callable[[tuple, BaseException], None]:
    def on_error(args: tuple, exc: BaseException) -> None:
        failures[str(args[0])] = f'{type(exc).__name__}: {exc}'
        log(f'FAILED {args[0]}: {failures[str(args[0])]}')
    return on_error


def collect_guitarset(root: Path) -> tuple[list[tuple[str, Path]], dict]:
    """[(split, mic wav)] for players 00-04; player-05 files are counted, never returned."""
    files: list[tuple[str, Path]] = []
    stats: Counter = Counter()
    for path in sorted(root.rglob('*_mic.wav')):
        stem = path.name[:-len('_mic.wav')]
        split = guitarset_split(stem)
        if split is None:
            stats['player05_skipped'] += 1
            continue
        if stem in KNOWN_BAD_TIMINGS:
            stats['known_bad_timing_skipped'] += 1
            continue
        assert_not_held_out(stem)
        files.append((split, path))
        stats[f'found:{split}'] += 1
    return files, dict(stats)


def prepare_guitarset(root: Path, cache: Path, workers: int) -> dict:
    files, stats = collect_guitarset(root)
    if not files:
        raise RuntimeError(f'no GuitarSet *_mic.wav files (players 00-04) under {root}')
    for split, want in EXPECTED_GUITARSET.items():
        have = stats.get(f'found:{split}', 0)
        if have != want:
            log(f'WARNING GuitarSet {split}: expected {want} mic files, found {have}')
    failures: dict[str, str] = {}
    done = Counter()

    def tasks():
        for split, path in files:
            stem = path.name[:-len('_mic.wav')]
            dst = cache / 'guitarset' / split / f'{stem}.flac'
            if _file_done(dst):
                done['resumed'] += 1
                continue
            row = {'source': 'GuitarSet', 'split': split, 'id': stem, 'player': stem[:2],
                   'channel': 'mic', 'licence': 'CC-BY-4.0'}
            yield process_file, (str(path), str(dst), row, False, 44100)

    run_pool(tasks(), workers, lambda r: done.update(['processed']), _simple_errors(failures))
    stats.update({'processed_this_run': done['processed'], 'resumed': done['resumed'], 'failures': failures})
    return stats


def techs_channel(member: str) -> str | None:
    tokens = [t for t in re.split(r'[^a-z0-9]+', member.lower()) if t]
    for channel in ('ego', 'exo', 'di', 'amp'):
        names = TECHS_TOKENS[channel]
        if any(t in names or (channel in ('ego', 'exo') and t.startswith(channel)) for t in tokens):
            return channel
    if any(t.startswith('directin') for t in tokens):
        return 'di'
    return None


def techs_recording_key(zip_name: str, member: str) -> str:
    """Channel-independent recording key, so DI/amp/exo of one take share a split."""
    base = PurePosixPath(member.replace('\\', '/')).stem.lower()
    channel_words = {w for names in TECHS_TOKENS.values() for w in names} | {'mic', 'microphone'}
    tokens = [t for t in re.split(r'[^a-z0-9]+', base) if t and t not in channel_words]
    return f'{Path(zip_name).stem}/{"_".join(tokens)}'


def techs_split(key: str) -> str:
    return 'val' if stable_int(key) % 100 < TECHS_VAL_PERCENT else 'train'


def _safe_name(text: str, limit: int = 60) -> str:
    s = re.sub(r'[^A-Za-z0-9._-]+', '_', text).strip('_')
    return s[-limit:] if len(s) > limit else s


def prepare_techs(techs_dir: Path, cache: Path, tmp: Path, workers: int) -> dict:
    zips = sorted(techs_dir.glob('*.zip'))
    if not zips:
        raise RuntimeError(f'no Guitar-TECHS zips under {techs_dir}')
    spool = tmp / 'sep_spool' / 'techs'
    shutil.rmtree(spool, ignore_errors=True)
    spool.mkdir(parents=True)
    stats: Counter = Counter()
    unknown: list[str] = []
    recordings: dict[str, set] = defaultdict(set)
    failures: dict[str, str] = {}

    def tasks():
        for zp in zips:
            with zipfile.ZipFile(zp) as zf:
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.lower().endswith('.wav'):
                        continue
                    if '__MACOSX' in info.filename:
                        continue
                    channel = techs_channel(info.filename)
                    if channel is None:
                        stats['skipped_unknown_channel'] += 1
                        if len(unknown) < 25:
                            unknown.append(f'{zp.name}:{info.filename}')
                        continue
                    if channel not in TECHS_CHANNELS_CACHED:
                        stats[f'skipped_{channel}'] += 1
                        continue
                    key = techs_recording_key(zp.name, info.filename)
                    split = techs_split(key)
                    recordings[key].add(channel)
                    digest = hashlib.sha1(f'{zp.name}:{info.filename}'.encode('utf-8')).hexdigest()[:10]
                    name = f'{zp.stem}__{digest}__{_safe_name(PurePosixPath(info.filename).stem)}'
                    dst = cache / 'techs' / split / channel / f'{name}.flac'
                    if _file_done(dst):
                        stats['resumed'] += 1
                        continue
                    src = spool / f'{digest}.wav'
                    with zf.open(info) as fin, src.open('wb') as fout:
                        shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
                    row = {'source': 'Guitar-TECHS', 'split': split, 'id': name, 'channel': channel,
                           'archive': zp.name, 'member': info.filename, 'recording': key, 'licence': 'CC-BY-4.0'}
                    yield process_file, (str(src), str(dst), row, True, None)

    run_pool(tasks(), workers, lambda r: stats.update(['processed_this_run']), _simple_errors(failures))
    shutil.rmtree(spool, ignore_errors=True)
    out = dict(stats)
    out.update({'archives': [z.name for z in zips], 'unknown_channel_examples': unknown,
                'recordings_seen_this_run': len(recordings),
                'channels_per_recording': dict(Counter(len(v) for v in recordings.values())),
                'failures': failures})
    return out


def prepare_nsynth(root: Path, cache: Path, workers: int) -> dict:
    stats: Counter = Counter()
    failures: dict[str, str] = {}

    def tasks():
        for split in NSYNTH_SPLITS:
            matches = sorted(root.rglob(f'nsynth-{split}/examples.json'))
            if len(matches) != 1:
                raise RuntimeError(f'expected one nsynth-{split}/examples.json under {root}, found {len(matches)}')
            examples = json.loads(matches[0].read_text(encoding='utf-8'))
            audio_dir = matches[0].parent / 'audio'
            for note_id in sorted(examples):
                family = str(examples[note_id].get('instrument_family_str', '')).strip().lower()
                if family not in NSYNTH_FAMILIES:
                    stats[f'skipped_family:{family or "unknown"}'] += 1
                    continue
                src = audio_dir / f'{note_id}.wav'
                if not src.exists():
                    stats['missing_audio'] += 1
                    continue
                dst = cache / 'nsynth' / split / family / f'{note_id}.flac'
                if _file_done(dst):
                    stats['resumed'] += 1
                    continue
                row = {'source': 'NSynth', 'split': split, 'id': note_id, 'family': family,
                       'pitch': examples[note_id].get('pitch'), 'licence': 'CC-BY-4.0'}
                yield process_file, (str(src), str(dst), row, False, 16000)

    run_pool(tasks(), workers, lambda r: stats.update(['processed_this_run']), _simple_errors(failures))
    out = dict(stats)
    out['failures'] = failures
    return out


# ---------------------------------------------------------------------------
# Indices, leakage check, report
# ---------------------------------------------------------------------------

def _rel(cache: Path, path: Path) -> str:
    return path.relative_to(cache).as_posix()


def dedup_uuid(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop Slakh tracks whose Lakh MIDI UUID repeats; keep the most held-out copy."""
    by_uuid: dict[str, list[dict]] = defaultdict(list)
    keep: list[dict] = []
    for r in rows:
        if r.get('uuid'):
            by_uuid[r['uuid']].append(r)
        else:
            keep.append(r)
    dropped: list[dict] = []
    for uuid, group in by_uuid.items():
        group.sort(key=lambda r: (SLAKH_SPLIT_PRIORITY[r['split']], r['track_id']))
        keep.append(group[0])
        for r in group[1:]:
            dropped.append({'track_id': r['track_id'], 'split': r['split'], 'uuid': uuid,
                            'kept': group[0]['track_id'], 'kept_split': group[0]['split']})
    return keep, sorted(dropped, key=lambda d: d['track_id'])


def build_slakh_rows(cache: Path, excluded_ids: frozenset[str]) -> tuple[dict[str, list[dict]], dict]:
    rows: list[dict] = []
    info: dict[str, Any] = {'excluded_uuid_tracks': [], 'excluded_ids_dropped_from_cache': [], 'omitted_in_cache': []}
    base = cache / 'slakh'
    if (base / 'omitted').exists() and any((base / 'omitted').iterdir()):
        info['omitted_in_cache'] = sorted(p.name for p in (base / 'omitted').iterdir())
    for split in SLAKH_SPLITS:
        for done in sorted((base / split).glob('Track*/done.json')):
            r = json.loads(done.read_text(encoding='utf-8'))
            if r.get('status') == 'excluded_uuid':
                info['excluded_uuid_tracks'].append(r['track_id'])
                continue
            if r['track_id'] in excluded_ids:
                info['excluded_ids_dropped_from_cache'].append(r['track_id'])
                continue
            d = done.parent
            rows.append({
                'source': 'Slakh2100-redux', 'split': split, 'track_id': r['track_id'], 'uuid': r.get('uuid', ''),
                'dir': _rel(cache, d), 'groups': r['groups_present'], 'activity': _rel(cache, d / 'activity.npy'),
                'samples': r['samples'], 'seconds': r['seconds'], 'has_guitar': 'guitar' in r['groups_present'],
                'guitar_active_seconds': r['guitar_active_seconds'], 'gain': r['gain'], 'licence': 'CC-BY-4.0',
            })
    rows, dropped = dedup_uuid(rows)
    info['duplicate_uuid_dropped'] = dropped
    by_split = {s: sorted((r for r in rows if r['split'] == s), key=lambda r: r['track_id']) for s in SLAKH_SPLITS}
    return by_split, info


def build_file_rows(cache: Path, source_dir: str, splits: Iterable[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for split in splits:
        rows = []
        for js in sorted((cache / source_dir / split).rglob('*.json')):
            r = json.loads(js.read_text(encoding='utf-8'))
            r['audio'] = _rel(cache, js.with_suffix('.flac'))
            r['rms'] = _rel(cache, js.with_name(js.stem + '.rms.npy'))
            rows.append(r)
        out[split] = sorted(rows, key=lambda r: r['audio'])
    return out


def leakage_check(indices: dict[str, list[dict]], excluded_ids: frozenset[str],
                  excluded_uuids: frozenset[str]) -> dict:
    problems: list[str] = []
    for name, rows in indices.items():
        for r in rows:
            if r.get('track_id') in excluded_ids:
                problems.append(f'{name}: eval-backing track {r["track_id"]}')
            if r.get('uuid') and r['uuid'] in excluded_uuids:
                problems.append(f'{name}: {r.get("track_id")} shares Lakh UUID with eval backing')
            if r.get('split') == 'omitted' or '/omitted/' in f'/{r.get("dir", "")}/':
                problems.append(f'{name}: omitted track {r.get("track_id")}')
            if r.get('source') == 'GuitarSet':
                if str(r.get('id', '')).startswith(HELD_OUT_PLAYER + '_') or \
                        PurePosixPath(r.get('audio', '')).name.startswith(HELD_OUT_PLAYER + '_'):
                    problems.append(f'{name}: GuitarSet player 05 {r.get("id")}')
                if r.get('player') not in GUITARSET_PLAYERS.get(r.get('split'), ()):
                    problems.append(f'{name}: GuitarSet player {r.get("player")} in split {r.get("split")}')
    # Cross-split: one Slakh track (or UUID) in two indices.
    seen: dict[str, str] = {}
    for name, rows in indices.items():
        for r in rows:
            for key in (r.get('track_id'), r.get('uuid')):
                if key:
                    if key in seen and seen[key] != name:
                        problems.append(f'{key} in both {seen[key]} and {name}')
                    seen.setdefault(key, name)
    return {'passed': not problems, 'problems': problems}


def write_index(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode('utf-8')
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _hours(rows: list[dict], key: str, db: float | None = None) -> float:
    total = 0.0
    for r in rows:
        v = r.get(key)
        if isinstance(v, dict):
            v = v.get(f'{int(db)}dBFS', 0.0)
        total += float(v or 0.0)
    return round(total / 3600.0, 3)


def dir_bytes(path: Path) -> int:
    total = 0
    for dirpath, _, names in os.walk(path):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(dirpath, n))
            except OSError:
                pass
    return total


def _git_commit() -> str | None:
    try:
        return subprocess.run(['git', '-C', str(_HERE), 'rev-parse', 'HEAD'], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.strip()
    except Exception:
        return None


def tar_verified(tar_path: Path | None) -> bool:
    if tar_path is None or not tar_path.exists():
        return False
    try:
        from download_slakh import verified_marker_ok
    except Exception:  # pragma: no cover
        return False
    return verified_marker_ok(tar_path, SLAKH_MD5)


def build_report(cache: Path, data_root: Path, args_summary: dict, excluded_ids: frozenset[str],
                 excluded_uuids: frozenset[str], run_stats: dict, tar_path: Path | None) -> dict:
    slakh, slakh_info = build_slakh_rows(cache, excluded_ids)
    gs = build_file_rows(cache, 'guitarset', ('train', 'val'))
    techs = build_file_rows(cache, 'techs', ('train', 'val'))
    nsynth = build_file_rows(cache, 'nsynth', NSYNTH_SPLITS)
    indices: dict[str, list[dict]] = {}
    indices.update({f'slakh_{s}': rows for s, rows in slakh.items()})
    indices.update({f'guitarset_{s}': rows for s, rows in gs.items()})
    indices.update({f'techs_{s}': rows for s, rows in techs.items()})
    indices.update({f'nsynth_{s}': rows for s, rows in nsynth.items()})
    leak = leakage_check(indices, excluded_ids, excluded_uuids)
    if slakh_info['excluded_ids_dropped_from_cache']:
        leak['problems'].append(f'cache holds audio for excluded tracks {slakh_info["excluded_ids_dropped_from_cache"]}; '
                                'delete those folders')
        leak['passed'] = False
    if slakh_info['omitted_in_cache']:
        leak['problems'].append(f'cache holds omitted/ tracks {slakh_info["omitted_in_cache"][:5]}')
        leak['passed'] = False

    checksums = {}
    for name, rows in sorted(indices.items()):
        checksums[f'index/{name}.jsonl'] = write_index(cache / 'index' / f'{name}.jsonl', rows)

    stream = load_stream_state(cache)

    def per_split(rows_by_split: dict[str, list[dict]], key: str, guitar: bool = True) -> dict:
        out = {}
        for s, rows in rows_by_split.items():
            entry = {'items': len(rows), 'hours': _hours(rows, 'seconds')}
            if guitar:
                for db in ACTIVE_DBFS:
                    entry[f'guitar_active_hours_{int(db)}dBFS'] = _hours(rows, key, db)
            out[s] = entry
        return out

    slakh_split = per_split(slakh, 'guitar_active_seconds')
    for s, rows in slakh.items():
        slakh_split[s]['tracks_with_guitar'] = sum(r['has_guitar'] for r in rows)
        slakh_split[s]['group_presence'] = dict(Counter(g for r in rows for g in r['groups']))
        slakh_split[s]['tracks_rescaled_for_int16'] = sum(r['gain'] != 1.0 for r in rows)
    techs_channels = {s: dict(Counter(r['channel'] for r in rows)) for s, rows in techs.items()}

    usage = shutil.disk_usage(data_root)
    checks = {
        'eval_backing_not_in_any_index': not any(r.get('track_id') in excluded_ids
                                                 for rows in indices.values() for r in rows),
        'no_player05_in_any_index': not any(str(r.get('id', '')).startswith('05_')
                                            for rows in indices.values() for r in rows if r.get('source') == 'GuitarSet'),
        'omitted_skipped': not slakh_info['omitted_in_cache'] and not any(
            r['split'] == 'omitted' for rows in slakh.values() for r in rows),
        'slakh_full_pass_completed': bool(stream.get('completed_full_pass')) and not stream.get('failures'),
        # Recorded at stream time, so the check survives deleting the tar afterwards.
        'slakh_tar_md5_verified': bool(stream.get('tar_md5_verified')) or tar_verified(tar_path),
        'guitar_active_hours_reported': slakh_split.get('train', {}).get('guitar_active_hours_-60dBFS', 0) > 0,
        'leakage_check_passed': leak['passed'],
    }
    report = {
        'spec': SPEC,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'training_commit': _git_commit(),
        'python': sys.version.split()[0], 'platform': platform.platform(),
        'decoder': 'soundfile' if _sf is not None else 'ffmpeg',
        'sample_rate': SR_OUT, 'block_seconds': BLOCK_SECONDS, 'groups': list(GROUPS),
        'args': args_summary,
        'sources': {
            'slakh': {
                'record': 'zenodo:4599666', 'file': SLAKH_TAR_NAME, 'md5': SLAKH_MD5, 'licence': 'CC-BY-4.0',
                'splits': slakh_split,
                'tracks_seen_per_dir': stream.get('tracks_seen_per_dir'),
                'omitted_count': len(stream.get('omitted_tracks', [])),
                'excluded_eval_backing': {
                    'ids': sorted(excluded_ids),
                    'found_in_dir': stream.get('excluded_found'),
                    'uuids': sorted(excluded_uuids),
                    'tracks_excluded_by_uuid': sorted(slakh_info['excluded_uuid_tracks']),
                },
                'duplicate_uuid_dropped': slakh_info['duplicate_uuid_dropped'],
                'last_stream_failures': stream.get('failures', {}),
            },
            'guitarset': {'record': 'zenodo:3371780', 'licence': 'CC-BY-4.0', 'channel': 'mono mic',
                          'players': GUITARSET_PLAYERS, 'held_out_player_never_read': HELD_OUT_PLAYER,
                          'splits': per_split(gs, 'active_seconds')},
            'guitar_techs': {'record': 'zenodo:14963133', 'licence': 'CC-BY-4.0',
                             'channels_cached': list(TECHS_CHANNELS_CACHED), 'val_percent': TECHS_VAL_PERCENT,
                             'splits': per_split(techs, 'active_seconds'), 'channels_per_split': techs_channels},
            'nsynth': {'licence': 'CC-BY-4.0', 'families': sorted(NSYNTH_FAMILIES),
                       'splits': per_split(nsynth, 'active_seconds', guitar=False),
                       'families_per_split': {s: dict(Counter(r['family'] for r in rows))
                                              for s, rows in nsynth.items()}},
        },
        'leakage_check': leak,
        'gate_g0': {'passed': all(checks.values()), 'checks': checks},
        'disk': {'cache22k_bytes': dir_bytes(cache), 'data_root_free_bytes': usage.free,
                 'data_root_total_bytes': usage.total},
        'index_sha256': checksums,
        'run_stats': run_stats,
    }
    _write_json_atomic(cache / 'DATA_REPORT.json', report)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def babyslakh_exclusions(babyslakh: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Recompute the eval-v1 backing pool exactly as build_eval_sets does; return (ids, Lakh UUIDs)."""
    from build_eval_sets import babyslakh_pool
    pool = babyslakh_pool(babyslakh)
    ids = frozenset(p.name for p in pool)
    if ids != EXCLUDED_TRACKS:
        raise SystemExit(f'BabySlakh eval pool {sorted(ids)} != EXCLUDED_TRACKS {sorted(EXCLUDED_TRACKS)}; '
                         'the exclusion list is out of date')
    uuids = set()
    for p in pool:
        meta = parse_metadata((p / 'metadata.yaml').read_text(encoding='utf-8'))
        if meta.get('UUID'):
            uuids.add(str(meta['UUID']))
    return ids, frozenset(uuids)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data-root', required=True, help='writable root (e.g. D:\\guitar-ear-sep); cache22k/ and tmp/ live here')
    p.add_argument('--slakh-tar', help='default <data-root>/downloads/' + SLAKH_TAR_NAME)
    p.add_argument('--techs-dir', help='default <data-root>/downloads/guitar-techs')
    p.add_argument('--guitarset', help='GuitarSet root (read-only)')
    p.add_argument('--nsynth', help='NSynth root containing nsynth-valid/ and nsynth-test/ (read-only)')
    p.add_argument('--babyslakh', help='BabySlakh root (read-only), to recompute the eval-backing exclusions')
    p.add_argument('--sources', default='slakh,guitarset,techs,nsynth',
                   help='comma list of sources to prepare (default all)')
    p.add_argument('--workers', type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    p.add_argument('--report-only', action='store_true', help='rebuild indices and DATA_REPORT.json from done markers')
    p.add_argument('--skip-tar-md5-check', action='store_true',
                   help='stream the tar even without a download_slakh.py verification sidecar (tests only)')
    p.add_argument('--require-babyslakh', action='store_true',
                   help='fail if --babyslakh is not given (the PC workflow sets this)')
    p.add_argument('--forbid-write-under', action='append', default=[],
                   help='refuse to run if --data-root is inside this path (repeatable), e.g. C:\\guitar-ear-data')
    p.add_argument('--min-free-gb', type=float, default=10.0, help='stop if the data root has less free space')
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = Path(args.data_root)
    if not data_root.exists():
        raise SystemExit(f'--data-root {data_root} does not exist (drive not mounted?); refusing to create it')
    for ro_name in ('guitarset', 'nsynth', 'babyslakh'):
        ro = getattr(args, ro_name)
        if ro and (_is_within(data_root, Path(ro)) or _is_within(Path(ro), data_root)):
            raise SystemExit(f'--data-root {data_root} overlaps read-only --{ro_name} {ro}')
    for forbidden in args.forbid_write_under:
        if _is_within(data_root, Path(forbidden)):
            raise SystemExit(f'--data-root {data_root} is inside forbidden path {forbidden}')
    cache = data_root / 'cache22k'
    tmp = data_root / 'tmp'
    cache.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    tar_path = Path(args.slakh_tar) if args.slakh_tar else data_root / 'downloads' / SLAKH_TAR_NAME
    techs_dir = Path(args.techs_dir) if args.techs_dir else data_root / 'downloads' / 'guitar-techs'
    sources = {s.strip() for s in args.sources.split(',') if s.strip()}
    unknown = sources - {'slakh', 'guitarset', 'techs', 'nsynth'}
    if unknown:
        raise SystemExit(f'unknown --sources {sorted(unknown)}')

    excluded_ids, excluded_uuids = EXCLUDED_TRACKS, frozenset()
    if args.babyslakh:
        excluded_ids, excluded_uuids = babyslakh_exclusions(Path(args.babyslakh))
        log(f'eval-backing exclusions from BabySlakh: ids={sorted(excluded_ids)} uuids={sorted(excluded_uuids)}')
    elif args.require_babyslakh:
        raise SystemExit('--babyslakh is required (--require-babyslakh)')
    else:
        log(f'no --babyslakh: excluding by ID only {sorted(excluded_ids)}')

    def free_check(what: str) -> None:
        free = shutil.disk_usage(data_root).free / 1e9
        log(f'free space before {what}: {free:.1f} GB')
        if free < args.min_free_gb:
            raise SystemExit(f'only {free:.1f} GB free on {data_root} (< {args.min_free_gb} GB); stopping before {what}')

    run_stats: dict[str, Any] = {}
    failed = False
    if not args.report_only:
        if 'slakh' in sources:
            if not tar_path.exists():
                raise SystemExit(f'Slakh archive not found: {tar_path} (run download_slakh.py first)')
            verified = tar_verified(tar_path)
            if not args.skip_tar_md5_check and not verified:
                raise SystemExit(f'{tar_path} has no matching md5 verification sidecar; run '
                                 'download_slakh.py --skip-if-present first')
            free_check('slakh')
            state = prepare_slakh(tar_path, cache, tmp, args.workers, excluded_ids, excluded_uuids, verified)
            run_stats['slakh'] = state['processed_this_run']
            failed |= bool(state['failures'])
        for name, path, fn in (('guitarset', args.guitarset, lambda p: prepare_guitarset(p, cache, args.workers)),
                               ('techs', str(techs_dir), lambda p: prepare_techs(p, cache, tmp, args.workers)),
                               ('nsynth', args.nsynth, lambda p: prepare_nsynth(p, cache, args.workers))):
            if name not in sources:
                continue
            if not path or not Path(path).exists():
                raise SystemExit(f'--{name} path missing or not found: {path}')
            free_check(name)
            log(f'preparing {name} from {path}')
            stats = fn(Path(path))
            run_stats[name] = stats
            failed |= bool(stats.get('failures'))
            log(f'{name}: ' + json.dumps({k: v for k, v in stats.items() if k != 'failures'}, sort_keys=True))

    args_summary = {'data_root': str(data_root), 'slakh_tar': str(tar_path), 'techs_dir': str(techs_dir),
                    'guitarset': args.guitarset, 'nsynth': args.nsynth, 'babyslakh': args.babyslakh,
                    'sources': sorted(sources), 'workers': args.workers, 'report_only': args.report_only}
    report = build_report(cache, data_root, args_summary, excluded_ids, excluded_uuids, run_stats,
                          tar_path if 'slakh' in sources else None)
    log(f'wrote {cache / "DATA_REPORT.json"}')
    log('gate_g0=' + json.dumps(report['gate_g0'], sort_keys=True))
    if not report['leakage_check']['passed']:
        log('LEAKAGE CHECK FAILED: ' + '; '.join(report['leakage_check']['problems'][:20]))
        return 2
    if failed:
        log('some items failed (no done marker written); rerun to retry them')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

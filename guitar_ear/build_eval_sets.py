"""Build the eval-v1 test sets and reference JSONs (docs/EVALUATION.md sections 1, 2, 6).

Usage (PowerShell, owner PC):
    & $Py guitar_ear\\build_eval_sets.py --split test --guitarset C:\\guitar-ear-data\\GuitarSet `
        --babyslakh C:\\guitar-ear-data\\BabySlakh --out C:\\guitar-ear-data\\eval-v1
    & $Py guitar_ear\\build_eval_sets.py --ci --guitarset C:\\guitar-ear-data\\GuitarSet --out C:\\guitar-ear-data\\eval-v1-ci

JAMS files are read as plain JSON (no `jams` dependency). Everything that touches audio
is split into pure numpy functions (`excerpt_*`, `choose_backing_offset`, `build_mix`) so
it can be tested on synthetic arrays without file I/O.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# Reused unchanged (EVALUATION.md 1.4): import, do not copy.
from prepare_guitarset import KNOWN_BAD_TIMINGS, find_audio, split_for_track  # noqa: E402
from prepare_phase2d_babyslakh import (  # noqa: E402,F401
    assign_split,
    fixed_crop,
    mix_at_snr,
    parse_stem_classes,
    read_pcm16,
    rms,
    stem_path,
    sum_stems,
    write_pcm16,
)
from prepare_phase2c_mixes import stable_int  # noqa: E402


SPEC = 'eval-v1'
SAMPLE_RATE = 44100
BABYSLAKH_RATE = 16000
MIX_SEED = 20261129
CAP_SECONDS = 90.0
EXPECTED_CLIPS = {'test': 60, 'val': 58}
EXPECTED_BABYSLAKH_TRACKS = 20
EXPECTED_POOL = 3
MIX_RATIOS = {'mix-m06': -6.0, 'mix-m12': -12.0}
MIX_SUFFIX = {'mix-m06': '__m06', 'mix-m12': '__m12'}
OFFSET_CANDIDATES = 15  # j = 0..15
RMS_BLOCK_SECONDS = 2.0
RMS_BLOCK_MIN = 1e-3

# GuitarSet data_source index s (0 = low E) -> open MIDI. Extension string = 6 - s.
OPEN_MIDI_BY_SOURCE = {0: 40, 1: 45, 2: 50, 3: 55, 4: 59, 5: 64}
MAX_FRET = 24
DUP_SECONDS = 0.001
MIN_DURATION = 0.001
UNISON_SECONDS = 0.050

CI_CLIPS = [
    ('ci-rock-solo', '04_Rock1-130-A_solo'),
    ('ci-funk-comp', '04_Funk2-119-G_comp'),
    ('ci-jazz-comp', '04_Jazz2-110-Bb_comp'),
]
CI_SECONDS = 10.0
CI_LEAD_SECONDS = 0.5
CI_ATTRIBUTION = (
    'Audio excerpts and annotations in this folder are derived from GuitarSet: Q. Xi, R. M. Bittner, '
    'J. Pauwels, X. Ye and J. P. Bello, "GuitarSet: A Dataset for Guitar Transcription", 19th '
    'International Society for Music Information Retrieval Conference (ISMIR), Paris, 2018. '
    'https://zenodo.org/record/3371780. Licensed under CC BY 4.0 '
    '(https://creativecommons.org/licenses/by/4.0/). Changes: 10-second excerpts of tracks '
    '04_Rock1-130-A_solo, 04_Funk2-119-G_comp, 04_Jazz2-110-Bb_comp; converted to mono 16-bit '
    '44.1 kHz WAV; note annotations converted to JSON with string/fret numbering 1 = high e.\n'
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dumps(obj: Any) -> str:
    """Deterministic JSON text (same bytes on Windows and Linux)."""
    return json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + '\n'


def write_json(path: Path, obj: Any) -> str:
    """Write JSON with LF line endings; returns the file's sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps(obj).encode('utf-8')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(text)
    tmp.replace(path)
    return sha256_bytes(text)


# ---------------------------------------------------------------------------
# Section 2: reference notes from GuitarSet JAMS (read as plain JSON)
# ---------------------------------------------------------------------------

def load_jams_json(path: str | Path) -> dict:
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _observations(annotation: dict) -> list[tuple[float, float, float]]:
    """(time, duration, value) triples; supports list-of-records and column layouts."""
    data = annotation.get('data', [])
    if isinstance(data, dict):  # legacy column layout {time: [...], duration: [...], value: [...]}
        return [(float(t), float(d), float(v)) for t, d, v in zip(data['time'], data['duration'], data['value'])]
    return [(float(o['time']), float(o['duration']), float(o['value'])) for o in data]


def note_midi_annotations(jam: dict) -> list[tuple[int, list[tuple[float, float, float]]]]:
    """Step 1-2: the six note_midi annotations as (data_source index s, observations)."""
    anns = [a for a in jam.get('annotations', []) if a.get('namespace') == 'note_midi']
    if len(anns) != 6:
        raise ValueError(f'expected 6 note_midi annotations, found {len(anns)}')
    out = []
    for ann in anns:
        s = int((ann.get('annotation_metadata') or {}).get('data_source'))
        out.append((s, _observations(ann)))
    sources = sorted(s for s, _ in out)
    if sources != [0, 1, 2, 3, 4, 5]:
        raise ValueError(f'note_midi data_source values must be {{0..5}}, got {sources}')
    return sorted(out, key=lambda item: item[0])


def fret_fit(per_source: list[tuple[int, list[tuple[float, float, float]]]], reverse: bool = False) -> float:
    """Share of notes whose fret is in [0, 24] under the assumed (or reversed) ordering."""
    total = ok = 0
    for s, obs in per_source:
        open_midi = OPEN_MIDI_BY_SOURCE[5 - s if reverse else s]
        for _, _, value in obs:
            fret = math.floor(value + 0.5) - open_midi
            total += 1
            ok += 0 <= fret <= MAX_FRET
    return ok / total if total else 1.0


def check_data_source_ordering(per_source_tracks: list[list[tuple[int, list]]]) -> dict:
    """data_source ordering self-check hook (spec 2, step 2: s = 0 is low E).

    Over a whole set, the assumed ordering must place at least as many notes inside the
    fret range as the reversed ordering, else the mapping (and every TAB number) is wrong.
    """
    flat = [item for track in per_source_tracks for item in track]
    assumed, reversed_ = fret_fit(flat), fret_fit(flat, reverse=True)
    if assumed < reversed_:
        raise RuntimeError(
            f'data_source ordering self-check failed: in-range share {assumed:.4f} with s=0 low E, '
            f'{reversed_:.4f} reversed. Check the JAMS string mapping before scoring.'
        )
    return {'in_range_assumed': assumed, 'in_range_reversed': reversed_}


def reference_notes_from_jams(jam: dict) -> tuple[list[dict], dict]:
    """Spec 2 steps 1-5 (cap and final sort/round are applied by `finalize_notes`)."""
    per_source = note_midi_annotations(jam)
    stats = {'notes': 0, 'tab_invalid': 0, 'overlap_truncated': 0, 'duplicates_dropped': 0, 'unison_pairs': 0}
    notes: list[dict] = []
    for s, obs in per_source:
        open_midi = OPEN_MIDI_BY_SOURCE[s]
        string_notes = []
        for time, duration, value in obs:
            midi = int(math.floor(value + 0.5))
            fret = midi - open_midi
            if 0 <= fret <= MAX_FRET:
                string, fret_out = 6 - s, fret
            else:
                string, fret_out = None, None
                stats['tab_invalid'] += 1
            string_notes.append({'start': time, 'end': time + duration, 'midi': midi,
                                 'string': string, 'fret': fret_out, '_src': s})
        string_notes.sort(key=lambda n: (n['start'], n['midi'], n['end']))
        # Duplicates: |dstart| < 1 ms and same midi on this string -> keep the longer.
        kept: list[dict] = []
        for note in string_notes:
            dup_index = None
            for k in range(len(kept) - 1, -1, -1):
                if note['start'] - kept[k]['start'] >= DUP_SECONDS:
                    break
                if kept[k]['midi'] == note['midi']:
                    dup_index = k
                    break
            if dup_index is None:
                kept.append(note)
                continue
            stats['duplicates_dropped'] += 1
            if (note['end'] - note['start']) > (kept[dup_index]['end'] - kept[dup_index]['start']):
                kept[dup_index] = note
        kept.sort(key=lambda n: (n['start'], n['midi']))
        # Same-string overlaps: end = next.start.
        for a, b in zip(kept, kept[1:]):
            if a['end'] > b['start']:
                a['end'] = b['start']
                stats['overlap_truncated'] += 1
        for note in kept:
            note['end'] = max(note['end'], note['start'] + MIN_DURATION)
        notes.extend(kept)
    # Unisons across strings: kept, counted.
    by_start = sorted(notes, key=lambda n: n['start'])
    for i, a in enumerate(by_start):
        for b in by_start[i + 1:]:
            if b['start'] - a['start'] >= UNISON_SECONDS:
                break
            if b['midi'] == a['midi'] and b['_src'] != a['_src']:
                stats['unison_pairs'] += 1
    for note in notes:
        del note['_src']
    stats['notes'] = len(notes)
    return notes, stats


def finalize_notes(notes: list[dict], cap_seconds: float | None = CAP_SECONDS) -> tuple[list[dict], bool]:
    """Spec 1.5 cap + 2 step 6: drop start >= cap, clamp end, sort (start, midi, string), round 6."""
    truncated = False
    out = []
    for note in notes:
        note = dict(note)
        if cap_seconds is not None:
            if note['start'] >= cap_seconds:
                truncated = True
                continue
            if note['end'] > cap_seconds:
                note['end'] = cap_seconds
                truncated = True
        out.append(note)
    out.sort(key=lambda n: (n['start'], n['midi'], 7 if n['string'] is None else n['string']))
    return [{'start': round(n['start'], 6), 'end': round(n['end'], 6), 'midi': n['midi'],
             'string': n['string'], 'fret': n['fret']} for n in out], truncated


def notes_in_payload(notes: list[dict]) -> dict:
    return {'notes': [{'start': n['start'], 'end': n['end'], 'midi': n['midi']} for n in notes]}


def reference_payload(clip_id: str, notes: list[dict], stats: dict, n_samples: int, *,
                      ratio_db: float | None, gs_track: str, backing: dict | None,
                      truncated: bool, extra: dict | None = None) -> dict:
    payload = {
        'clip_id': clip_id,
        'source': 'guitarset' if ratio_db is None else 'guitarset+babyslakh',
        'ratio_db': ratio_db,
        'sample_rate': SAMPLE_RATE,
        'duration': round(n_samples / SAMPLE_RATE, 6),
        'notes': notes,
        'spec': SPEC,
        'gs_track': gs_track,
    }
    if backing is not None:
        payload['backing'] = backing
    payload['truncated'] = truncated
    payload['stats'] = dict(stats, notes=len(notes))
    if extra:
        payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# Section 1.4: mix maths (pure numpy)
# ---------------------------------------------------------------------------

def resample_16k_to_44k1(x: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly
    return resample_poly(x, 441, 160).astype(np.float32)


def tile_to_length(backing: np.ndarray, length: int) -> np.ndarray:
    if backing.size == 0:
        raise ValueError('empty backing')
    if backing.size >= length:
        return backing
    return np.tile(backing, int(math.ceil(length / backing.size)))


def offset_candidates(backing_len: int, guitar_len: int) -> list[int]:
    span = backing_len - guitar_len
    seen: list[int] = []
    for j in range(OFFSET_CANDIDATES + 1):
        c = int(round(j * span / OFFSET_CANDIDATES))
        if c not in seen:
            seen.append(c)
    return seen


def min_block_rms(window: np.ndarray, block: int) -> float:
    n_blocks = window.size // block
    if n_blocks == 0:
        return math.inf
    return min(rms(window[i * block:(i + 1) * block]) for i in range(n_blocks))


def choose_backing_offset(backing: np.ndarray, guitar_len: int, clip_id: str, track_name: str,
                          sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Spec 1.4 step 4. Returns (possibly tiled backing, offset in samples)."""
    backing = tile_to_length(backing, guitar_len)
    block = int(round(RMS_BLOCK_SECONDS * sample_rate))
    cands = offset_candidates(backing.size, guitar_len)
    scores = [min_block_rms(backing[c:c + guitar_len], block) for c in cands]
    valid = [c for c, s in zip(cands, scores) if s >= RMS_BLOCK_MIN]
    if valid:
        return backing, valid[stable_int(f'{SPEC}:{MIX_SEED}:{clip_id}:{track_name}') % len(valid)]
    best = max(range(len(cands)), key=lambda i: (scores[i], -i))
    return backing, cands[best]


def assign_backing(clip_ids: list[str], pool: list[Any]) -> dict[str, Any]:
    """Spec 1.4 step 3: sorted clip k -> pool[k % len(pool)]."""
    return {clip_id: pool[k % len(pool)] for k, clip_id in enumerate(sorted(clip_ids))}


def build_mix(guitar: np.ndarray, backing: np.ndarray, offset: int, ratio_db: float) -> np.ndarray:
    return mix_at_snr(guitar, fixed_crop(backing, offset, guitar.size), ratio_db)


def cap_audio(audio: np.ndarray, cap_seconds: float = CAP_SECONDS) -> tuple[np.ndarray, bool]:
    limit = int(round(cap_seconds * SAMPLE_RATE))
    if audio.size > limit:
        return audio[:limit], True
    return audio, False


def excerpt_window(notes: list[dict]) -> float:
    """Spec 6.2: t0 = max(0, first_ref_onset - 0.5)."""
    if not notes:
        raise ValueError('cannot place a CI excerpt on a track without notes')
    return max(0.0, min(n['start'] for n in notes) - CI_LEAD_SECONDS)


def excerpt_notes(notes: list[dict], t0: float, length: float = CI_SECONDS) -> list[dict]:
    out = []
    for n in notes:
        if t0 <= n['start'] < t0 + length:
            m = dict(n)
            m['start'] = n['start'] - t0
            m['end'] = min(n['end'] - t0, length)
            out.append(m)
    return out


def excerpt_audio(audio: np.ndarray, t0: float, length: float = CI_SECONDS) -> np.ndarray:
    return fixed_crop(audio, int(round(t0 * SAMPLE_RATE)), int(round(length * SAMPLE_RATE)))


# ---------------------------------------------------------------------------
# File-level steps
# ---------------------------------------------------------------------------

def decode_mic(path: Path) -> np.ndarray:
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-f', 's16le', '-ac', '1', '-ar', str(SAMPLE_RATE), 'pipe:1']
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    audio = np.frombuffer(proc.stdout, dtype='<i2').astype(np.float32) / 32768.0
    if audio.size == 0:
        raise ValueError(f'No decoded samples from {path}')
    return audio


def list_guitarset_clips(guitarset_root: Path, split: str) -> list[Path]:
    jams_paths = sorted(
        p for p in guitarset_root.rglob('*.jams')
        if split_for_track(p.stem) == split and p.stem not in KNOWN_BAD_TIMINGS
    )
    expected = EXPECTED_CLIPS[split]
    if len(jams_paths) != expected:
        raise RuntimeError(f'expected exactly {expected} {split} clips under {guitarset_root}, found {len(jams_paths)}')
    stems = [p.stem for p in jams_paths]
    if len(set(stems)) != len(stems):
        raise RuntimeError('duplicate JAMS stems')
    return jams_paths


def find_mic(guitarset_root: Path, stem: str) -> Path:
    path = find_audio(guitarset_root, stem)
    if not path.name.endswith('_mic.wav'):
        raise RuntimeError(f'expected <stem>_mic.wav for {stem}, find_audio returned {path}')
    return path


def babyslakh_pool(babyslakh_root: Path) -> list[Path]:
    tracks = sorted(
        p for p in Path(babyslakh_root).rglob('Track*')
        if p.is_dir() and (p / 'metadata.yaml').exists() and (p / 'stems').is_dir()
    )
    if len(tracks) != EXPECTED_BABYSLAKH_TRACKS:
        raise RuntimeError(f'expected {EXPECTED_BABYSLAKH_TRACKS} BabySlakh tracks, found {len(tracks)}')
    pool = [t for i, t in enumerate(tracks) if assign_split(i, len(tracks)) == 'test']
    if len(pool) != EXPECTED_POOL:
        raise RuntimeError(f'expected {EXPECTED_POOL} BabySlakh test tracks, found {len(pool)}')
    return pool


def backing_signal(track: Path) -> np.ndarray:
    classes = parse_stem_classes(track / 'metadata.yaml')
    paths = []
    for stem_id, inst_class in classes.items():
        if inst_class.strip().lower() == 'guitar':
            continue
        path = stem_path(track / 'stems', stem_id)
        if path is not None:
            paths.append(path)
    if not paths:
        raise RuntimeError(f'no non-guitar stems in {track}')
    return resample_16k_to_44k1(sum_stems(paths, BABYSLAKH_RATE))


def _version(module: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(module)
    except Exception:
        return None


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], check=True,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return out.stdout.strip()
    except Exception:
        return None


def _ffmpeg_version() -> str | None:
    try:
        out = subprocess.run(['ffmpeg', '-version'], check=True, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
        return out.stdout.splitlines()[0].strip()
    except Exception:
        return None


def build_sets(split: str, guitarset_root: Path, babyslakh_root: Path, out: Path,
               decode: Callable[[Path], np.ndarray] = decode_mic,
               load_backing: Callable[[Path], np.ndarray] = backing_signal) -> dict:
    jams_paths = list_guitarset_clips(guitarset_root, split)
    pool = babyslakh_pool(babyslakh_root)
    stems = [p.stem for p in jams_paths]
    assignment = assign_backing(stems, pool)
    backings: dict[str, np.ndarray] = {}

    parsed = []
    for jam_path in jams_paths:
        jam = load_jams_json(jam_path)
        parsed.append((jam_path.stem, jam, note_midi_annotations(jam)))
    print('data_source_check=' + json.dumps(check_data_source_ordering([p[2] for p in parsed])), flush=True)

    clips_out: list[dict] = []
    n_truncated = 0
    for stem, jam, _ in parsed:
        raw_notes, stats = reference_notes_from_jams(jam)
        audio, audio_cut = cap_audio(decode(find_mic(guitarset_root, stem)))
        notes, notes_cut = finalize_notes(raw_notes)
        truncated = audio_cut or notes_cut
        n_truncated += truncated
        n_samples = audio.size

        wav = out / 'clean' / 'wav' / f'{stem}.wav'
        write_pcm16(wav, audio, SAMPLE_RATE)
        ref = reference_payload(stem, notes, stats, n_samples, ratio_db=None, gs_track=stem,
                                backing=None, truncated=truncated)
        ref_sha = write_json(out / 'clean' / 'refs' / f'{stem}.json', ref)
        write_json(out / 'clean' / 'notes_in' / f'{stem}.json', notes_in_payload(notes))
        clips_out.append({'set': 'clean', 'clip_id': stem, 'wav': f'clean/wav/{stem}.wav',
                          'wav_sha256': sha256_file(wav), 'ref_sha256': ref_sha,
                          'duration': ref['duration'], 'backing_track': None,
                          'backing_offset_s': None, 'truncated': truncated})

        track = assignment[stem]
        if track.name not in backings:
            backings[track.name] = load_backing(track)
        backing, offset = choose_backing_offset(backings[track.name], n_samples, stem, track.name)
        offset_s = round(offset / SAMPLE_RATE, 6)
        for set_id, ratio_db in MIX_RATIOS.items():
            clip_id = stem + MIX_SUFFIX[set_id]
            mixed = build_mix(audio, backing, offset, ratio_db)
            wav = out / set_id / 'wav' / f'{clip_id}.wav'
            write_pcm16(wav, mixed, SAMPLE_RATE)
            ref = reference_payload(clip_id, notes, stats, n_samples, ratio_db=ratio_db, gs_track=stem,
                                    backing={'track': track.name, 'offset_s': offset_s}, truncated=truncated)
            ref_sha = write_json(out / set_id / 'refs' / f'{clip_id}.json', ref)
            write_json(out / set_id / 'notes_in' / f'{clip_id}.json', notes_in_payload(notes))
            clips_out.append({'set': set_id, 'clip_id': clip_id, 'wav': f'{set_id}/wav/{clip_id}.wav',
                              'wav_sha256': sha256_file(wav), 'ref_sha256': ref_sha,
                              'duration': ref['duration'], 'backing_track': track.name,
                              'backing_offset_s': offset_s, 'truncated': truncated})

    set_order = {'clean': 0, 'mix-m06': 1, 'mix-m12': 2}
    clips_out.sort(key=lambda c: (set_order[c['set']], c['clip_id']))
    manifest = {
        'spec': SPEC,
        'split': split,
        'builder_commit': _git_commit(_HERE),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scipy': _version('scipy'),
        'jams': _version('jams'),  # not used: JAMS read as plain JSON
        'ffmpeg_version': _ffmpeg_version(),
        'clips': clips_out,
    }
    manifest_sha = write_json(out / 'manifest.json', manifest)
    print(f'clips={len(clips_out)} truncated_tracks={n_truncated}', flush=True)
    print(f'manifest={out / "manifest.json"}', flush=True)
    print(f'manifest_sha256={manifest_sha}', flush=True)
    return manifest


def build_ci(guitarset_root: Path, out: Path, decode: Callable[[Path], np.ndarray] = decode_mic) -> list[dict]:
    jams_by_stem = {p.stem: p for p in guitarset_root.rglob('*.jams')}
    missing = [stem for _, stem in CI_CLIPS if stem not in jams_by_stem]
    if missing:
        raise RuntimeError(f'CI source tracks missing: {missing} (replace per EVALUATION.md 6.2)')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip_id, stem in CI_CLIPS:
        jam = load_jams_json(jams_by_stem[stem])
        raw_notes, stats = reference_notes_from_jams(jam)
        full_notes, _ = finalize_notes(raw_notes, cap_seconds=None)
        t0 = excerpt_window(full_notes)
        audio = excerpt_audio(decode(find_mic(guitarset_root, stem)), t0)
        notes, _ = finalize_notes(excerpt_notes(full_notes, t0), cap_seconds=None)
        wav = out / f'{clip_id}.wav'
        write_pcm16(wav, audio, SAMPLE_RATE)
        ref = reference_payload(clip_id, notes, stats, audio.size, ratio_db=None, gs_track=stem,
                                backing=None, truncated=False, extra={'excerpt_start_s': round(t0, 6)})
        ref_sha = write_json(out / f'{clip_id}.ref.json', ref)
        write_json(out / f'{clip_id}.notes_in.json', notes_in_payload(notes))
        rows.append({'clip_id': clip_id, 'wav_sha256': sha256_file(wav), 'ref_sha256': ref_sha})
        print(f'{clip_id} t0={t0:.6f} notes={len(notes)} wav_sha256={rows[-1]["wav_sha256"]}', flush=True)
    (out / 'ATTRIBUTION.md').write_bytes(CI_ATTRIBUTION.encode('utf-8'))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build eval-v1 sets (docs/EVALUATION.md 1, 2, 6).')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--split', choices=['test', 'val'])
    mode.add_argument('--ci', action='store_true')
    parser.add_argument('--guitarset', required=True)
    parser.add_argument('--babyslakh')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.split and not args.babyslakh:
        parser.error('--babyslakh is required with --split')
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.ci:
        build_ci(Path(args.guitarset), Path(args.out))
    else:
        build_sets(args.split, Path(args.guitarset), Path(args.babyslakh), Path(args.out))


if __name__ == '__main__':
    main()

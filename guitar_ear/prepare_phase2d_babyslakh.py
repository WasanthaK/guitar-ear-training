from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import wave
from collections import Counter
from pathlib import Path

import numpy as np


SNR_BY_SPLIT = {
    'train': [-15.0, -9.0, -3.0, 3.0, 9.0],
    'val': [-12.0, -6.0, 0.0, 6.0],
    'test': [-18.0, -12.0, -6.0, 0.0, 6.0],
}


def read_pcm16(path: Path, expected_sample_rate: int = 16000) -> np.ndarray:
    with wave.open(str(path), 'rb') as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.getnframes()
        if sample_rate != expected_sample_rate or width != 2:
            raise ValueError(
                f'Expected PCM16 {expected_sample_rate} Hz WAV, got sr={sample_rate} width={width}: {path}'
            )
        raw = handle.readframes(frames)
    audio = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio.astype(np.float32, copy=False)


def write_pcm16(path: Path, audio: np.ndarray, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype('<i2')
    tmp = path.with_suffix(path.suffix + '.tmp')
    with wave.open(str(tmp), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    tmp.replace(path)


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def fixed_crop(audio: np.ndarray, start: int, samples: int) -> np.ndarray:
    crop = audio[start:start + samples]
    if crop.size < samples:
        crop = np.pad(crop, (0, samples - crop.size))
    return crop.astype(np.float32, copy=False)


def parse_stem_classes(metadata_path: Path) -> dict[str, str]:
    """Read the small subset of Slakh metadata.yaml needed without PyYAML."""
    stem_classes: dict[str, str] = {}
    current: str | None = None
    in_stems = False
    for raw in metadata_path.read_text(encoding='utf-8').splitlines():
        if raw.strip() == 'stems:':
            in_stems = True
            current = None
            continue
        if not in_stems:
            continue
        if raw and not raw.startswith(' '):
            break
        match_stem = re.match(r'^\s{2}(S\d+):\s*$', raw)
        if match_stem:
            current = match_stem.group(1)
            continue
        if current:
            match_class = re.match(r'^\s+inst_class:\s*(.+?)\s*$', raw)
            if match_class:
                value = match_class.group(1).strip().strip('"\'')
                stem_classes[current] = value
    if not stem_classes:
        raise RuntimeError(f'Could not parse any stem classes from {metadata_path}')
    return stem_classes


def stem_path(stems_dir: Path, stem_id: str) -> Path | None:
    for suffix in ('.wav', '.WAV'):
        candidate = stems_dir / f'{stem_id}{suffix}'
        if candidate.exists():
            return candidate
    return None


def sum_stems(paths: list[Path], sample_rate: int) -> np.ndarray:
    arrays = [read_pcm16(path, sample_rate) for path in paths]
    if not arrays:
        return np.zeros(0, dtype=np.float32)
    length = max(a.size for a in arrays)
    total = np.zeros(length, dtype=np.float32)
    for audio in arrays:
        total[:audio.size] += audio
    return total


def mix_at_snr(guitar: np.ndarray, background: np.ndarray, guitar_snr_db: float) -> np.ndarray:
    g_rms = rms(guitar)
    b_rms = rms(background)
    if g_rms < 1e-5 or b_rms < 1e-5:
        raise ValueError('Cannot mix silent guitar/background crop')
    desired_g_rms = b_rms * (10.0 ** (guitar_snr_db / 20.0))
    mixed = guitar * (desired_g_rms / g_rms) + background
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32, copy=False)


def normalize_negative(background: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(background))) if background.size else 0.0
    if peak > 0.98:
        return (background * (0.98 / peak)).astype(np.float32, copy=False)
    return background.astype(np.float32, copy=False)


def choose_starts(
    guitar: np.ndarray,
    background: np.ndarray,
    crop_samples: int,
    wanted: int,
) -> list[int]:
    length = min(guitar.size, background.size)
    max_start = max(length - crop_samples, 0)
    if length < crop_samples:
        candidates = [0]
    else:
        probes = max(wanted * 8, wanted)
        candidates = sorted({int(round(x)) for x in np.linspace(0, max_start, probes)})

    scored: list[tuple[float, int]] = []
    for start in candidates:
        g = fixed_crop(guitar, start, crop_samples)
        b = fixed_crop(background, start, crop_samples)
        g_rms = rms(g)
        b_rms = rms(b)
        if g_rms >= 2e-4 and b_rms >= 2e-4:
            # Prefer windows containing both active guitar and a challenging backing mix.
            scored.append((math.sqrt(g_rms * b_rms), start))
    scored.sort(reverse=True)
    selected = sorted(start for _, start in scored[:wanted])
    return selected


def assign_split(track_index: int, track_count: int) -> str:
    # Track-level split prevents nearly identical adjacent windows leaking across splits.
    if track_count < 6:
        raise RuntimeError(f'Need at least 6 BabySlakh tracks, found {track_count}')
    train_cut = max(1, int(round(track_count * 0.70)))
    val_cut = max(train_cut + 1, int(round(track_count * 0.85)))
    if track_index < train_cut:
        return 'train'
    if track_index < val_cut:
        return 'val'
    return 'test'


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--babyslakh-root', required=True)
    parser.add_argument('--phase2c-manifest', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--out-manifest', required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--clip-seconds', type=float, default=3.0)
    parser.add_argument('--windows-per-track', type=int, default=12)
    args = parser.parse_args()

    root = Path(args.babyslakh_root)
    out_dir = Path(args.out_dir)
    out_manifest = Path(args.out_manifest)
    crop_samples = int(round(args.sample_rate * args.clip_seconds))

    tracks = sorted(
        p for p in root.rglob('Track*')
        if p.is_dir() and (p / 'metadata.yaml').exists() and (p / 'stems').is_dir()
    )
    if len(tracks) < 20:
        raise RuntimeError(f'Expected 20 BabySlakh tracks, found {len(tracks)} under {root}')

    generated: list[dict] = []
    stats = Counter()

    for track_index, track in enumerate(tracks):
        split = assign_split(track_index, len(tracks))
        classes = parse_stem_classes(track / 'metadata.yaml')
        guitar_paths: list[Path] = []
        background_paths: list[Path] = []
        for stem_id, inst_class in classes.items():
            path = stem_path(track / 'stems', stem_id)
            if path is None:
                continue
            if inst_class.strip().lower() == 'guitar':
                guitar_paths.append(path)
            else:
                background_paths.append(path)

        if not guitar_paths or not background_paths:
            stats[f'{split}:skipped_missing_stems'] += 1
            continue

        guitar = sum_stems(guitar_paths, args.sample_rate)
        background = sum_stems(background_paths, args.sample_rate)
        starts = choose_starts(guitar, background, crop_samples, args.windows_per_track)
        if not starts:
            stats[f'{split}:skipped_no_active_windows'] += 1
            continue

        for variant, start in enumerate(starts):
            guitar_crop = fixed_crop(guitar, start, crop_samples)
            background_crop = fixed_crop(background, start, crop_samples)
            snr_db = SNR_BY_SPLIT[split][variant % len(SNR_BY_SPLIT[split])]
            positive = mix_at_snr(guitar_crop, background_crop, snr_db)
            negative = normalize_negative(background_crop)

            token_source = f'{track.name}:{start}:{snr_db}:{split}'
            token = hashlib.sha1(token_source.encode('utf-8')).hexdigest()[:12]
            pair_dir = out_dir / split
            pos_path = pair_dir / f'{track.name}_{token}_positive.wav'
            neg_path = pair_dir / f'{track.name}_{token}_negative.wav'
            write_pcm16(pos_path, positive, args.sample_rate)
            write_pcm16(neg_path, negative, args.sample_rate)

            generated.append({
                'audio': str(pos_path.resolve()),
                'split': split,
                'source': 'BabySlakh:Guitar+FullBacking',
                'license': 'CC-BY-4.0',
                'guitar_present': True,
                'presence_intervals': None,
                'attack_times': [],
                # BabySlakh MIDI is aligned, but Phase 2d intentionally avoids adding
                # a MIDI parser dependency. Presence is trustworthy; attack timing is
                # left unsupervised on these positives.
                'attack_supervised': False,
                'snr_db': snr_db,
                'pair_id': token,
                'track_id': track.name,
            })
            generated.append({
                'audio': str(neg_path.resolve()),
                'split': split,
                'source': 'BabySlakh:BackingWithoutGuitar',
                'license': 'CC-BY-4.0',
                'guitar_present': False,
                'presence_intervals': None,
                'attack_times': [],
                # There is no guitar in this paired backing mixture, so all guitar
                # attack targets are safely negative even when drums/piano are busy.
                'attack_supervised': True,
                'snr_db': None,
                'pair_id': token,
                'track_id': track.name,
            })
            stats[f'{split}:positive'] += 1
            stats[f'{split}:negative'] += 1
            stats[f'{split}:snr:{snr_db:g}'] += 1

    phase2c_rows = load_jsonl(Path(args.phase2c_manifest))
    combined = phase2c_rows + generated
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_manifest.with_suffix(out_manifest.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        for row in combined:
            handle.write(json.dumps(row) + '\n')
    tmp.replace(out_manifest)

    print(f'babyslakh_tracks={len(tracks)}', flush=True)
    print(f'phase2c_rows={len(phase2c_rows)}', flush=True)
    print(f'phase2d_generated_rows={len(generated)}', flush=True)
    print(f'combined_rows={len(combined)}', flush=True)
    print('stats=' + json.dumps(dict(sorted(stats.items()))), flush=True)
    print(f'wrote={out_manifest}', flush=True)

    for split in ('train', 'val', 'test'):
        pos = sum(r['split'] == split and r.get('guitar_present') is True and str(r.get('source', '')).startswith('BabySlakh:') for r in generated)
        neg = sum(r['split'] == split and r.get('guitar_present') is False and str(r.get('source', '')).startswith('BabySlakh:') for r in generated)
        if pos == 0 or pos != neg:
            raise RuntimeError(f'Unbalanced or empty BabySlakh Phase 2d split {split}: pos={pos} neg={neg}')


if __name__ == '__main__':
    main()

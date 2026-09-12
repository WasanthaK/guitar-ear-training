from __future__ import annotations

import argparse
import hashlib
import json
import math
import wave
from collections import Counter
from pathlib import Path

import numpy as np


SNR_BY_SPLIT = {
    'train': [-12.0, -6.0, 0.0, 6.0],
    'val': [-12.0, -6.0, 0.0, 6.0],
    # Test uses unseen intermediate SNR values.
    'test': [-15.0, -9.0, -3.0, 3.0],
}


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode('utf-8')).digest()[:8], 'big')


def read_pcm16(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    with wave.open(str(path), 'rb') as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2 or handle.getframerate() != sample_rate:
            raise ValueError(f'Expected mono PCM16 {sample_rate} Hz WAV: {path}')
        raw = handle.readframes(handle.getnframes())
    audio = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if audio.size == 0:
        raise ValueError(f'Empty audio: {path}')
    return audio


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
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def fixed_crop(audio: np.ndarray, start: int, samples: int) -> np.ndarray:
    start = max(0, min(start, max(audio.size - 1, 0)))
    crop = audio[start:start + samples]
    if crop.size < samples:
        crop = np.pad(crop, (0, samples - crop.size))
    return crop.astype(np.float32, copy=False)


def guitar_crop_start(row: dict, audio_samples: int, crop_samples: int, sample_rate: int, variant: int) -> int:
    attacks = [float(x) for x in (row.get('attack_times') or [])]
    if attacks:
        attacks = sorted(attacks)
        idx = min(len(attacks) - 1, int((variant + 0.5) * len(attacks) / len(SNR_BY_SPLIT[row['split']])))
        anchor = attacks[idx]
        desired = int(round((anchor - 1.0) * sample_rate))
    else:
        desired = max(0, (audio_samples - crop_samples) // 2)
    return max(0, min(desired, max(audio_samples - crop_samples, 0)))


def background_crop_start(path: str, audio_samples: int, crop_samples: int, variant: int) -> int:
    max_start = max(audio_samples - crop_samples, 0)
    if max_start == 0:
        return 0
    return stable_int(f'{path}:{variant}') % (max_start + 1)


def mix_at_snr(guitar: np.ndarray, background: np.ndarray, guitar_snr_db: float) -> np.ndarray:
    g_rms = rms(guitar)
    b_rms = rms(background)
    if g_rms < 1e-5:
        raise ValueError('Selected guitar crop is effectively silent')
    if b_rms < 1e-5:
        # A silent negative is not useful. Keep the guitar unchanged; caller
        # should normally avoid such NSynth rows via the RMS check below.
        scaled_guitar = guitar.copy()
    else:
        desired_g_rms = b_rms * (10.0 ** (guitar_snr_db / 20.0))
        scaled_guitar = guitar * (desired_g_rms / g_rms)
    mixed = scaled_guitar + background
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32, copy=False)


def relative_attacks(row: dict, crop_start: int, crop_samples: int, sample_rate: int) -> list[float]:
    start_s = crop_start / sample_rate
    end_s = (crop_start + crop_samples) / sample_rate
    return [round(float(t) - start_s, 5) for t in (row.get('attack_times') or []) if start_s <= float(t) < end_s]


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase2b-manifest', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--out-manifest', required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--clip-seconds', type=float, default=3.0)
    args = parser.parse_args()

    rows = load_manifest(Path(args.phase2b_manifest))
    out_dir = Path(args.out_dir)
    out_manifest = Path(args.out_manifest)
    crop_samples = int(round(args.sample_rate * args.clip_seconds))

    guitar_by_split = {
        split: [r for r in rows if r['split'] == split and r.get('source') == 'GuitarSet' and r.get('guitar_present') is True]
        for split in ('train', 'val', 'test')
    }
    negative_by_split = {
        split: [r for r in rows if r['split'] == split and str(r.get('source', '')).startswith('NSynth:') and r.get('guitar_present') is False]
        for split in ('train', 'val', 'test')
    }

    generated: list[dict] = []
    stats = Counter()

    for split in ('train', 'val', 'test'):
        guitars = guitar_by_split[split]
        negatives = sorted(negative_by_split[split], key=lambda r: stable_int(r['audio']))
        if not guitars or not negatives:
            raise RuntimeError(f'Missing guitar or non-guitar rows for split={split}')

        snrs = SNR_BY_SPLIT[split]
        pair_index = 0
        for guitar_index, guitar_row in enumerate(guitars):
            guitar_audio = read_pcm16(guitar_row['audio'], args.sample_rate)
            for variant, snr_db in enumerate(snrs):
                # Walk deterministically through the split-local NSynth pool.
                # Skip effectively silent backgrounds.
                selected = None
                background_audio = None
                bg_start = 0
                for offset in range(len(negatives)):
                    candidate = negatives[(pair_index + offset) % len(negatives)]
                    candidate_audio = read_pcm16(candidate['audio'], args.sample_rate)
                    candidate_start = background_crop_start(candidate['audio'], candidate_audio.size, crop_samples, variant)
                    candidate_crop = fixed_crop(candidate_audio, candidate_start, crop_samples)
                    if rms(candidate_crop) >= 1e-5:
                        selected = candidate
                        background_audio = candidate_crop
                        bg_start = candidate_start
                        pair_index = (pair_index + offset + 1) % len(negatives)
                        break
                if selected is None or background_audio is None:
                    raise RuntimeError(f'Could not find non-silent background for split={split}')

                g_start = guitar_crop_start(guitar_row, guitar_audio.size, crop_samples, args.sample_rate, variant)
                guitar_crop = fixed_crop(guitar_audio, g_start, crop_samples)
                attacks = relative_attacks(guitar_row, g_start, crop_samples, args.sample_rate)
                if not attacks:
                    # Shift to a deterministic attack-centered crop if the first
                    # choice failed because of edge rounding.
                    source_attacks = [float(x) for x in (guitar_row.get('attack_times') or [])]
                    if source_attacks:
                        anchor = source_attacks[min(len(source_attacks) - 1, variant % len(source_attacks))]
                        g_start = max(0, min(int(round((anchor - 0.5) * args.sample_rate)), max(guitar_audio.size - crop_samples, 0)))
                        guitar_crop = fixed_crop(guitar_audio, g_start, crop_samples)
                        attacks = relative_attacks(guitar_row, g_start, crop_samples, args.sample_rate)
                if rms(guitar_crop) < 1e-5:
                    stats[f'{split}:skipped_silent_guitar'] += 1
                    continue

                mix = mix_at_snr(guitar_crop, background_audio, snr_db)
                token = hashlib.sha1(f'{split}:{guitar_row["audio"]}:{selected["audio"]}:{snr_db}'.encode('utf-8')).hexdigest()[:12]
                pair_dir = out_dir / split
                mix_path = pair_dir / f'{token}_mix.wav'
                neg_path = pair_dir / f'{token}_negative.wav'
                write_pcm16(mix_path, mix, args.sample_rate)
                write_pcm16(neg_path, background_audio, args.sample_rate)

                background_family = str(selected['source']).split(':', 1)[-1]
                generated.append({
                    'audio': str(mix_path.resolve()),
                    'split': split,
                    'source': f'SyntheticMix:GuitarSet+NSynth:{background_family}',
                    'license': 'CC-BY-4.0',
                    'guitar_present': True,
                    'presence_intervals': None,
                    'attack_times': attacks,
                    'attack_supervised': True,
                    'snr_db': snr_db,
                    'pair_id': token,
                })
                generated.append({
                    'audio': str(neg_path.resolve()),
                    'split': split,
                    'source': f'SyntheticNegative:NSynth:{background_family}',
                    'license': 'CC-BY-4.0',
                    'guitar_present': False,
                    'presence_intervals': None,
                    'attack_times': [],
                    'attack_supervised': True,
                    'snr_db': None,
                    'pair_id': token,
                })
                stats[f'{split}:positive'] += 1
                stats[f'{split}:negative'] += 1
                stats[f'{split}:snr:{snr_db:g}'] += 1
                stats[f'{split}:background:{background_family}'] += 1

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_manifest.with_suffix(out_manifest.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        for row in generated:
            handle.write(json.dumps(row) + '\n')
    tmp.replace(out_manifest)

    print(f'generated_rows={len(generated)}', flush=True)
    print('stats=' + json.dumps(dict(sorted(stats.items()))), flush=True)
    print(f'wrote={out_manifest}', flush=True)

    for split in ('train', 'val', 'test'):
        positives = sum(r['split'] == split and r['guitar_present'] for r in generated)
        negatives = sum(r['split'] == split and not r['guitar_present'] for r in generated)
        if positives == 0 or positives != negatives:
            raise RuntimeError(f'Unbalanced or empty Phase 2c split {split}: pos={positives} neg={negatives}')


if __name__ == '__main__':
    main()

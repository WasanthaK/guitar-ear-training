from __future__ import annotations

import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from rhythm import estimate_rhythm_from_waveform


def read_audio_excerpt(path: str | Path, sample_rate: int, max_seconds: float) -> np.ndarray:
    path = Path(path)
    max_samples = int(round(sample_rate * max_seconds))
    try:
        with wave.open(str(path), 'rb') as handle:
            if (
                handle.getnchannels() == 1
                and handle.getsampwidth() == 2
                and handle.getframerate() == sample_rate
                and handle.getcomptype() == 'NONE'
            ):
                raw = handle.readframes(min(handle.getnframes(), max_samples))
                return np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    except (wave.Error, EOFError, OSError):
        pass

    cmd = [
        'ffmpeg', '-v', 'error', '-i', str(path),
        '-t', str(max_seconds),
        '-f', 'f32le', '-acodec', 'pcm_f32le',
        '-ac', '1', '-ar', str(sample_rate), 'pipe:1',
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    audio = np.frombuffer(proc.stdout, dtype='<f4').astype(np.float32, copy=False)
    if audio.size == 0:
        raise ValueError(f'No decoded samples from {path}')
    return audio[:max_samples]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--max-seconds', type=float, default=45.0)
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('Input manifest is empty')

    cache: dict[str, dict] = {}
    available = 0
    failed = 0
    for index, row in enumerate(rows, start=1):
        audio_path = str(row['audio'])
        estimate = cache.get(audio_path)
        if estimate is None:
            try:
                audio = read_audio_excerpt(audio_path, args.sample_rate, args.max_seconds)
                estimate = estimate_rhythm_from_waveform(audio, args.sample_rate, max_seconds=args.max_seconds)
            except Exception as exc:
                estimate = {
                    'available': False,
                    'method': 'spectral-flux-autocorrelation-v1',
                    'error': f'{type(exc).__name__}: {exc}',
                }
            cache[audio_path] = estimate

        row['rhythm_available'] = bool(estimate.get('available', False))
        row['rhythm_method'] = estimate.get('method')
        row['rhythm_slot_seconds'] = estimate.get('slot_seconds')
        row['rhythm_phase_seconds'] = estimate.get('phase_seconds')
        row['rhythm_confidence'] = estimate.get('confidence')
        row['rhythm_pulse_bpm'] = estimate.get('pulse_bpm')
        row['rhythm_raw_bpm'] = estimate.get('raw_bpm')
        row['rhythm_autocorrelation'] = estimate.get('autocorrelation')
        if estimate.get('error'):
            row['rhythm_error'] = estimate['error']

        if row['rhythm_available']:
            available += 1
        else:
            failed += 1
        if index % 100 == 0 or index == len(rows):
            print(f'processed={index}/{len(rows)} unique_audio={len(cache)} available={available} unavailable={failed}', flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    pulse_values = [float(row['rhythm_pulse_bpm']) for row in rows if row.get('rhythm_pulse_bpm')]
    confidence_values = [float(row['rhythm_confidence']) for row in rows if row.get('rhythm_confidence') is not None]
    summary = {
        'rows': len(rows),
        'unique_audio': len(cache),
        'rhythm_available_rows': available,
        'rhythm_unavailable_rows': failed,
        'availability_fraction': available / max(len(rows), 1),
        'median_pulse_bpm': float(np.median(pulse_values)) if pulse_values else None,
        'median_confidence': float(np.median(confidence_values)) if confidence_values else None,
        'output': str(output),
    }
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

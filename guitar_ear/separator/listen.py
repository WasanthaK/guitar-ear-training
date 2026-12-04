"""Listening check for the guitar separator on real songs (docs/SEPARATOR_PLAN.md P3/P5).

For every audio file in --in-dir (wav/flac/mp3/ogg via soundfile; m4a/webm/opus/mp4/... too when
ffmpeg is on PATH) writes to --out-dir/<song>/:
    mix.wav      the song as the model hears it (mono, 44.1 kHz)
    guitar.wav   the separator's guitar estimate
    backing.wav  mix - guitar (what the separator removed)
plus listen_report.json (per song: length, run time, share of energy kept as guitar, and the
guitar share per 10 s so you can find the interesting parts). Audio never leaves this machine.

    python guitar_ear/separator/listen.py --model guitar-sep-v1-pilot.fp32.onnx \
        --in-dir D:/guitar-ear-sep/listen/in --out-dir D:/guitar-ear-sep/listen/out
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from guitar_ear.separator.onnx_separate import Separator, write_pcm16  # noqa: E402

SR = 44100
SOUNDFILE_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.aiff', '.aif'}
FFMPEG_EXT = SOUNDFILE_EXT | {'.m4a', '.mp4', '.webm', '.opus', '.aac', '.mkv', '.wma'}


def decode(path: Path, max_seconds: float) -> np.ndarray:
    """Mono float64 at 44.1 kHz, first `max_seconds`."""
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        cmd = [ffmpeg, '-v', 'error', '-nostdin', '-i', str(path), '-t', str(max_seconds), '-ac', '1',
               '-ar', str(SR), '-f', 'f32le', 'pipe:1']
        return np.frombuffer(subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout, '<f4').astype(np.float64)
    if path.suffix.lower() not in SOUNDFILE_EXT:
        raise ValueError(f'{path.suffix} needs ffmpeg (not found on PATH); convert to wav/flac/mp3 first')
    import soundfile as sf
    from scipy import signal as sps

    x, sr = sf.read(str(path), dtype='float64', always_2d=True, frames=int(max_seconds * 48000) + 1)
    x = x.mean(axis=1)[: int(max_seconds * sr)]
    if sr != SR:
        g = np.gcd(sr, SR)
        x = sps.resample_poly(x, SR // g, sr // g)
    return x


def safe_name(stem: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('._')[:80] or 'song'


def share_db(part: np.ndarray, whole: np.ndarray) -> float:
    return float(10 * np.log10((np.sum(part ** 2) + 1e-12) / (np.sum(whole ** 2) + 1e-12)))


def run(sep, in_dir: Path, out_dir: Path, max_seconds: float) -> dict:
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in FFMPEG_EXT)
    report = {'songs': [], 'skipped': [], 'ffmpeg': bool(shutil.which('ffmpeg'))}
    for f in files:
        try:
            x = decode(f, max_seconds)
        except Exception as exc:  # unreadable file: report and go on
            report['skipped'].append({'file': f.name, 'reason': f'{type(exc).__name__}: {exc}'})
            continue
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if x.size < SR or peak < 1e-4:
            report['skipped'].append({'file': f.name, 'reason': 'shorter than 1 s or silent'})
            continue
        t0 = time.perf_counter()
        g = sep.separate(x, SR)
        secs = time.perf_counter() - t0
        b = x - g
        d = out_dir / safe_name(f.stem)
        for name, sig in (('mix', x), ('guitar', g), ('backing', b)):
            write_pcm16(d / f'{name}.wav', sig, SR)
        n10 = x.size // (10 * SR)
        per10 = [round(share_db(g[i * 10 * SR:(i + 1) * 10 * SR], x[i * 10 * SR:(i + 1) * 10 * SR]), 1) for i in range(n10)]
        row = {'file': f.name, 'folder': d.name, 'seconds': round(x.size / SR, 1), 'separate_seconds': round(secs, 1),
               'realtime_factor': round(secs / (x.size / SR), 3), 'guitar_share_db': round(share_db(g, x), 1),
               'guitar_share_db_per_10s': per10}
        report['songs'].append(row)
        print(f"{f.name}: {row['seconds']} s in {row['separate_seconds']} s; guitar keeps {row['guitar_share_db']} dB "
              f"of the mix energy -> {d}", flush=True)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, type=Path)
    ap.add_argument('--in-dir', required=True, type=Path)
    ap.add_argument('--out-dir', required=True, type=Path)
    ap.add_argument('--max-seconds', type=float, default=600.0)
    ap.add_argument('--threads', type=int, default=0)
    args = ap.parse_args(argv)
    if not args.in_dir.is_dir():
        raise SystemExit(f'no folder {args.in_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = run(Separator(args.model, args.threads), args.in_dir, args.out_dir, args.max_seconds)
    report['model'] = args.model.name
    (args.out_dir / 'listen_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"LISTEN songs={len(report['songs'])} skipped={len(report['skipped'])} out={args.out_dir}")
    for s in report['skipped']:
        print(f"  skipped {s['file']}: {s['reason']}")
    return 0 if report['songs'] else 1


if __name__ == '__main__':
    sys.exit(main())

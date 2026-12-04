"""Separate the guitar from a WAV with an exported guitar-sep-v1 ONNX model (numpy + onnxruntime).

This is the Python twin of the browser pipeline (docs/SEPARATOR_PLAN.md 3.2 contract, chunking
contract `sep-chunking-v1`): 22.05 kHz mono, 5.99 s chunks with cross-faded overlap-add, per chunk
STFT (n_fft 2048, hop 512, periodic Hann, centre/reflect, bins 0..1023), input / chunk RMS, model
mask applied to the unscaled spectrum, iSTFT. The guitar estimate is resampled back to the input
rate and written as mono pcm_s16le.

    python guitar_ear/separator/onnx_separate.py --model sep.int8.onnx in.wav out.wav

Used by the hosted accuracy test (eval_hosted.py separate-shard, separate=guitar_sep_v1_*) and by
the export check. No torch needed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal as sps
from scipy.io import wavfile

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from guitar_ear.separator.chunking import CHUNK, chunk_rms, overlap_add  # noqa: E402

SR = 22050
N_FFT = 2048
HOP = 512
N_BINS = 1024
INPUT_NAME = 'spec'
_WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)      # periodic Hann (= torch.hann_window)


def stft(x: np.ndarray) -> np.ndarray:
    """[N] -> complex [1024, 1 + N // 512] (= torch.stft center=True, reflect, periodic Hann)."""
    pad = N_FFT // 2
    xp = np.pad(np.asarray(x, np.float64), (pad, pad), mode='reflect')
    n_frames = 1 + x.shape[-1] // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = xp[idx] * _WIN
    return np.fft.rfft(frames, axis=1)[:, :N_BINS].T


def istft(spec: np.ndarray, length: int) -> np.ndarray:
    """complex [1024, T] -> [length] (Nyquist bin zero; = torch.istft center=True)."""
    full = np.concatenate([spec, np.zeros((1, spec.shape[1]), spec.dtype)], axis=0)
    frames = np.fft.irfft(full.T, n=N_FFT, axis=1) * _WIN
    T = frames.shape[0]
    total = N_FFT + HOP * (T - 1)
    out = np.zeros(total)
    norm = np.zeros(total)
    for t in range(T):
        out[t * HOP:t * HOP + N_FFT] += frames[t]
        norm[t * HOP:t * HOP + N_FFT] += _WIN ** 2
    pad = N_FFT // 2
    out = out[pad:pad + length]
    norm = norm[pad:pad + length]
    return out / np.where(norm > 1e-11, norm, 1.0)


class Separator:
    def __init__(self, model_path: Path, threads: int = 0) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_path), opts, providers=['CPUExecutionProvider'])
        self.model_path = Path(model_path)

    def chunk(self, x: np.ndarray, _k: int = 0) -> np.ndarray:
        """One CHUNK-sample 22.05 kHz chunk -> guitar estimate (same length)."""
        X = stft(x)
        r = chunk_rms(x)
        inp = np.stack([X.real, X.imag])[None].astype(np.float32) / np.float32(r)
        mask = self.sess.run(None, {INPUT_NAME: inp})[0][0].astype(np.float64)   # [2, 1024, T]
        mr, mi = mask[0], mask[1]
        Y = (mr * X.real - mi * X.imag) + 1j * (mr * X.imag + mi * X.real)
        return istft(Y, x.shape[-1])

    def separate_22k(self, x: np.ndarray) -> np.ndarray:
        return overlap_add(np.asarray(x, np.float64), self.chunk)

    def separate(self, x: np.ndarray, sr: int) -> np.ndarray:
        """Any-rate mono -> guitar estimate at the same rate and length."""
        x = np.asarray(x, np.float64)
        if sr == SR:
            return self.separate_22k(x)
        g = np.gcd(sr, SR)
        y = self.separate_22k(sps.resample_poly(x, SR // g, sr // g))
        z = sps.resample_poly(y, sr // g, SR // g)
        if z.size < x.size:
            z = np.pad(z, (0, x.size - z.size))
        return z[: x.size]


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    sr, data = wavfile.read(str(path))
    if data.dtype.kind == 'i':
        x = data.astype(np.float64) / float(np.iinfo(data.dtype).max + 1)
    elif data.dtype.kind == 'u':
        x = (data.astype(np.float64) - 128.0) / 128.0
    else:
        x = data.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def write_pcm16(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.round(np.asarray(x) * 32768.0), -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, y)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--threads', type=int, default=0, help='onnxruntime intra-op threads (0 = default)')
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    x, sr = read_mono(args.input)
    sep = Separator(args.model, args.threads)
    y = sep.separate(x, sr)
    write_pcm16(args.output, y, sr)
    print(json.dumps({'input_seconds': round(x.size / sr, 3), 'sample_rate': sr,
                      'seconds': round(time.perf_counter() - t0, 3)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())

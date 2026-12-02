// node --test bench/separator/test/  — STFT layout against a direct DFT, and the identity-mask round trip.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createStftEngine, applyMask, packModelInput, CHUNK, N_BINS, N_FRAMES, N_FFT, HOP } from '../dsp.mjs';
import { synthSignal } from '../signal.mjs';
import { loadFFT } from './fft-loader.mjs';

const { FFT, name } = await loadFFT();
console.log(`# FFT under test: ${name}`);
const eng = createStftEngine(FFT);
const x = synthSignal(CHUNK / 22050, 22050, 7).subarray(0, CHUNK);
const plane = N_BINS * N_FRAMES;
const re = new Float32Array(plane);
const im = new Float32Array(plane);
eng.stft(x, re, im);

function reflect(j, n) { const p = 2 * n - 2; const k = Math.abs(j) % p; return k >= n ? p - k : k; }

test('shapes: 259 frames of 1024 bins', () => {
  assert.equal(N_FRAMES, 259);
  assert.equal(CHUNK, 258 * HOP);
});

test('STFT bins equal a direct centred, reflect-padded, Hann-windowed DFT', () => {
  for (const [t, k] of [[0, 5], [1, 0], [100, 37], [258, 1023], [130, 512]]) {
    let sr = 0; let si = 0;
    for (let n = 0; n < N_FFT; n += 1) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * n) / N_FFT));
      const v = x[reflect(t * HOP + n - N_FFT / 2, CHUNK)] * w;
      sr += v * Math.cos((2 * Math.PI * k * n) / N_FFT);
      si -= v * Math.sin((2 * Math.PI * k * n) / N_FFT);
    }
    const scale = Math.max(1, Math.hypot(sr, si));
    assert.ok(Math.abs(re[k * N_FRAMES + t] - sr) / scale < 1e-4, `re t=${t} k=${k}`);
    assert.ok(Math.abs(im[k * N_FRAMES + t] - si) / scale < 1e-4, `im t=${t} k=${k}`);
  }
});

test('identity mask round trip reconstructs the chunk (SNR > 60 dB)', () => {
  const mask = new Float32Array(2 * plane);
  mask.fill(1, 0, plane);
  const yr = new Float32Array(plane);
  const yi = new Float32Array(plane);
  applyMask(mask, re, im, yr, yi);
  const y = eng.istft(yr, yi, new Float32Array(CHUNK));
  let s = 0; let e = 0;
  for (let i = 0; i < CHUNK; i += 1) { s += x[i] * x[i]; e += (x[i] - y[i]) ** 2; }
  const snr = 10 * Math.log10(s / e);
  assert.ok(snr > 60, `snr=${snr.toFixed(1)} dB`);
});

test('model input packs (re, im) / rms', () => {
  const out = packModelInput(re, im, 2, new Float32Array(2 * plane));
  assert.equal(out[17], re[17] / 2);
  assert.equal(out[plane + 17], im[17] / 2);
});

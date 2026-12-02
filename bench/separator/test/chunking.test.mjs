// node --test bench/separator/test/  (mirror of guitar_ear/separator/test_chunking.py)
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  CHUNK, OVERLAP, HOP, CONTRACT, planChunks, reflectPad, crossfadeWeights, overlapAdd,
} from '../chunking.mjs';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/chunking_v1.json', import.meta.url), 'utf8'));

test('constants match the Python contract fixture', () => {
  assert.equal(CONTRACT, fixture.contract);
  assert.equal(CHUNK, fixture.chunk);
  assert.equal(OVERLAP, fixture.overlap);
  assert.equal(HOP, fixture.hop);
});

test('chunk plans match Python for every fixture case', () => {
  for (const c of fixture.cases) {
    const p = planChunks(c.n);
    assert.deepEqual(
      { n: p.n, n_chunks: p.nChunks, pad_left: p.padLeft, pad_right: p.padRight, padded_len: p.paddedLen, last_start: p.starts.at(-1) },
      c,
      `n=${c.n}`,
    );
  }
  assert.equal(planChunks(22050 * 90).nChunks, 21);
});

test('cross-fade weights match Python and sum to one inside the signal', () => {
  const w = crossfadeWeights();
  for (const [i, v] of Object.entries(fixture.weights_at)) assert.ok(Math.abs(w[Number(i)] - v) < 1e-15, `w[${i}]`);
  const p = planChunks(22050 * 20 + 123);
  const wsum = new Float64Array(p.paddedLen);
  for (const s of p.starts) for (let i = 0; i < CHUNK; i += 1) wsum[s + i] += w[i];
  for (let i = p.padLeft; i < p.padLeft + p.n; i += 1) assert.ok(Math.abs(wsum[i] - 1) < 1e-12);
});

test('reflect padding matches Python (numpy reflect, folded)', () => {
  const r = fixture.reflect_pad_small;
  assert.deepEqual(Array.from(reflectPad(Float32Array.from(r.x), r.left, r.right)), r.y);
});

test('identity processing reconstructs the input', () => {
  for (const n of [1, 1000, CHUNK, 22050 * 13 + 5]) {
    const x = Float32Array.from({ length: n }, (_, i) => Math.sin(i * 0.37) + 0.1 * Math.cos(i * 0.011));
    const y = overlapAdd(x, c => c);
    let maxErr = 0;
    for (let i = 0; i < n; i += 1) maxErr = Math.max(maxErr, Math.abs(y[i] - x[i]));
    assert.ok(maxErr < 1e-6, `n=${n} maxErr=${maxErr}`);
  }
});

test('per-chunk gains cross-fade linearly', () => {
  const n = 22050 * 15;
  const y = overlapAdd(new Float32Array(n).fill(1), (c, k) => c.map(v => v * (k + 1)));
  const p = planChunks(n);
  for (let i = 1; i < n; i += 1) assert.ok(y[i] - y[i - 1] >= -1e-6);
  assert.ok(Math.abs(y[0] - 1) < 1e-6);
  assert.ok(Math.abs(y[p.starts[1] + CHUNK / 2 - p.padLeft] - 2) < 1e-6);
});

// node --test bench/separator/test/*.test.mjs — G1 verdict arithmetic.
import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluateG1, parseModelFile, factorFromEnv } from '../g1.mjs';

const run = (model, threads, totalSeconds, extra = {}) => ({
  job: { mode: 'model', model, ep: 'wasm', threads }, ok: true, totalSeconds, modelMB: 3, threadsEffective: threads,
  rss: { peakRendererMB: 300 }, ...extra,
});

test('model file names parse', () => {
  assert.deepEqual(parseModelFile('sep-c_small.int8.onnx'), { variant: 'c_small', precision: 'int8' });
});

test('hosted pass/fail and scaled laptop bands', () => {
  const r = evaluateG1({ meta: { env: { crossOriginIsolated: true } }, runs: [
    run('sep-c.fp32.onnx', 1, 200), run('sep-c.fp32.onnx', 4, 80),
    run('sep-c.int8.onnx', 1, 100), run('sep-c.int8.onnx', 4, 40),
    run('sep-c_small.int8.onnx', 4, 10),
  ] }, [0.5, 2]);
  assert.equal(r.summary.c.hostedVerdict, 'PASS');                     // int8 MT 40 s <= 45
  assert.equal(r.summary.c.laptopEstimate.verdict.startsWith('UNCERTAIN'), true); // 20..80 s vs 60
  assert.equal(r.summary.c_small.laptopEstimate.verdict, 'likely PASS'); // 5..20 s
  assert.ok(r.lines.some(l => l.includes('SCALED-ESTIMATE ASSUMPTION')));
});

test('size over 15 MB fails the hosted verdict; non-isolated page is flagged', () => {
  const r = evaluateG1({ meta: { env: { crossOriginIsolated: false } }, runs: [run('sep-c.fp32.onnx', 4, 10, { modelMB: 20 })] });
  assert.equal(r.summary.c.hostedVerdict, 'FAIL');
  assert.ok(r.lines.some(l => l.startsWith('WARNING')));
});

test('factor override from env', () => {
  assert.deepEqual(factorFromEnv({ SEP_LAPTOP_FACTOR_RANGE: '0.8,1.2' }), [0.8, 1.2]);
  assert.throws(() => factorFromEnv({ SEP_LAPTOP_FACTOR_RANGE: '2,1' }));
});

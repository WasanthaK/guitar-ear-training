// Browser side of the P1 separator speed probe (docs/SEPARATOR_PLAN.md section 6 P1, gate G1).
// One page load = one job (ORT's WASM thread count is fixed once WASM starts), so the page
// reloads itself between jobs. Headless runs (run-headless.mjs) pass one job in the URL and
// read window.__sepResult.
//
// Timed pipeline for 90 s of 22.05 kHz mono audio, per chunk (contract v1, chunking.mjs):
//   reflect-pad -> RMS -> JS STFT (fft.js) -> ORT session.run -> complex mask -> JS iSTFT ->
//   linear cross-fade overlap-add. Session creation is timed separately.

import FFT from '/vendor/fft.mjs';
import { planChunks, reflectPad, createOverlapAdd, chunkRms } from './chunking.mjs';
import { createStftEngine, applyMask, packModelInput, CHUNK, N_BINS, N_FRAMES, SAMPLE_RATE } from './dsp.mjs';
import { synthSignal } from './signal.mjs';

export const AUDIO_SECONDS = 90;
const now = () => performance.now();
const round = (v, d = 3) => Math.round(v * 10 ** d) / 10 ** d;

function stats(ms) {
  const s = [...ms].sort((a, b) => a - b);
  if (!s.length) return null;
  const q = p => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
  return { n: s.length, min: round(s[0], 1), median: round(q(0.5), 1), p90: round(q(0.9), 1), max: round(s.at(-1), 1),
    mean: round(s.reduce((a, b) => a + b, 0) / s.length, 1) };
}

export async function webgpuInfo() {
  if (!globalThis.navigator?.gpu) return { available: false, reason: 'navigator.gpu missing' };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { available: false, reason: 'requestAdapter() returned null' };
    const info = adapter.info || {};
    return { available: true, vendor: info.vendor || '', architecture: info.architecture || '',
      device: info.device || '', description: info.description || '', isFallbackAdapter: Boolean(adapter.isFallbackAdapter ?? info.isFallbackAdapter) };
  } catch (error) {
    return { available: false, reason: String(error?.message || error) };
  }
}

export function environment() {
  return {
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency,
    deviceMemoryGB: navigator.deviceMemory ?? null,
    crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
    sharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
  };
}

async function loadOrt(ep) {
  // wasm: the same bundle the product imports ('onnxruntime-web/wasm'); webgpu needs a bundle with the EP.
  const candidates = ep === 'webgpu'
    ? ['/ort/ort.webgpu.min.mjs', '/ort/ort.all.min.mjs', '/ort/ort.min.mjs']
    : ['/ort/ort.wasm.min.mjs', '/ort/ort.min.mjs'];
  const errors = [];
  for (const url of candidates) {
    try {
      const mod = await import(url);
      const ort = mod.InferenceSession ? mod : mod.default;
      if (ort?.InferenceSession) return { ort, bundle: url };
      errors.push(`${url}: no InferenceSession export`);
    } catch (error) {
      errors.push(`${url}: ${error?.message || error}`);
    }
  }
  throw new Error(`could not load onnxruntime-web: ${errors.join(' | ')}`);
}

async function measureMemory() {
  const out = { jsHeapUsedMB: null, uaSpecificMB: null, uaSpecificNote: null };
  if (performance.memory) out.jsHeapUsedMB = round(performance.memory.usedJSHeapSize / 1e6, 1);
  if (globalThis.crossOriginIsolated && performance.measureUserAgentSpecificMemory) {
    try {
      const r = await Promise.race([
        performance.measureUserAgentSpecificMemory(),
        new Promise((_, reject) => setTimeout(() => reject(new Error('timed out after 30 s')), 30000)),
      ]);
      out.uaSpecificMB = round(r.bytes / 1e6, 1);
      out.uaSpecificNote = 'Chrome measureUserAgentSpecificMemory at the next GC after the run; can under-count, informational only (headless runs use peak renderer RSS for G1)';
    } catch (error) {
      out.uaSpecificNote = `unavailable: ${error?.message || error}`;
    }
  } else {
    out.uaSpecificNote = 'unavailable (needs crossOriginIsolated and Chrome 89+)';
  }
  return out;
}

// job: { mode: 'model' | 'dsp', model: 'sep-c.int8.onnx', ep: 'wasm' | 'webgpu', threads: 1 | 4 }
export async function runJob(job, log = () => {}) {
  const env = environment();
  const result = { job, env, ok: false, startedAt: new Date().toISOString() };
  const x = synthSignal(AUDIO_SECONDS, SAMPLE_RATE);
  const plan = planChunks(x.length);
  const eng = createStftEngine(FFT);
  const plane = N_BINS * N_FRAMES;
  const re = new Float32Array(plane);
  const im = new Float32Array(plane);
  const yr = new Float32Array(plane);
  const yi = new Float32Array(plane);
  const input = new Float32Array(2 * plane);
  const chunkOut = new Float32Array(CHUNK);
  const identityMask = new Float32Array(2 * plane).fill(1, 0, plane);

  let session = null;
  let ort = null;
  if (job.mode === 'model') {
    const loaded = await loadOrt(job.ep);
    ort = loaded.ort;
    result.ortBundle = loaded.bundle;
    result.ortVersion = ort.env?.versions?.web ?? ort.env?.versions?.common ?? null;
    ort.env.wasm.numThreads = job.threads;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = '/ort/';
    result.threadsEffective = job.ep === 'wasm' ? (env.crossOriginIsolated ? job.threads : 1) : null;
    if (job.ep === 'webgpu') result.webgpu = await webgpuInfo();
    const t0 = now();
    const res = await fetch(`/models/${encodeURIComponent(job.model)}`, { cache: 'no-store' });
    if (!res.ok) throw new Error(`model fetch failed: HTTP ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    result.modelBytes = bytes.byteLength;
    result.modelMB = round(bytes.byteLength / 1e6, 2);
    const t1 = now();
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: [job.ep],
      graphOptimizationLevel: 'all',
    });
    result.fetchSeconds = round((t1 - t0) / 1000);
    result.sessionCreateSeconds = round((now() - t1) / 1000);
    result.inputNames = session.inputNames;
    result.outputNames = session.outputNames;
    log(`session ready in ${result.sessionCreateSeconds}s (${job.model}, ${job.ep}, threads=${job.threads})`);
  }

  const perChunk = [];
  let stftMs = 0; let modelMs = 0; let istftMs = 0; let olaMs = 0;
  const tStart = now();
  const padded = reflectPad(x, plan.padLeft, plan.padRight);
  const ola = createOverlapAdd(plan);
  for (let k = 0; k < plan.nChunks; k += 1) {
    const s = plan.starts[k];
    const chunk = padded.subarray(s, s + CHUNK);
    const a = now();
    const rms = chunkRms(chunk);
    eng.stft(chunk, re, im);
    packModelInput(re, im, rms, input);
    const b = now();
    let mask = identityMask;
    if (session) {
      const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 2, N_BINS, N_FRAMES]) });
      mask = (out.mask ?? out[session.outputNames[0]]).data;
    }
    const c = now();
    applyMask(mask, re, im, yr, yi);
    eng.istft(yr, yi, chunkOut);
    const d = now();
    ola.add(k, chunkOut);
    const e = now();
    stftMs += b - a; modelMs += c - b; istftMs += d - c; olaMs += e - d;
    perChunk.push({ k, stftMs: round(b - a, 1), modelMs: round(c - b, 1), istftMs: round(d - c, 1), totalMs: round(e - a, 1) });
    if (k === 0 || (k + 1) % 5 === 0 || k + 1 === plan.nChunks) log(`chunk ${k + 1}/${plan.nChunks}: model ${round(c - b, 0)} ms`);
  }
  const y = ola.finish();
  const totalS = (now() - tStart) / 1000;

  Object.assign(result, {
    ok: true,
    audioSeconds: AUDIO_SECONDS,
    sampleRate: SAMPLE_RATE,
    nChunks: plan.nChunks,
    modelInputSeconds: round(plan.nChunks * CHUNK / SAMPLE_RATE, 2),
    totalSeconds: round(totalS),
    rtf: round(totalS / AUDIO_SECONDS, 4),
    stftSeconds: round(stftMs / 1000),
    modelSeconds: round(modelMs / 1000),
    istftSeconds: round(istftMs / 1000),
    olaSeconds: round(olaMs / 1000),
    firstChunkModelMs: perChunk[0]?.modelMs ?? null,
    modelMsStats: stats(perChunk.map(p => p.modelMs)),
    modelMsStatsExclFirst: stats(perChunk.slice(1).map(p => p.modelMs)),
    chunkMsStats: stats(perChunk.map(p => p.totalMs)),
    perChunk,
  });
  if (job.mode === 'dsp') {
    let sp = 0; let ep = 0;
    for (let i = 0; i < x.length; i += 1) { sp += x[i] * x[i]; ep += (x[i] - y[i]) ** 2; }
    result.reconstructionSnrDb = round(10 * Math.log10(sp / Math.max(ep, 1e-30)), 1);
  } else {
    let finite = true;
    for (let i = 0; i < y.length; i += 997) if (!Number.isFinite(y[i])) { finite = false; break; }
    result.outputFinite = finite;
  }
  result.memory = await measureMemory();
  if (session?.release) await session.release();
  result.finishedAt = new Date().toISOString();
  return result;
}

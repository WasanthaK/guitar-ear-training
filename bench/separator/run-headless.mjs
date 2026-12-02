// Headless-Chrome driver for the separator speed probe (used by .github/workflows/sep-browser-speed.yml).
//
//   node run-headless.mjs [--threads 1,4] [--models a.onnx,b.onnx] [--out results/results.json]
//                         [--timeout-min 20] [--no-webgpu] [--webgpu-fallback]
//
// Starts serve.mjs on a free port, launches puppeteer's pinned Chrome for Testing (or
// PUPPETEER_EXECUTABLE_PATH), runs one page load per job, writes one JSON file and prints a
// SEP_BENCH line per job plus the G1 block. Jobs: DSP self-check; every model x every thread
// count on WASM; every fp32 model on WebGPU if the browser exposes an adapter.

import { execFileSync } from 'node:child_process';
import { mkdirSync, readdirSync, writeFileSync, existsSync, readFileSync } from 'node:fs';
import { cpus, totalmem, platform, release } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer';
import { createServer, listen } from './serve.mjs';
import { evaluateG1, factorFromEnv } from './g1.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

const threads = arg('threads', '1,4').split(',').map(Number).filter(n => n > 0);
const outPath = arg('out', join(HERE, 'results', 'results.json'));
const timeoutMs = Number(arg('timeout-min', '20')) * 60_000;
const tryWebgpu = !process.argv.includes('--no-webgpu');
const modelsDir = join(HERE, 'models');
const models = (arg('models', '') || (existsSync(modelsDir) ? readdirSync(modelsDir).filter(f => f.endsWith('.onnx')).sort().join(',') : ''))
  .split(',').filter(Boolean);
if (!models.length) {
  console.error('No models: run guitar_ear/separator/export_onnx.py --out-dir bench/separator/models first.');
  process.exit(2);
}

const server = createServer({ coi: true });
const port = await listen(server, 0);
const base = `http://127.0.0.1:${port}/`;
const browser = await puppeteer.launch({
  headless: true,
  // SEP_CHROME_NO_SANDBOX=1 only as a fallback where the OS blocks Chrome's sandbox.
  args: ['--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check',
    ...(process.env.SEP_CHROME_NO_SANDBOX === '1' ? ['--no-sandbox'] : [])],
});
const browserVersion = await browser.version();

// Peak RSS of Chrome's processes while a job runs (Linux/macOS `ps`). The largest single
// process is the page's renderer, which holds the WASM heap and ORT's thread pool.
function chromeRss(rootPid) {
  try {
    const rows = execFileSync('ps', ['-e', '-o', 'pid=,ppid=,rss='], { encoding: 'utf8' })
      .trim().split('\n').map(l => l.trim().split(/\s+/).map(Number));
    const kids = new Map();
    for (const [pid, ppid] of rows) (kids.get(ppid) ?? kids.set(ppid, []).get(ppid)).push(pid);
    const rss = new Map(rows.map(([pid, , kb]) => [pid, kb]));
    const stack = [rootPid];
    let total = 0; let max = 0;
    while (stack.length) {
      const pid = stack.pop();
      const kb = rss.get(pid) ?? 0;
      total += kb; max = Math.max(max, kb);
      stack.push(...(kids.get(pid) ?? []));
    }
    return { totalMB: total / 1024, maxProcessMB: max / 1024 };
  } catch {
    return null;
  }
}

function startRssSampler() {
  const pid = browser.process()?.pid;
  const peak = { totalMB: 0, maxProcessMB: 0, samples: 0 };
  if (!pid) return { stop: () => null };
  const timer = setInterval(() => {
    const r = chromeRss(pid);
    if (!r) return;
    peak.samples += 1;
    peak.totalMB = Math.max(peak.totalMB, r.totalMB);
    peak.maxProcessMB = Math.max(peak.maxProcessMB, r.maxProcessMB);
  }, 500);
  return {
    stop: () => {
      clearInterval(timer);
      return peak.samples ? { peakChromeTotalMB: Math.round(peak.totalMB), peakRendererMB: Math.round(peak.maxProcessMB), samples: peak.samples, note: 'peak RSS sampled every 0.5 s; peakRendererMB = largest single Chrome process (normally the page renderer)' } : null;
    },
  };
}

async function inPage(url, fn) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(String(e?.message || e)));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  try {
    await page.goto(url, { waitUntil: 'load' });
    return await fn(page, errors);
  } finally {
    await page.close();
  }
}

// Environment probe (crossOriginIsolated, cores, WebGPU adapter).
let env;
try {
  env = await inPage(`${base}?probe=1`, page => page.evaluate(async () => {
    const m = await import('/bench.mjs');
    return { env: m.environment(), webgpu: await m.webgpuInfo() };
  }));
} catch (error) {
  console.log(`SEP_FAILED page could not load the bench modules (npm install done?): ${error?.message || error}`);
  await browser.close();
  server.close();
  process.exit(1);
}
console.log(`SEP_ENV chrome=${browserVersion} crossOriginIsolated=${env.env.crossOriginIsolated} hardwareConcurrency=${env.env.hardwareConcurrency} webgpu=${env.webgpu.available ? `available (${env.webgpu.vendor} ${env.webgpu.architecture}${env.webgpu.isFallbackAdapter ? ', FALLBACK/software adapter' : ''})` : `unavailable (${env.webgpu.reason})`}`);

const jobs = [{ mode: 'dsp' }];
for (const model of models) for (const t of threads) jobs.push({ mode: 'model', model, ep: 'wasm', threads: t });
// A software (SwiftShader) adapter says nothing about laptop GPUs and is very slow: skip it
// unless --webgpu-fallback is given.
const webgpuUsable = env.webgpu.available && (!env.webgpu.isFallbackAdapter || process.argv.includes('--webgpu-fallback'));
console.log(`SEP_WEBGPU ${webgpuUsable ? 'will run fp32 models on WebGPU' : `unavailable for timing (${env.webgpu.available ? 'only a software fallback adapter' : env.webgpu.reason})`}`);
if (tryWebgpu && webgpuUsable) {
  for (const model of models.filter(m => m.includes('.fp32.'))) jobs.push({ mode: 'model', model, ep: 'webgpu', threads: 1 });
}

const runs = [];
for (const job of jobs) {
  const q = new URLSearchParams({ auto: '1', mode: job.mode, ...(job.model ? { model: job.model, ep: job.ep, threads: String(job.threads) } : {}) });
  const t0 = Date.now();
  let result;
  const sampler = startRssSampler();
  try {
    result = await inPage(`${base}?${q}`, async (page, errors) => {
      await page.waitForFunction(() => window.__sepDone === true, { timeout: timeoutMs, polling: 1000 });
      const r = await page.evaluate(() => window.__sepResult);
      if (errors.length) r.pageErrors = errors.slice(0, 20);
      return r;
    });
  } catch (error) {
    result = { job, ok: false, error: `driver: ${error?.message || error}` };
  }
  result.rss = sampler.stop();
  result.wallSecondsIncludingPageLoad = Math.round((Date.now() - t0) / 100) / 10;
  runs.push(result);
  const name = job.mode === 'dsp' ? 'dsp-selfcheck' : `${job.model} ep=${job.ep}${job.ep === 'wasm' ? ` threads=${job.threads}` : ''}`;
  if (!result.ok) {
    console.log(`SEP_BENCH ${name} ERROR ${result.error}`);
  } else if (job.mode === 'dsp') {
    console.log(`SEP_BENCH ${name} total=${result.totalSeconds}s stft=${result.stftSeconds}s istft=${result.istftSeconds}s reconstruction_snr=${result.reconstructionSnrDb}dB`);
  } else {
    console.log(`SEP_BENCH ${name} total=${result.totalSeconds}s (90 s audio, ${result.nChunks} chunks, RTF ${result.rtf}) model=${result.modelSeconds}s stft=${result.stftSeconds}s istft=${result.istftSeconds}s `
      + `chunk_model_ms median=${result.modelMsStats?.median} first=${result.firstChunkModelMs} max=${result.modelMsStats?.max} session=${result.sessionCreateSeconds}s size=${result.modelMB}MB `
      + `threads_effective=${result.threadsEffective ?? '-'} peak_renderer_rss=${result.rss?.peakRendererMB ?? 'n/a'}MB finite=${result.outputFinite}`);
  }
}

await browser.close();
server.close();

let exportReport = null;
const rp = join(modelsDir, 'export_report.json');
if (existsSync(rp)) exportReport = JSON.parse(readFileSync(rp, 'utf8'));
let puppeteerVersion = null;
try { puppeteerVersion = JSON.parse(readFileSync(join(HERE, 'node_modules', 'puppeteer', 'package.json'), 'utf8')).version; } catch { /* not local */ }
const results = {
  source: 'run-headless',
  meta: {
    finishedAt: new Date().toISOString(),
    chrome: browserVersion,
    puppeteer: puppeteerVersion,
    node: process.version,
    host: { platform: platform(), release: release(), cpuModel: cpus()[0]?.model, logicalCpus: cpus().length, totalMemGB: Math.round(totalmem() / 1e8) / 10 },
    githubRunner: process.env.GITHUB_ACTIONS ? { os: process.env.RUNNER_OS, arch: process.env.RUNNER_ARCH, name: process.env.RUNNER_NAME, environment: process.env.RUNNER_ENVIRONMENT } : null,
    env: env.env,
    webgpu: env.webgpu,
    ortVersion: runs.find(r => r.ortVersion)?.ortVersion ?? null,
  },
  exportReport,
  runs,
};
const g1 = evaluateG1(results, factorFromEnv());
results.g1 = g1;
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(results, null, 2));
console.log('');
for (const line of g1.lines) console.log(line);
console.log(`SEP_RESULTS ${outPath}`);
const dspFailed = runs.some(r => r.job?.mode === 'dsp' && !r.ok);
const anyModelOk = runs.some(r => r.job?.mode === 'model' && r.ok);
if (dspFailed || !anyModelOk) console.log(`SEP_FAILED dsp_failed=${dspFailed} any_model_run_ok=${anyModelOk}`);
process.exit(dspFailed || !anyModelOk ? 1 : 0);

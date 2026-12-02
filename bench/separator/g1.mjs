// Gate G1 verdict from speed-probe results (docs/SEPARATOR_PLAN.md section 5.3):
//   owner laptop: <= 60 s WASM multi-thread and <= 120 s single-thread for 90 s of audio;
//   hosted headless Chrome (4 vCPU): <= 45 s; peak memory <= 600 MB; model size <= 15 MB.
// A hosted runner is not a laptop, so the laptop lines here are SCALED ESTIMATES with the
// assumption printed next to them. The owner's own laptop run (README.md) is what decides G1.

export const LIMITS = { laptopMultiS: 60, laptopSingleS: 120, hostedS: 45, memoryMB: 600, sizeMB: 15 };

// Laptop speed relative to the hosted runner for this WASM workload, as [slowest, fastest].
// ASSUMPTION (not measured): ubuntu-latest = 4 vCPU = 2 physical cores with SMT on a server CPU;
// a typical 2021+ laptop has 4-8 physical cores (so 4 WASM threads scale better) but lower
// sustained clocks and thermal limits. 0.7x-1.5x of the runner covers a throttled budget laptop
// up to a recent mid-range one. Override with SEP_LAPTOP_FACTOR_RANGE="lo,hi".
export const DEFAULT_LAPTOP_FACTOR = [0.7, 1.5];

export function parseModelFile(file) {
  const m = /^sep-(.+)\.(fp32|int8)\.onnx$/.exec(file || '');
  return m ? { variant: m[1], precision: m[2] } : { variant: file || '?', precision: '?' };
}

function laptopVerdict(raw, limit, [lo, hi]) {
  const best = raw / hi;
  const worst = raw / lo;
  const verdict = worst <= limit ? 'likely PASS' : best > limit ? 'likely FAIL' : 'UNCERTAIN (needs the laptop run)';
  return { best: Math.round(best * 10) / 10, worst: Math.round(worst * 10) / 10, verdict };
}

export function evaluateG1(results, factor = DEFAULT_LAPTOP_FACTOR) {
  const lines = [];
  const variants = {};
  const runs = (results.runs || []).filter(r => r.job?.mode === 'model');
  const coi = results.meta?.env?.crossOriginIsolated ?? runs.find(r => r.env)?.env?.crossOriginIsolated;
  for (const r of runs) {
    const { variant, precision } = parseModelFile(r.job.model);
    const v = (variants[variant] ??= {});
    const p = (v[precision] ??= { multi: null, single: null, webgpu: null, sizeMB: null, memoryMB: null, errors: [] });
    if (!r.ok) { p.errors.push(`${r.job.ep}/${r.job.threads}: ${r.error}`); continue; }
    p.sizeMB = r.modelMB;
    const mem = r.rss?.peakRendererMB ?? null;   // headless runs; the laptop page has no RSS probe
    if (mem != null) p.memoryMB = Math.max(p.memoryMB ?? 0, mem);
    if (r.job.ep === 'webgpu') p.webgpu = r.totalSeconds;
    else if (r.job.threads === 1) p.single = r.totalSeconds;
    else if (p.multi == null || r.totalSeconds < p.multi.totalSeconds) p.multi = { totalSeconds: r.totalSeconds, threads: r.job.threads, effective: r.threadsEffective };
  }

  lines.push(`G1 limits: laptop <= ${LIMITS.laptopMultiS} s multi-thread, <= ${LIMITS.laptopSingleS} s single-thread; hosted 4-vCPU headless Chrome <= ${LIMITS.hostedS} s; memory <= ${LIMITS.memoryMB} MB; size <= ${LIMITS.sizeMB} MB (90 s of audio).`);
  lines.push(`SCALED-ESTIMATE ASSUMPTION: typical laptop = ${factor[0]}x to ${factor[1]}x the hosted runner's speed for this WASM workload (laptop seconds = runner seconds / factor). Not measured; the owner's laptop run decides G1.`);
  if (coi === false) lines.push('WARNING: page was NOT crossOriginIsolated, so "multi-thread" runs actually used 1 thread.');

  const summary = {};
  for (const [variant, precs] of Object.entries(variants)) {
    let hostedPass = false;
    let laptopBest = null;
    for (const [precision, p] of Object.entries(precs)) {
      const parts = [`G1 ${variant} ${precision}:`];
      if (p.multi) {
        const ok = p.multi.totalSeconds <= LIMITS.hostedS;
        const sizeOk = p.sizeMB == null || p.sizeMB <= LIMITS.sizeMB;
        const memOk = p.memoryMB == null || p.memoryMB <= LIMITS.memoryMB;
        hostedPass ||= ok && sizeOk && memOk;
        parts.push(`RAW hosted MT(${p.multi.threads} thr) ${p.multi.totalSeconds} s [${ok ? 'PASS' : 'FAIL'} <= ${LIMITS.hostedS}]`);
        const est = laptopVerdict(p.multi.totalSeconds, LIMITS.laptopMultiS, factor);
        parts.push(`| SCALED laptop MT est ${est.best}-${est.worst} s -> ${est.verdict}`);
        if (!laptopBest || est.worst < laptopBest.worst) laptopBest = { ...est, precision, kind: 'MT' };
      } else {
        parts.push('RAW hosted MT n/a');
      }
      if (p.single != null) {
        const est = laptopVerdict(p.single, LIMITS.laptopSingleS, factor);
        parts.push(`| RAW hosted ST ${p.single} s | SCALED laptop ST est ${est.best}-${est.worst} s -> ${est.verdict}`);
      }
      if (p.webgpu != null) parts.push(`| WebGPU ${p.webgpu} s`);
      parts.push(`| size ${p.sizeMB ?? '?'} MB [${p.sizeMB != null && p.sizeMB <= LIMITS.sizeMB ? 'ok' : 'CHECK'}]`);
      parts.push(`| peak renderer RSS ${p.memoryMB ?? 'not measured'}${p.memoryMB != null ? ` MB [${p.memoryMB <= LIMITS.memoryMB ? 'ok' : 'OVER'}]` : ''}`);
      if (p.errors.length) parts.push(`| ERRORS: ${p.errors.join('; ')}`);
      lines.push(parts.join(' '));
    }
    const anyMulti = Object.values(precs).some(p => p.multi);
    const hostedVerdict = !anyMulti ? 'NO DATA' : hostedPass ? 'PASS' : 'FAIL';
    summary[variant] = { hostedVerdict, laptopEstimate: laptopBest };
    lines.push(`G1_VERDICT ${variant}: hosted=${hostedVerdict} (best of fp32/int8, raw measurement)`
      + ` | laptop MT=${laptopBest ? `${laptopBest.verdict} (${laptopBest.precision}, est ${laptopBest.best}-${laptopBest.worst} s, SCALED ESTIMATE)` : 'n/a'}`);
  }
  return { lines, summary, factor, limits: LIMITS };
}

export function factorFromEnv(env = process.env) {
  const raw = env.SEP_LAPTOP_FACTOR_RANGE;
  if (!raw) return DEFAULT_LAPTOP_FACTOR;
  const [lo, hi] = raw.split(',').map(Number);
  if (!(lo > 0 && hi >= lo)) throw new Error(`bad SEP_LAPTOP_FACTOR_RANGE: ${raw}`);
  return [lo, hi];
}

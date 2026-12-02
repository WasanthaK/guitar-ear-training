// Deterministic synthetic test signal: 22.05 kHz mono, plucked harmonic notes over a bass line
// and a little noise. Content does not matter for a speed test on random weights; it only has
// to be realistic in level and band-limited enough for the DSP self-check.

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function synthSignal(seconds = 90, sampleRate = 22050, seed = 20261202) {
  const n = Math.round(seconds * sampleRate);
  const x = new Float32Array(n);
  const rand = mulberry32(seed);
  const notes = [82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 220.0, 164.81];
  const noteLen = Math.round(0.5 * sampleRate);
  for (let start = 0, i = 0; start < n; start += noteLen, i += 1) {
    const f0 = notes[i % notes.length] * (1 + 0.01 * (rand() - 0.5));
    const end = Math.min(n, start + 2 * noteLen);
    for (let h = 1; h <= 12 && f0 * h < 8000; h += 1) {
      const amp = 0.18 / h;
      const decay = 2.5 + h;
      const phase = 2 * Math.PI * rand();
      for (let j = start; j < end; j += 1) {
        const t = (j - start) / sampleRate;
        x[j] += amp * Math.exp(-decay * t) * Math.sin(2 * Math.PI * f0 * h * t + phase);
      }
    }
  }
  for (let j = 0; j < n; j += 1) {
    const t = j / sampleRate;
    x[j] += 0.12 * Math.sin(2 * Math.PI * 55 * t) + 0.003 * (rand() * 2 - 1);
  }
  return x;
}

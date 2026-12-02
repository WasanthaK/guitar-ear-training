// fft.js (the product's FFT) when installed, else the reference FFT. Reports which one ran.
import RefFFT from './ref-fft.mjs';

export async function loadFFT() {
  try {
    const mod = await import('fft.js');
    return { FFT: mod.default ?? mod, name: 'fft.js' };
  } catch {
    return { FFT: RefFFT, name: 'ref-fft (fft.js not installed)' };
  }
}

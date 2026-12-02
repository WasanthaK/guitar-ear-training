// Minimal radix-2 complex FFT with the subset of the fft.js 4.x API that dsp.mjs uses
// (createComplexArray, realTransform, inverseTransform; interleaved re/im; inverse scaled 1/N).
// Used only by the Node tests when fft.js is not installed (e.g. an offline checkout).
export default class RefFFT {
  constructor(size) {
    if (size < 2 || (size & (size - 1))) throw new Error('size must be a power of two');
    this.size = size;
    this.rev = new Uint32Array(size);
    const bits = Math.log2(size);
    for (let i = 0; i < size; i += 1) {
      let r = 0;
      for (let b = 0; b < bits; b += 1) r |= ((i >>> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
  }

  createComplexArray() { return new Float64Array(2 * this.size); }

  _transform(out, data, inverse) {
    const n = this.size;
    for (let i = 0; i < n; i += 1) {
      const r = this.rev[i];
      out[2 * r] = data[2 * i];
      out[2 * r + 1] = data[2 * i + 1];
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (inverse ? 2 : -2) * Math.PI / len;
      for (let i = 0; i < n; i += len) {
        for (let j = 0; j < len / 2; j += 1) {
          const wr = Math.cos(ang * j);
          const wi = Math.sin(ang * j);
          const a = 2 * (i + j);
          const b = 2 * (i + j + len / 2);
          const xr = out[b] * wr - out[b + 1] * wi;
          const xi = out[b] * wi + out[b + 1] * wr;
          out[b] = out[a] - xr;
          out[b + 1] = out[a + 1] - xi;
          out[a] += xr;
          out[a + 1] += xi;
        }
      }
    }
    if (inverse) for (let i = 0; i < 2 * n; i += 1) out[i] /= n;
  }

  realTransform(out, input) {
    const c = this.createComplexArray();
    for (let i = 0; i < this.size; i += 1) c[2 * i] = input[i];
    this._transform(out, c, false);
  }

  inverseTransform(out, data) { this._transform(out, data, true); }
}

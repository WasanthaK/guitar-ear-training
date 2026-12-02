# Separator speed probe (P1, gate G1)

Times the random-weight `guitar-sep-v1` separator (docs/SEPARATOR_PLAN.md §3.2) in Chrome with onnxruntime-web 1.29.0, the version the extension uses. The audio is 90 s of synthetic 22.05 kHz mono. The JS STFT uses fft.js. Chunks are 6 s with 25 % overlap and a linear cross-fade (contract v1, §7.3). The weights are random, so this measures **speed only**.

G1 asks for ≤ 60 s with multi-thread WASM and ≤ 120 s single-thread on the owner's laptop. The hosted workflow `sep-browser-speed.yml` runs the same page in headless Chrome on a 4-vCPU GitHub runner. That gives raw runner numbers plus a clearly labelled scaled estimate. This page gives the real laptop number.

## Run it on your laptop (Chrome, about 15–30 min)

1. **Export the models** (once, from the repo root, with the repo venv; it needs `torch`, `onnx` and `onnxruntime`. If one is missing: `pip install onnx==1.17.0 onnxruntime==1.20.1`):

   ```
   C:\guitar-ear-data\venvs\youtube-music-notes-py311\Scripts\python.exe guitar_ear\separator\export_onnx.py --variant c,c_ftx,c_small --out-dir bench\separator\models
   ```

2. **Start the page server** (Node 20+):

   ```
   cd bench\separator
   npm install --omit=dev
   node serve.mjs
   ```

3. **Open http://127.0.0.1:8173 in Chrome** (laptop on mains power, other heavy apps closed). Check that the header says `crossOriginIsolated: true`, click **Run all**, and keep the tab in front until the status reads "All jobs done". Then click **Download results JSON** and send that file. The page reloads itself between jobs; that's expected.

The `--omit=dev` flag skips puppeteer, which only the headless workflow needs.

## Files

| File | What |
|---|---|
| `index.html`, `bench.mjs` | the page: job queue, timing, results JSON |
| `dsp.mjs` | STFT/iSTFT (n_fft 2048, hop 512, Hann, center, bins 0–1023) with an injected FFT (fft.js) |
| `chunking.mjs` | chunking contract v1; mirrors `guitar_ear/separator/chunking.py` (shared fixture in `test/fixtures/`) |
| `signal.mjs` | deterministic synthetic test signal |
| `serve.mjs` | static server with COOP/COEP headers (needed for multi-thread WASM) |
| `run-headless.mjs`, `g1.mjs` | headless-Chrome driver and G1 verdict, used by the workflow |
| `test/` | `npm test` (node --test): chunking vs Python fixture, STFT vs direct DFT, G1 arithmetic |

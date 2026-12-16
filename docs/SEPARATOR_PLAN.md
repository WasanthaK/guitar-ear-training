# Own guitar separator `ours-v1`: plan (S4-03a)

Date: 2026-12-02. Input to the 16 Jan model decision (S4-03). This plan covers training our own guitar-vs-rest separator on CC BY data only, exporting it to ONNX, running it in the extension (onnxruntime-web, WASM first), and judging it with eval-v1 through `eval-baseline.yml`.

Conventions: `[P#]` = a source opened for this plan (section 11). `[S#]` and `[U#]` = sources already cited in `docs/SEPARATION_OPTIONS.md` and `docs/LICENCES.md`. **ESTIMATE** = my arithmetic or judgement, not a measurement. **UNVERIFIED** = not confirmed from a primary page.

## 0. Summary

- **Why.** Separation is the biggest lever found so far. Demucs `htdemucs_6s` plus EXP-01 lifts band-mix final F1 at −6 dB from 0.194 to **0.423** (precision 0.332). But Demucs weights can't ship (SEPARATION_OPTIONS §8). Our own CC BY-trained separator is the only licence-clean route.
- **Model.** A band-split TFC-TDF U-Net with a small sequence bottleneck (DTTNet / Moises-Light / SCNet family). It works on the complex STFT at **22.05 kHz mono**, predicts a complex guitar mask plus a frame-level guitar-presence head, and has 2–3 M parameters (≤ 12 MB fp32, ≤ 4 MB int8). The STFT runs in JS, as the Guitar Ear log-mel does today.
- **Data.** Slakh2100-redux (CC BY 4.0, 104.3 GB, 145 h of mixtures) with Track00018–Track00020 removed. GuitarSet players 00–03 for training and 04 for validation (05 never). Guitar-TECHS (5 h 12 min). NSynth non-guitar notes as distractors. Everything is mixed on the fly at −18…+12 dB guitar-to-backing, with most examples between −12 and +6 dB.
- **Compute.** Built to fit 2–3 GB of VRAM: AMP, batch ≤ 16 with a probe, gradient accumulation, hard VRAM cap, resumable sessions of a few hours each. **Total ≈ 35–60 GPU-hours on the RTX 4090 (ESTIMATE)**, or about 3× longer on the 1080 Ti (fp32).
- **Gates.** The browser-speed gate on random weights (G1) comes *before* any GPU time. The decisive gate (G5) is hosted eval-v1 with `separate=ours-v1`: mix −6 dB final F1 ≥ 0.35 means ship behind a flag, and ≥ 0.42 means parity with Demucs.

## 1. Evidence and targets (eval-v1, hosted, 180 clips, final stage, pooled)

| Run | Clean F1 / P | Mix −6 dB F1 / P | Mix −12 dB F1 / P | TAB acc clean |
|---|---|---|---|---|
| Baseline (product `c8c4cd9`) | 0.491 / 0.434 | 0.136 / 0.101 | 0.074 / 0.062 | 0.500 |
| EXP-01 decoder keeps onsets | 0.664 / 0.587 | 0.194 / 0.144 | 0.126 / 0.107 | 0.513 |
| S4-01 phrase solver + EXP-01 | 0.665 | 0.202 | 0.130 | 0.564 (solver-only 0.642) |
| EXP-02 `htdemucs_6s` alone | 0.500 / 0.446 | 0.348 / 0.274 | 0.288 / 0.229 | 0.504 |
| **`htdemucs_6s` + EXP-01 (upper-bound target)** | **0.671 / 0.599** | **0.423 / 0.332** | **0.342 / 0.272** | 0.519 |
| `ours-v1` + current pipeline: worth shipping | no drop > 0.03 vs `none` | **≥ 0.35** | better than `none` (EVALUATION 8.4.1) | no drop > 0.01 |
| `ours-v1`: parity | — | **≥ 0.42** | ≥ 0.34 | — |

Sources: `docs/benchmarks/2026-12-01-*` (FINDINGS.md, COMPARISON.md, SUMMARY.md). With Demucs, Basic Pitch recall on the −6 dB mix rose from 0.755 to 0.861. Separation stops Basic Pitch from taking the backing's pitch for the guitar's.

Caveat that shapes the plan: the eval-v1 backing is BabySlakh, which uses the same renderer as our Slakh training backing. So eval-v1 **favours our model over Demucs** and overstates real-band quality (SEPARATION_OPTIONS §4.3). G5 parity is necessary but not sufficient. The out-of-domain listening check in P5 and open question 3 address this.

## 2. Data

### 2.1 Sources (licence-clean for free and paid tiers)

| Source | Licence | Size / hours (primary) | Role | Split used |
|---|---|---|---|---|
| Slakh2100-redux, Zenodo 4599666 | CC BY 4.0 [P1] | `slakh2100_flac_redux.tar.gz` **104.3 GB**, md5 `f4b71b6c45ac9b506f59788456b3f0c4`. 2,100 mixes, **145 h of mixtures**, mono 44.1 kHz 16-bit FLAC stems, duplicate-MIDI tracks moved to `omitted/` [P1]. Splits 1,500 / 375 / 225 [P2] | Guitar stems (target) and non-guitar stems (backing, hard negatives) | `train` for training, `validation` for checkpointing, `test` report-only. `omitted/` never used |
| — guitar hours in Slakh | — | **Not published.** Zenodo, the project page and the paper give no per-instrument hours [P1][P2][P3]. The paper only says each song has guitar, piano, bass and drums, each playing ≥ 50 notes [P3]. ESTIMATE: train split ≈ 104 h of mixtures (145 × 1500/2100), of which 40–90 h guitar-active. P0 measures the exact figure | — | — |
| BabySlakh v1, Zenodo 4603844 | CC BY 4.0 [U7] | 882.9 MB, first 20 Slakh tracks at 16 kHz [S17] | **Not used for separator training** (full Slakh at 44.1 kHz supersedes it). Its tracks 18–20 are the eval-v1 backing | — |
| GuitarSet v1.1.0, Zenodo 3371780 | CC BY 4.0 [U1] | 6 players, "just over 3 hours", 30.47 min per player, comp + solo [P4]. The mono mic is what `download_guitarset.py` fetches | Real acoustic guitar target, mixed over Slakh backing | Players **00–03 train** (≈ 2.0 h), **04 validation** (eval-v1 `dev`), **05 never** |
| Guitar-TECHS, Zenodo 14963133 | CC BY 4.0 [U21][U22] | **5 h 12 min 02 s**, 3 players, DI, amp mic, ego/exo stereo mics [P5]. ~4.1 GB [U22] | Real electric guitar (DI, amp, room). Misalignment of up to 100 ms is irrelevant for separation (audio targets only) | 85/15 per recording, by `stable_int(path)` |
| NSynth valid/test | CC BY 4.0 [U4] | Already downloaded (`download_nsynth.py`), 16 kHz, 4 s notes | Non-guitar notes (keyboard, mallet, organ, bass, string, synth_lead, brass, reed) as pitched distractors. Guitar family excluded, as in the existing code | Its own valid/test only |
| **Excluded** | MUSDB18(-HQ) "Other (Non-Commercial)" [U33]; MoisesDB BY-NC-SA [U35]; MedleyDB NC; SynthTab NC; IDMT NC-ND; anything rendered by or distilled from Demucs/RoFormer; any YouTube audio | — | NC data would block a paid tier (LICENCES §1.2, Q2). Pseudo-labels from Demucs would carry its unclear weights licence | — |

### 2.2 Leakage guards (built into code, not left to convention)

1. **Eval backing tracks.** In this repo's code, `assign_split(i, 20)` puts BabySlakh indices 0–13 in train, 14–16 in val and 17–19 in test. `build_eval_sets.babyslakh_pool` uses the test indices, which are **Track00018–Track00020**, as the backing for *both* eval-v1 `test` and `dev`. Which redux split directory these three tracks sit in is **UNVERIFIED**: the Slakh index was not reachable, and mirdata takes the split from the path [P6]. So `data_sep.py` has `EXCLUDED_TRACKS = {'Track00018', 'Track00019', 'Track00020'}`, applied by ID in every split. The P0 prep logs which directory each one was found in and fails if any appears in a training index.
2. **GuitarSet player 05.** `load_sep_sources(split, allow_test=False)` mirrors `data.load_manifest`: it raises `ValueError` on `split == 'test'` and asserts that no training or validation path stem starts with `05_` (`prepare_guitarset.split_for_track`). The trainer never passes `allow_test`. Only `eval_sep_sdr.py --report-test` may.
3. **Slakh `omitted/`** is skipped. The duplicate MIDI could match songs in val or test.
4. **The validation that drives checkpoint choice** uses Slakh `validation` plus eval-v1 `dev` (player 04). eval-v1 `test` (player 05) is scored once per frozen candidate (P5) and never used to choose anything (EVALUATION 1.3).
5. **No YouTube audio, no Demucs outputs, and no audio from the owner's local benchmark clips** may ever enter a training index (EVALUATION 8.1, LICENCES §7).

### 2.3 Preprocessing (P0, PC runner, data on D:)

**Storage rule (owner, 2 Dec 2026):** everything new and large for the separator goes on **D:**, under one root, `D:\guitar-ear-sep\`:

| Path | Contents | Size (est.) |
|---|---|---|
| `D:\guitar-ear-sep\downloads\` | Slakh2100 tar.gz, Guitar-TECHS zips (deleted after caching) | ~105 GB, temporary |
| `D:\guitar-ear-sep\cache22k\` | 22.05 kHz mono FLAC group submixes, activity files, DATA_REPORT.json | ~35–50 GB |
| `D:\guitar-ear-sep\checkpoints\` | separator checkpoints, optimiser state, ONNX exports | a few GB |
| `D:\guitar-ear-sep\runs\` | training logs, curves, dev-eval outputs | small |
| `D:\guitar-ear-sep\tmp\` | scratch (PyTorch/pip temp, set `TEMP`/`TMP` here in the jobs) | varies |

- **What stays on C:** the existing `C:\guitar-ear-data` stays read-only for this work. GuitarSet, BabySlakh and NSynth are read from there, and their cached copies are written to D:. The runner's `_work` checkout folder and the Python venv stay on C:; they're small.
- **Every PC job takes the root as an input** (`data_root`, default `D:\guitar-ear-sep`). Its first step checks that D: is mounted, writable and has the free space that job needs. If not, it stops with a clear message. D: appears to be an external drive ("KINGSTON"), so a job must never fall back to C: silently.
- **Shared GPU, so jobs resume:** a long job can be stopped and restarted, and it continues from the last checkpoint on D:.

- `download_slakh.py`: Zenodo API, resumable, md5 check, same style as `download_babyslakh.py`.
- `prepare_slakh_sep.py` **streams the tar.gz** with `tarfile` (never fully extracted; saves ~105 GB). For each track it parses `metadata.yaml` (reuse `parse_stem_classes`), decodes the stems and resamples 44.1 → 22.05 kHz (`resample_poly(x, 1, 2)`). It then writes **five group submixes** as FLAC: `guitar` (inst_class Guitar = GM programs 24–31), `bass`, `keys` (Piano, Chromatic Percussion, Organ), `drums`, `other` (Strings, Ensemble, Brass, Reed, Pipe, Synth Lead/Pad, …), plus `synth_lead` kept separate as a hard negative. Stems flagged as drums go to `drums`.
- It also writes `activity.npy` (RMS per group in 1 s blocks, used for fast guitar-active and confusable-active sampling) and `DATA_REPORT.json`: guitar-active hours per split, track counts, the exclusions found, and checksums.
- GuitarSet (mic, players 00–04), Guitar-TECHS (amp mic, exo mic, DI) and NSynth notes are written to the same 22.05 kHz mono FLAC cache.
- Disk ESTIMATE: tar 104 GB, plus the cache ≈ 35–50 GB (5–6 groups × 145 h × 159 MB/h for 22.05 kHz int16, ~50 % FLAC ratio). **Peak ≈ 155 GB**, ≈ 50 GB after the tar is deleted. CPU time ≈ 3–5 h (ESTIMATE).

### 2.4 On-the-fly mixing (training examples are 6.0 s, 22.05 kHz mono)

| Mode | Share | Target | Mixture |
|---|---|---|---|
| M1 Slakh native | 30 % | the track's guitar group | guitar + the same track's backing groups |
| M2 Slakh remix | 20 % | guitar group of track A | guitar A + backing groups of track B (Demucs-style remix) |
| M3 GuitarSet over Slakh | 20 % | GuitarSet mic, players 00–03 | + Slakh non-guitar backing. In 20 % of these the backing's own guitar is also kept and the target = sum of both |
| M4 Guitar-TECHS over Slakh | 15 % | TECHS amp-mic, exo-mic or processed DI | as M3 |
| M5 Hard negative, no guitar | 10 % | silence | backing only, sampled where `keys`, `bass`, `synth_lead` or `other` dominate (`activity.npy`) |
| M6 Confusable only | 5 % | guitar | guitar + only `keys` / `bass` / `synth_lead` groups, plus 0–6 NSynth non-guitar notes at random times and pitches |

Gains and augmentation (all from scratch in numpy or torch; no GPL tools, so pedalboard and rubberband are avoided):

- **Guitar-to-backing ratio** uses the same RMS definition as `mix_at_snr`. 70 % of examples draw U(−12, +6) dB, 20 % U(−18, −12) and 10 % U(+6, +12). Each backing group gets its own ±6 dB gain and is dropped with p = 0.15. The final peak limit is 0.98, as in `mix_at_snr`.
- **Pitch/tempo.** Each source gets an independent speed perturbation of 0.94–1.06 by polyphase resampling (≈ ±1 semitone with ±6 % tempo; Demucs-style "repitch"). 30 % of examples get a ±2-semitone shift of the guitar source, precomputed offline in P0 (×2 variants of GuitarSet and TECHS only).
- **Timbre.** Guitar: 0–2 random peaking/shelf biquads (±9 dB). 25 % get a tanh drive (clean DI → crunch). 50 % get synthetic reverb.
- **Room.** 30 % of whole mixes get synthetic reverb from a generated RIR (exponentially decaying noise, RT60 0.15–1.2 s, our own generator; no third-party RIR sets, since many are NC).
- **Master.** 20 % get a lowpass at 7–11 kHz (codec band-limit). 15 % get light compression. Then loudness is normalised.
- **Hard negatives in the loss.** Frames where a confusable group (`keys`, `bass`, `synth_lead`) is active and the guitar is below −40 dB get ×2 weight on the output-energy term. M5 and M6 supply them. Leakage is measured per class (§5.1).

## 3. Architecture

### 3.1 Candidates

| | A. Tiny HTDemucs-like | B. BS-RoFormer / BSRNN-lite | **C. Band-split TFC-TDF U-Net, small bottleneck (chosen)** |
|---|---|---|---|
| Idea | Waveform + spectrogram U-Nets with a cross-domain transformer | Band-split encoder, transformers over time and band axes | Complex STFT, bands stacked as channels, TFC-TDF conv blocks with frequency down/up-sampling, 2 small sequence blocks at the bottleneck. Lineage: DTTNet 5.0 M/stem [P7], Moises-Light 5 M and "S" 2 M/stem [P8], SCNet-S 10 M [P8][P9] |
| Published scale and quality | HTDemucs 42 M params [P7][P8]. Our upper bound (`htdemucs_6s`) | BSRNN 37.6 M/stem; BS-RoFormer 72 M/stem [P7][P8] | Moises-Light-S **2 M/stem: 8.65 dB avg, "other" 6.79** on MUSDB-HQ; DTTNet "other" 6.92 vs HTDemucs 5.72 at 5 M vs 42 M [P7][P8] |
| Fit to ≤ 15 MB | Only if heavily slimmed; the hybrid has two full paths | Quality comes with large models and data; a 2–3 M RoFormer is unproven | Yes. 2–3 M params = 8–12 MB fp32, 2–3 MB int8 |
| WASM speed | Worst: time-domain convs at audio rate plus a transformer. htdemucs in ORT-web WASM runs at RTF ≈ 0.75–1.25 [S18] | Attention over long chunks is costly in WASM. No published browser timing of the SW port [S34] | Mostly convolutions, which suit WASM SIMD and int8. SCNet's design runs at 48 % of HTDemucs CPU time [P9] |
| Training in 2–3 GB | Hard (long waveform chunks) | Needs big batches and long schedules | Easy at batch 8 × 6 s with AMP (§4) |
| ONNX/browser risk | `stft`/`istft` inside the graph; WebGPU rewrites were needed for the RoFormer port [S34] | Same STFT issue; RoPE ops | STFT/iSTFT in JS (fft.js is already in the extension) and a fixed-shape graph of Conv/MatMul/LayerNorm only. Same pattern as the Guitar Ear `log_mel[1,96,301]` contract (`export_onnx_core.py`) |
| Code to reuse | Demucs MIT (code only) | lucidrains MIT (code only) | DTTNet repo is Apache-2.0 [P10]; Moises-Light code/licence UNVERIFIED. We write our own in `guitar_ear/model_sep.py` |

**Choice: C.** It is the only family with published evidence of good quality at the 2–5 M scale. Its compute is convolution-dominated, and it keeps the browser contract simple. A loses on speed. B's advantage only appears at sizes and data volumes we don't have. Caveat: DTTNet, Moises-Light and SCNet are 44.1 kHz stereo models trained on MUSDB. Their quality at 22.05 kHz mono with a guitar target is unmeasured, so P3 is the test.

### 3.2 `guitar-sep-v1` spec (starting point; P1 may shrink it for speed)

- STFT at 22,050 Hz mono, n_fft 2048 (93 ms), hop 512 (23 ms), Hann window, center. Keep bins 0–1023 (0–11.0 kHz) and zero the Nyquist bin. Chunk = 258 hops = 132,096 samples (5.99 s) → T = 259 frames.
- Input `spec[1, 2, 1024, 259]` (re/im, scaled by a per-chunk RMS that JS computes). Split into 4 equal bands stacked as channels → [8, 256, T].
- Encoder: 4 levels of TFC-TDF (3×3 conv blocks plus a TDF bottleneck linear over frequency, bf = 8), channels 24-32-48-64, frequency stride 2, time stride 1.
- Bottleneck: 2 dual-path blocks (RoPE transformer over time, d = 96, 4 heads, plus a GRU over frequency). If GRU is slow in ORT-web, use a frequency transformer instead (decided in P1).
- Decoder mirrors the encoder (upsample + conv, avoiding ConvTranspose).
- Outputs: `mask[1, 2, 1024, 259]` (complex ratio mask, bounded with tanh × 2), `presence_logits[1, 259]` (guitar active per frame), and optionally `presence_tf[1, 128, 259]` (log-frequency guitar-dominance map for a later gate experiment, §6 P7b).
- Budget (ESTIMATE, from the layer arithmetic; `model_sep.py --count` prints the real figures): **2–3 M params, ≤ 1.0 GMAC per second of audio**.
- Loss: L1 on complex STFT + L1 on waveform + 0.5 × multi-resolution STFT magnitude L1 (512/1024/2048) + 0.1 × BCE(presence). Presence labels: target frame energy > −40 dB relative to the mix. Silent-target examples (M5) use the output-energy term only.

### 3.3 Browser speed estimate (method)

1. **MAC count.** ≤ 1.0 GMAC per audio-second. With 25 % chunk overlap, 90 s of capture means ~120 s of model input → ≤ 120 GMAC.
2. **Assumed throughput.** ORT-web WASM with SIMD and 4 threads on a typical laptop: 2–8 GMAC/s (**UNVERIFIED**: no primary benchmark found, and package registries were blocked here, so I couldn't measure). That gives **15–60 s** for 90 s, plus ~1 s for the JS STFT/iSTFT.
3. **Cross-check against a measured anchor.** htdemucs runs at RTF ≈ 0.75–1.25 in ORT-web WASM [S18] and 0.75× real time in PyTorch CPU on hosted 4-vCPU runners (EXP-02 RUN_INFO). Our model does an ESTIMATED 1/4–1/8 of htdemucs's work per second: half the sample rate, mono, and ~1/4 of SCNet-S's parameters, where SCNet-S already takes 48 % of HTDemucs CPU time [P9]. That predicts RTF 0.1–0.3, i.e. **9–28 s for 90 s**.
4. **Threads.** Multi-threaded WASM needs SharedArrayBuffer, so the extension must opt in to cross-origin isolation (`cross_origin_embedder_policy: require-corp`, `cross_origin_opener_policy: same-origin`). Chrome says "not all extension contexts will be cross-origin isolated", and support in service workers is incomplete [P11]. So inference runs in an extension page or offscreen document. If isolation fails, single-thread WASM is ~3–4× slower (ESTIMATE). The G1 measurement must cover both cases.
5. **Gate G1 replaces all of the above** with a measurement on random weights before any training (§6).

## 4. Training on 2–3 GB of VRAM

| Item | Setting |
|---|---|
| Where | Private repo `WasanthaK/private_guitar_training`, workflow `train-separator.yml`, `runs-on: [self-hosted, private_guitar_trainer]`, `workflow_dispatch` only. It checks out this public repo at a pinned sha (no token needed) |
| Python | A venv under `C:\guitar-ear-data\venvs` with CUDA torch ≥ 2.5 (P0 picks or creates it from an existing venv's interpreter; never system Python 3.14). pip/torch caches and `TEMP` point to `D:\guitar-ear-sep\tmp` |
| Precision | `torch.autocast(float16)` + GradScaler on the 4090. **fp32 on the 1080 Ti** (Pascal has no fast fp16, so AMP gives no speed-up there) |
| VRAM cap | `torch.cuda.set_per_process_memory_fraction(budget / total)` with budget = min(free − 600 MiB, 2,800 MiB) on the 4090 and min(free − 500 MiB, 4,000 MiB) on the 1080 Ti. Refuse to start below 2,200 MiB free (same rule as `train-guitar-ear-phase2d.yml`) |
| Auto batch probe | Try batch 16, 12, 8, 6, 4, 2 for 3 AMP fwd+bwd steps on worst-case 6 s chunks, then `torch.cuda.max_memory_reserved()`. Pick the largest batch that peaks ≤ 85 % of budget, set `accum = ceil(32 / batch)` (effective batch 32), and log it like `training_memory_smoke.py`. If batch < 4, turn on gradient checkpointing in the encoder and probe again |
| Optimiser | AdamW, lr 5e-4, 2k-step warmup, cosine decay, weight decay 1e-2, clip 5.0, EMA of weights 0.999 (EMA weights are what we evaluate and export) |
| Data loader | Windows spawn workers (4–8), `soundfile` partial reads of the FLAC cache, mixing and augmentation in the workers, seed = (run seed, epoch, worker) |
| Sessions | Input `hours` (default 6). Saves `latest.pt` every 30 min and at the end (model, EMA, optimiser, scaler, step, RNG). The next dispatch resumes. The owner can cancel at any time to free the GPU and loses ≤ 30 min. Job timeout = hours + 30 min |
| Validation | Every 10k examples: uSDR on `sep-val-slakh` (300 fixed excerpts) and `sep-dev-gs` (§5.1), about 2 min. Keeps `best.pt` by the dev score |
| Epoch | 20,000 examples × 6 s (33 h of audio) |
| **Epoch time (ESTIMATE)** | 4090 shared at 2–3 GB: 40–80 examples/s (data-loader bound) → **4–8 min**. 1080 Ti fp32: 12–20 examples/s → **17–28 min**. Basis: ≈ 1 GMAC/s × 6 s × 3 (fwd + bwd) ≈ 36 GFLOP per example, a small fraction of the 4090's AMP throughput, so FLAC decode and augmentation in 4–8 CPU workers set the pace |

GPU-hours (ESTIMATE, 4090 at 2–3 GB; 1080 Ti fp32 ≈ 3–4× more):

| Run | Examples | 4090 GPU-h | 1080 Ti GPU-h |
|---|---|---|---|
| P2 batch probe + memory smoke | 20 k | 0.2 | 0.5 |
| P3 pilot | 1.5 M (75 epochs) | 5–10 | 21–35 |
| P4 main run | 4 M (200 epochs) | 14–28 | 56–93 |
| P4 one ablation (e.g. without M5/M6, or 1.5× width) | 1.5 M | 5–10 | — |
| Contingency (restarts, a second seed) | — | 10 | — |
| **Total** | | **≈ 35–60** | ≈ 110–170 |

For scale: DTTNet trained on 2 × A40 for 4,082 epochs of 3,240 chunks [P7], and Moises-Light took about 5 days on 2 × H100 [P8]. Our budget is far smaller, which is why P3 is a go/no-go pilot.

## 5. Evaluation

### 5.1 Separation quality (development; numbers in `eval_sep_sdr.py` JSON)

Metric: uSDR = 10·log10(Σs² / Σ(s − ŝ)²) per clip (own numpy code), plus SDRi over the mixture, at 22.05 kHz.

| Set | Built from | Used for |
|---|---|---|
| `sep-val-slakh` | Slakh `validation`, 300 × 6 s guitar-active excerpts, native mixes, seed 20261202 | Checkpointing, curves |
| `sep-dev-gs` | eval-v1 `dev` mixes (player 04 over BabySlakh 18–20, −6/−12 dB). The target is rebuilt with the same `build_eval_sets` functions so the guitar scaling and the 0.98 peak limit match the mix exactly | Checkpointing, and the main dev SDR |
| `sep-leak` | Slakh `validation` excerpts with the guitar group removed, labelled by dominant group (keys / bass / synth_lead / other) | Leakage = output RMS / input RMS in dB, per class. Target ≤ −15 dB |
| `sep-test-slakh` | Slakh `test` (225 tracks minus any of 18–20) | Report only |
| `sep-test-gs` | eval-v1 `test` mixes (player 05) | Report only, once per frozen candidate in P5. Needs `--report-test` (allow_test) |
| Reference | `htdemucs_6s` guitar stem on `sep-dev-gs`, computed once locally (research only, numbers only, nothing stored or shipped) | Gives a Demucs SDRi to compare our dev SDRi against |

### 5.2 Transcription quality (decisive): eval-v1 via `eval-baseline.yml`

- Run three hosted evaluations **at one product commit** (current product `main`): `separate=none`, `separate=htdemucs_6s` and `separate=ours-v1`. The only difference between runs is the separator, as EVALUATION 8.3.6 requires. Commit `results.json` + `SUMMARY.md` and a COMPARISON.md.
- Claims follow EVALUATION 8.4: "better" needs the paired-bootstrap CI of Δ clip-mean final F1 to sit entirely above 0. Headline numbers are pooled final F1, precision and TAB accuracy per set, as in §1.
- **Checkpoint and threshold choices use dev only.** This needs a new `split` input (`test` | `val`) in `eval-baseline.yml` (§7). Dev runs are labelled `…-dev-…` and are never reported as held-out (8.4.3).

### 5.3 Gates

| Gate | When | Pass | Fail → |
|---|---|---|---|
| G0 data | end P0 | `DATA_REPORT.json`: Track00018–20 not in any training index; no `05_` stem; `omitted/` skipped; checksums OK; guitar-active hours reported | fix prep |
| G1 speed | end P1, **before GPU time** | Random-weight `guitar-sep-v1` (int8 or fp32), 90 s mono: **≤ 60 s WASM multi-thread on the owner's laptop** and ≤ 120 s single-thread. Hosted headless Chrome (4 vCPU) ≤ 45 s. Peak memory ≤ 600 MB. Size ≤ 15 MB | shrink channels or bottleneck (C-small), re-probe |
| G2 infra | end P2 | Probe picks batch ≥ 4 within budget; loss falls over 2k steps; ≥ 25 examples/s on the 4090 | profile loader, shorten chunks to 4 s |
| G3 pilot | end P3 | `sep-dev-gs` −6 dB SDRi ≥ 6 dB **and** dev (split=val) mix −6 dB final F1 ≥ 0.30 | < 0.25 F1 or SDRi < 3 dB: stop and review data and leakage before P4. In between: one P4 ablation first |
| G4 main | end P4 | Dev mix −6 dB F1 ≥ 0.35, and ≥ dev `htdemucs_6s` F1 − 0.07; leakage ≤ −15 dB for keys and bass | pick best checkpoint and go to G5 anyway if ≥ 0.30 |
| **G5 decisive** | P5 | Held-out eval-v1, `ours-v1` vs `none` at the same commit: **mix −6 dB pooled final F1 ≥ 0.35**, better than `none` on m06 and m12 (8.4.1), clean F1 drop ≤ 0.03, TAB acc drop ≤ 0.01. **≥ 0.42 = parity**. Plus an owner listening check on locally held real-band clips (open question 3) | < 0.35: do not ship; record in S4-03 (option D or rethink) |
| G6 browser | P6 | JS port vs Python ONNX reference SNR ≥ 30 dB on 5 dev clips; Node-CLI eval with `--separate ours-v1` matches the P5 Python-separated run within ±0.01 final F1 per set; G1 speed re-confirmed with real weights | fix the DSP port |
| G7 product | P7 | Product CI green, flag off by default, extension smoke on 3 YouTube videos by the owner (local, nothing stored) | — |

## 6. Phases

Agent tiers: **T1** = run workflows, copy numbers, small edits; **T2** = standard coding with tests; **T3** = model, training or DSP design and debugging. Times are ESTIMATES (agent time = working time; wall time includes waiting on runs).

| # | Phase | Who | Runs where | Est. time | Gate |
|---|---|---|---|---|---|
| P0 | Data prep: `download_slakh.py`, `prepare_slakh_sep.py`, TECHS download, caches, `DATA_REPORT.json`, leakage guards plus pytest | T2 code; owner dispatches | Code/tests: GitHub-hosted. Download and prep: **PC runner** (104 GB doesn't fit a hosted runner) | Agent 1 day; download 3–8 h + prep 3–5 h unattended | G0 |
| P1 | Speed probe on random weights: `model_sep.py` (C, plus a C-small variant), `export_onnx_sep.py` (fp32 / int8 dynamic), a headless-Chrome harness (Playwright, onnxruntime-web **1.29.0** as in the extension, WASM 1 and 4 threads, cross-origin-isolated page) | T3 model; T2 harness; owner runs the laptop page (15 min) | GitHub-hosted (ubuntu, 4 vCPU) + owner laptop | Agent 1–2 days | G1 |
| P2 | Training code: `data_sep.py` (§2.4), `train_sep.py` (§4, probe, resume, EMA), `eval_sep_sdr.py`, private `train-separator.yml` + smoke dispatch | T3 | Code: hosted CI (CPU tests on tiny synthetic data). Smoke: PC runner | Agent 2–3 days; smoke 15 min | G2 |
| P3 | Pilot run, 1.5 M examples, then a dev eval (`eval-baseline.yml split=val separate=ours-v1` using the pilot ONNX) | Owner dispatches; T1 dev eval and write-up | PC runner (5–10 GPU-h), then hosted (~2–3 h wall) | 1–2 days wall | G3 |
| P4 | Main run (4 M) + 1 ablation, dev evals on the top 2 checkpoints, one-off dev `none`/`htdemucs_6s` references | Owner dispatches; T1 evals; T3 reviews curves and leakage | PC runner (20–40 GPU-h across sessions), hosted evals | 4–7 days wall | G4 |
| P5 | Freeze `ours-v1`: export (fp32 + int8; int8 kept only if dev F1 drops ≤ 0.01), Python reference `separate_onnx.py`, `eval-baseline.yml` `separate=ours-v1` (§7), 3 held-out runs at one product commit, COMPARISON.md, `sep-test-*` SDR report, owner listening check | T2 workflow and export; T1 runs; owner listens | Hosted (eval), PC (export) | Agent 1–2 days; runs ~3 h wall each (parallel) | **G5** |
| P6 | Browser port in the product: JS STFT/iSTFT (fft.js), chunking contract (§7.3), ORT-web session in the offscreen doc/page with WASM threads and a single-thread fallback, Node-CLI flag `--separate ours-v1` sharing the same JS code; speed test in headless Chrome + owner laptop | T3 DSP; T2 CLI; owner laptop check | GitHub-hosted (product CI, headless Chrome) + laptop | Agent 3–4 days | G6 |
| P7 | Extension integration behind a flag: `SEPARATOR = 'off' \| 'ours-v1'` (default off), settings toggle "Band mode (beta)", progress UI, model file in `public/models/` (≤ 15 MB), attribution (§8), product CI step. **P7b (optional):** use `presence_logits` / `presence_tf` in the Guitar Ear gate (score each Basic Pitch note by mask energy at f0 and 2f0, threshold tuned on dev); evaluated as a separate label `sep-ours-v1-maskgate` | T2; owner smoke | Product repo, hosted CI | Agent 2–3 days | G7 |

Calendar ESTIMATE: P0–P3 by ~20 Dec and P4–P5 by ~10 Jan, so the 16 Jan decision can use G5. If G5 isn't ready, decide on G3/G4 dev evidence and mark it as dev.

## 7. `eval-baseline.yml` integration (`separate=ours-v1`)

1. **Inputs.**
   - Add `ours-v1` to `separate.options`.
   - New `separator_url` (default: the public release asset `sep-ours-v1/guitar-sep-v1.onnx` of this repo) and `separator_sha256` (required for `ours-v1`, validated in `prepare`).
   - Label must contain `ours-v1` (EVALUATION 8.3.6).
   - New `split` (`test` default | `val`). With `val`, the label must contain `dev` and `build_eval_sets.py --split val` is used (58 × 3 clips).
2. **Shard steps (when `separate == 'ours-v1'`).**
   - venv with pinned `onnxruntime` (CPU), `numpy`, `scipy`, `soundfile`.
   - Download the ONNX into `$RUNNER_TEMP`, check sha256, cache it with `actions/cache` keyed by sha (no torch, no Demucs).
   - `eval_hosted.py separate-shard --model ours-v1 --onnx <path>` calls `guitar_ear/separate_onnx.py` per clip: 44.1 kHz mono → 22.05 kHz → chunked separation (§7.3) → stem upsampled to 44.1 kHz pcm_s16le in the existing `--wav-root` layout. Then `run-shard --wav-root` runs unchanged.
3. **Chunking contract v1** (shared by Python and JS; JS parity is gate G6). Chunk 132,096 samples, 25 % overlap (hop 99,072), reflect-pad at both ends, linear cross-fade over the overlap, per-chunk RMS scaling of the input undone on the output.
4. **`eval_hosted.py` changes.**
   - `SEPARATION_MODELS += ('ours-v1',)`.
   - Per-model consistency keys: `onnx_sha256`, `onnxruntime`, `contract` instead of the Demucs/torch keys.
   - `model_seconds` next to `demucs_seconds`.
   - `compare-baseline --reference <htdemucs results.json>` for the parity table.
   - Tests in `test_eval_hosted.py`.
5. **Hygiene.** Same as Demucs: no audio in artifacts; the weights are ours, so a public release asset is acceptable (open question 4).
6. **Cost (ESTIMATE).** ≤ 1 GMAC/s × 5,484 s × 1.33 ≈ 7,300 GMAC → a few minutes of CPU per run in total, against 3,939 Demucs-seconds in EXP-02.

## 8. Licence and ethics

- **Weights are ours.** They are trained only on CC BY 4.0 data (Slakh2100, GuitarSet, Guitar-TECHS, NSynth) with our own code. No NC data, no pretrained separator weights, no distillation from Demucs/RoFormer, no YouTube audio, no owner benchmark clips. That keeps tiers (2) and (3) open (LICENCES §8), with the MEDIUM upstream caveats on Slakh/Lakh/NSynth unchanged (LICENCES §3.3, Q3). Whether weights are "Adapted Material" stays LAWYER Q1. We attribute anyway.
- **Training-only tools** must not carry GPL into anything shipped. Use numpy, scipy, torch and torchaudio; avoid pedalboard and rubberband (GPL). Reused code: DTTNet is Apache-2.0 [P10] (keep its notice if any code is copied); otherwise our own.
- **Shipped runtime**: onnxruntime-web (MIT) and fft.js (MIT), both already in the extension.
- **Attribution additions** to the LICENCES §6 block (extension About + README + next to the model file):

```
Guitar separator model (guitar-sep-v1) training data (all CC BY 4.0, https://creativecommons.org/licenses/by/4.0/):
- Slakh2100 (redux): E. Manilow, G. Wichern, P. Seetharaman and J. Le Roux, "Cutting Music Source
  Separation Some Slakh: A Dataset to Study the Impact of Training Data Quality and Quantity", 2019.
  https://zenodo.org/record/4599666. Synthesized from the Lakh MIDI Dataset v0.1 (C. Raffel,
  https://colinraffel.com/projects/lmd/, CC BY 4.0). Changes: stems resampled to 22.05 kHz, grouped,
  remixed, cropped and augmented.
- GuitarSet: Q. Xi, R. M. Bittner, J. Pauwels, X. Ye and J. P. Bello, "GuitarSet: A Dataset for Guitar
  Transcription", ISMIR 2018. https://zenodo.org/record/3371780. Changes: players 00-04 only, resampled,
  mixed over Slakh backing, augmented.
- Guitar-TECHS: Guitar-TECHS dataset, https://guitar-techs.github.io, https://zenodo.org/records/14963133.
  Changes: resampled, mixed over Slakh backing, augmented.
- NSynth: J. Engel et al., "Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders", 2017.
  https://magenta.tensorflow.org/datasets/nsynth. Made available by Google Inc. Changes: non-guitar
  notes used as distractors.
The datasets are licensed by their creators; no endorsement is implied. The separator was trained by the
project author on these data and is a separate work.
```

(Guitar-TECHS author list and paper title: UNVERIFIED, since the paper wasn't opened. Fill them in from the Zenodo record before release.)

- **Record provenance in the model manifest**: training-repo commit, dataset records and md5s, `DATA_REPORT.json` sha, the exclusion list (fixing LICENCES §10 item 9 for this model).

## 9. Decision record draft: S4-03 (16 Jan)

**Question:** which model work to fund after the eval-v1 baseline.

**Evidence** (hosted eval-v1, pooled final F1; §1):
- Baseline: clean 0.491, mix −6 dB 0.136, mix −12 dB 0.074. 90–94 % of notes written on band mixes are not guitar.
- EXP-01 (decoder keeps onsets, shipped): clean 0.664, −6 dB 0.194, −12 dB 0.126.
- S4-01 phrase solver: solver-only TAB 0.561 → 0.642. Final TAB on clean 0.564 with EXP-01. Band-mix F1 0.202 / 0.130.
- EXP-02 `htdemucs_6s` (research only): −6 dB 0.348. With EXP-01 it reaches **0.423 (P 0.332)**, −12 dB 0.342, clean 0.671 with no harm to solo guitar.
- `sep-v1-pilot` on held-out eval-v1: clean 0.667, −6 dB 0.539, −12 dB 0.448 (JS path matches within 0.001). The decision record is now `docs/decisions/001-model.md`.

| Option | What | Evidence so far | Data/licence (LICENCES §8) | Verdict |
|---|---|---|---|---|
| A | Audio model trained on synthetic audio rendered from TAB | None measured | The clean TAB pool is tiny. Renderer EULAs are unclear. SynthTab/DadaGP are blocked | Defer |
| B | Notes-to-TAB model | S4-01's heuristic already gives +8 pts solver-only TAB. Fixes string/fret, not band mixes | CC BY TAB only (GuitarSet JAMS, TECHS MIDI); DadaGP needs permission | Keep S4-01. Cheap follow-up: tune solver weights on players 00–04. No learned B now |
| C | Single audio-to-TAB network | None measured | Most data-hungry, least legal data | Reject for now |
| D | Nothing new | Band-mix F1 ≈ 0.20, so mostly wrong notes on band recordings | Clean | Fallback only if E fails G5 (ship with "best on solo guitar" messaging) |
| **E** | **Own CC BY separator front end (this plan)** | The separation front end is the largest lever measured: ×2.2 on −6 dB F1 over EXP-01 alone with Demucs | CC BY only, our weights; paid tier stays open | **Recommend** |

**Recommended decision:** fund **E** as the primary S5 investment, with gates G1–G5 as defined here. Keep EXP-01 and S4-01 in the product. Do not ship any pretrained separator. If G5 fails (< 0.35 at −6 dB), fall back to D and revisit B (learned solver) and A (only with permission-cleared TAB).

Decision: ☐ E as recommended ☐ E with changes: ____________ ☐ D ☐ other: ____________

Owner: ______________________ Date: ____________

## 10. Open questions (max 5)

1. **Disk:** *Answered 2 Dec 2026.* C: has 344 GB free and D: 1,448 GB free (runner check run 46779039292). **The owner chose D:** for all new separator data, cache and checkpoints, under `D:\guitar-ear-sep\` (see §2.3).
2. **GuitarSet player 04:** the brief allows training on players 00–04. My default trains on 00–03 and keeps 04 as validation, because eval-v1 `dev` (the only clean place to tune) is built from player 04. Keep that default?
3. **Out-of-domain check:** eval-v1 backing is Slakh-rendered, like our training data. May the owner use the locally held real-band benchmark clips for a listening check only (eval-only, off-repo, nothing derived stored), given the tension noted in LICENCES §7?
4. **Weights hosting and licence:** publish `guitar-sep-v1.onnx` as a public release asset of this repo (needed by hosted eval; it will ship in the public extension anyway)? Under which licence (e.g. CC BY 4.0, MIT, or all rights reserved)?
5. **Speed gate machine and scope:** which laptop is the "typical laptop" for G1/G6? Is a WebGPU path in scope for v1 (default: WASM only, WebGPU later)?

## 11. Sources opened for this plan

- P1 https://zenodo.org/record/4599666 (Slakh2100-redux: 104.3 GB, md5, 145 h, mono 44.1 kHz FLAC, `omitted`, CC BY 4.0)
- P2 https://interactiveaudiolab.github.io/resources/datasets/slakh.html (2,100 tracks, 1,500/375/225)
- P3 https://arxiv.org/pdf/1909.08494 (Slakh paper: selection rule ≥ 50 notes per piano/bass/guitar/drums; no per-class hours; guitar SI-SDR −1.8 dB with 43 h, oracle IRM 5.4 dB on full mixes)
- P4 https://ismir2018.ismir.net/doc/pdfs/188_Paper.pdf (GuitarSet: 6 players, 30.47 min each, "just over 3 hours")
- P5 https://guitar-techs.github.io (Guitar-TECHS: 05:12:02, 3 players, DI/amp/ego/exo, CC BY 4.0)
- P6 https://mirdata.readthedocs.io/en/0.3.7/_modules/mirdata/datasets/slakh.html (redux split taken from directory path; splits train/validation/test/omitted)
- P7 https://arxiv.org/html/2309.08684v2 (DTTNet: 5.0 M × 4; BSRNN 37.6 M × 4; HT Demucs 42.0 M; cSDR table; 2 × A40, 4,082 epochs)
- P8 https://arxiv.org/html/2510.06785v1 (Moises-Light: 5 M × 4 and S 2 M × 4, 8.65 dB avg; SCNet-S 10 M; ~5 days on 2 × H100)
- P9 https://arxiv.org/abs/2401.13276 and https://arxiv.org/pdf/2401.13276 (SCNet: 10.08 M, CPU time 48 % of HT Demucs, single-thread RTF 0.669 vs 1.38)
- P10 https://github.com/junyuchen-cjy/dttnet-pytorch (Apache-2.0; 2 × A40 / 4 × RTX 3090)
- P11 https://developer.chrome.com/docs/extensions/develop/concepts/cross-origin-isolation (manifest keys; SharedArrayBuffer only in isolated contexts; workers incomplete)
- Context only, not used for targets: https://ar5iv.labs.arxiv.org/html/2302.02257 (MSDM: Demucs guitar SI-SDRi 15.30 dB on a 4-stem Slakh subset at 22 kHz; far easier than full Slakh mixes, so absolute Slakh SDRs are not comparable across setups)

Repo files read: `docs/SEPARATION_OPTIONS.md`, `docs/LICENCES.md`, `docs/EVALUATION.md`, all `docs/benchmarks/2026-12-01-*/{FINDINGS,COMPARISON,SUMMARY,RUN_INFO}`, `guitar_ear/{data.py, prepare_phase2d_babyslakh.py, build_eval_sets.py, prepare_guitarset.py, download_babyslakh.py, model.py, export_onnx_core.py, training_memory_smoke.py, eval_hosted.py}`, `.github/workflows/{eval-baseline.yml, train-guitar-ear-phase2d.yml}`.

UNVERIFIED / not reachable: the Slakh redux track-to-split mapping (raw.githubusercontent.com and PyPI/npm were blocked, so no local ONNX speed probe either); ORT-web WASM GMAC/s on laptops; Moises-Light code and licence; Guitar-TECHS paper and authors; hosted-runner disk headroom.

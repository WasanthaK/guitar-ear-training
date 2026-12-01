# Source separation vs a stronger guitar-presence model (SEP-01)

Research date: 2026-12-01. Input to the 16 Jan decision (S4-03). Context: FINDINGS.md of the Phase-2d baseline says that on band mixes 90-94 % of transcribed notes are not guitar, and that the choice is (a) separation front end, (b) stronger guitar-presence model trained on mixes, (c) both.

This is a research summary from pages actually opened, not legal advice. Each number or licence carries a source id `[S#]` (list in section 9). **UNVERIFIED** = not confirmed from a primary page. **ESTIMATE** = my arithmetic or judgement, not a measurement. **LAWYER** = unsettled legal point (section 8). Licences of datasets are from `docs/LICENCES.md` plus the pages opened here.

## 1. Summary

- Only a few open models have a guitar stem: Demucs `htdemucs_6s` and the community BS-RoFormer "SW" 6-stem model. Spleeter 5-stem, Open-Unmix, SCNet, MDX-Net, `htdemucs`, `htdemucs_ft` have no guitar stem (guitar ends up in "other" or, for Spleeter 5s, partly in "piano"/"other").
- Guitar separation quality is modest. HT-Demucs 6-stem guitar SDR is **3.07 +/- 1.81 dB on MoisesDB** [S11] and 5.22 dB on MVSep's private guitar set [S35]. The best community model (BS-RoFormer SW) reaches ~9.0 dB, but on MVSep's own undisclosed validation set, so it is not comparable with the MoisesDB figure [S30][S35].
- **Licences are the blocker for shipping any pretrained separator.** Every pretrained model with a guitar stem was trained on MUSDB18-HQ (Zenodo: "Other (Non-Commercial)", "educational purposes only" [S43]) and/or on private data, and none states a weights licence we can rely on. Demucs: code MIT, weights licence "not stated" [S1]; the best known browser port says its weights "are proprietary and not covered by the MIT license" [S2]. Third-party ONNX re-uploads that say "MIT" are not a grant from Meta (UNVERIFIED as a grant).
- Browser inference is feasible: WebGPU runs htdemucs at ~8-22x realtime on a desktop GPU [S19] and ~3x realtime on the author's machine [S20]; WASM-only runs at about real time or slower (section 3). Model files are 53-258 MB, too big to bundle comfortably, so they would be fetched on first use.
- Recommendation (section 6): run the cheap hosted experiment (section 7) with `htdemucs_6s` as a research upper bound, **in parallel** start designing option (b) as "train our own guitar-vs-rest separator on CC BY data" (Slakh + GuitarSet + Guitar-TECHS), because that is the only path whose weights we can license cleanly. Ship nothing derived from Demucs/RoFormer weights before the lawyer answers Q1-Q3.

## 2. Summary table

Columns: stems incl. guitar? / code licence / weights licence / training data and its licence / size / browser port / est. browser time for 90 s stereo 44.1 kHz / guitar SDR / verdict for a free tool. "Est." times are labelled; sources in section 3.

| Model | Guitar stem? | Code licence | Weights licence | Training data (licence) | Size | Browser port | Est. browser time, 90 s | Guitar SDR | Verdict (free, non-commercial tool) |
|---|---|---|---|---|---|---|---|---|---|
| Demucs `htdemucs_6s` | Yes (+ piano) [S1] | MIT, repo archived 2025-01-01 [S1] | None stated by Meta [S1]; mirrors claim MIT [S3][S14][S37]; sevagh port: "proprietary" [S2]; unblend: "No explicit license grant identified" [S28] | MUSDB18-HQ (NC, educational [S43]) + 800 internal songs, terms unknown [S1][S8] | 53 MB fp16 [S2]; 55 MB safetensors [S14]; ONNX 258 MB fp32 / 136 MB fp16 [S37] | Yes: onnxruntime-web WASM [S3], WebGPU [S20][S19], C++/WASM [S2], unblend [S28] | WASM ~1-2 min (ESTIMATE, 3 sources); WebGPU ~5-30 s (ESTIMATE) | 3.07 +/- 1.81 dB MoisesDB [S11]; 5.22 dB MVSep set [S35]; README: "okay quality for guitar" [S1] | Best available guitar stem, grey licence. Use for the experiment; do not ship until LAWYER Q1+Q2 |
| Demucs `htdemucs` / `htdemucs_ft` | No (4 stems) | MIT [S1] | as above | as above | ft: 4 models, ONNX bag 1.26 GB [S3] | Yes (`htdemucs`, not `ft`, in unblend) [S28] | WASM ~1-2 min (ESTIMATE) | n/a (guitar in "other": 5.85 dB SDR for the "other" bag model [S9]) | No guitar stem; skip |
| Open-Unmix `umxhq` | No (vocals/drums/bass/other) [S21] | MIT [S21] | Zenodo record says "MIT License" [S4] | MUSDB18-HQ (NC) [S21] | 142.6 MB (4 targets) [S4] | umx.js (TF.js), "very slow", advises not above 30 s [S40] | Impractical (>30 s warning) | "other" SDR 4.28 dB [S21] | No guitar stem; skip |
| Open-Unmix `umxl` | No | MIT [S21] | **CC BY-NC-SA 4.0** [S5][S21] | "private stems dataset of compressed stems" [S21] | 452.5 MB [S5] | as above | as above | "other" SDR 4.89 dB [S21] | Blocked (NC-SA weights, private data) |
| Spleeter 4/5 stems | 5-stem = vocals/drums/bass/piano/other; no guitar [S6][S7] | MIT [S7] | Paper: "pre-trained models ... MIT license" [S6]; PyPI states no separate model licence [S7] | Deezer internal data, "cannot release the training data for copyright reasons" [S6] | 4-stem ONNX 19.7 MB per stem fp16 [S41] | ONNX 4-stem export exists [S41] (licence label Apache-2.0 vs MIT unresolved, issue #898 [S41]) | ~5 s native CPU (1.69 s per 30 s [S41]); WASM ~10-30 s (ESTIMATE) | n/a | No guitar stem; skip |
| BS-RoFormer SW (6-stem, community; also in MVSep/UVR 5.6) | Yes (+ piano) [S28][S34] | MIT (lucidrains BS-RoFormer on PyPI [S32]; MSST repo README states no licence [S9]) | **Unknown**: "rehosted by jarredou without a stated license"; "original rehost owner ... have no provenance information" [S34]; unblend labels RoFormer weights CC-BY-NC-SA-4.0 [S28] | Not stated [S34][S33] | ONNX 336 MB fp16 / 669 MB fp32 [S34]; ~0.2 B params (GGUF card) [S33] | Yes: onnxruntime-web WebGPU, fixed 4 s chunks, JS STFT [S34]; unblend [S28] | WebGPU, no timing published [S34] (UNVERIFIED); 336 MB download | 9.01-9.05 dB on MVSep's private guitar set [S30][S35]; no MoisesDB figure | Highest quality, worst provenance. Blocked until provenance is known |
| Other RoFormers (MelBand, BS-RoFormer 4-stem, viperx etc.) | No (vocals/4-stem) [S10][S36] | MIT [S32][S10] | Mixed: HF mirror says MIT [S10]; silverdaw: MIT but "trained on MUSDB18-HQ ... research-oriented" [S36]; sevagh gaborformer: weights "non-commercial use only" [S27] | MUSDB18-HQ (NC), some + extra proprietary: BS-RoFormer paper "500 extra songs" in-house [S24] | 257-533 MB [S36][S27] | ONNX exports exist [S36][S34] | Not tested | "other" only | No guitar stem; skip |
| MDX-Net / MDX23C (UVR, MSST) | MDX23C multi-stem: 4 stems; MVSep guitar variants exist [S9][S35] | UVR GUI MIT [S12]; MSST: no licence on README [S9] | UVR: "no explicit license ... for the models" [S12]; MSST: none stated [S9] | MDX23C "trained only on MUSDB18HQ" [S9] | not stated | No browser port found | n/a | MDX23C (2024.06) guitar 6.34 dB on MVSep set [S35] | Skip: no browser port, no weights licence |
| SCNet (base, int8) | No (4 stems) [S38] | Paper repo: no licence shown [S39]; ONNX card: MIT [S38] | MIT per the weights' author as relayed by the ONNX card (secondary) [S38] | MUSDB18-HQ (NC, "educational use"; the card says "whether that reaches the weights no project has settled") [S38] | 12.9 MB int8, 42.8 MB fp32, 10.1 M params [S38] | ONNX int8 via `@audio/neural-separate`; onnxruntime-web WebGPU mentioned; browser use "implied, not stated" [S38] | ~half of HT-Demucs CPU time [S13] -> ~30-60 s (ESTIMATE) | "other" 6.15 dB [S38]; overall 9.0 dB MUSDB18-HQ [S13] | No guitar stem, but the right size class for option (b) |
| Guitar-specific separators | GuitarDuets: guitar from guitar only [S29]; MVSep "Guitar" models (web service) [S35]; MSR Challenge 2025 systems (guitars is one of 8 classes) [S26] | n/a | MVSep: no licence stated [S35]; MSR checkpoints: licence not stated [S26] | RawStems + MoisesDB (MoisesDB: non-commercial research only [S11]) [S26] | n/a | none | n/a | MSR paper reports no per-stem SDR [S26] | No open, clean-licence guitar-from-band separator found |

## 3. Per-model notes

### 3.1 Demucs v4 (htdemucs, htdemucs_ft, htdemucs_6s)
- Code: "released under the MIT license"; repo archived by owner on 2025-01-01, points to a fork at github.com/adefossez/demucs; the README gives **no statement about pretrained weights** [S1].
- Models: `htdemucs` trained on "MusDB + 800 songs"; `htdemucs_ft` is a fine-tuned bag, "4 times more time"; `htdemucs_6s` adds piano and guitar: "okay quality for `guitar`, but a lot of bleeding and artifacts for the `piano` source" [S1]. The README gives 9.00 dB overall SDR on MUSDB HQ for the 4-stem model, no SDR for 6s [S1].
- Training data: the paper says the extra data is "an internal dataset composed of 3500 songs ... selects 800 songs", stem labels assigned by name and "noisy" [S8]. MUSDB18-HQ is "Other (Non-Commercial)", "provided for educational purposes only"; its tracks come from DSD100/Mixing Secrets, MedleyDB (BY-NC-SA 4.0) and others [S43]. So weights = NC dataset + unlicensed internal data. **LAWYER Q1, Q2.**
- Guitar quality: 3.07 +/- 1.81 dB (median 3.16) on MoisesDB's 88 six-stem tracks, "slightly worse" than oracle methods [S11]; 5.22 dB on MVSep's private guitar set vs 4.78 (mdx23c 2023.08) and 9.05 (BS Roformer SW) [S35]. The MoisesDB paper does not name the exact checkpoint beyond "HT-Demucs 6 stems" (ESTIMATE that it is `htdemucs_6s`).
- Size: sources disagree because of precision/packaging: 53 MB fp16 (6s) and 81 MB (htdemucs) in the C++/WASM port [S2]; 55 / 84 MB safetensors [S14]; ONNX 258 MB fp32 and 136 MB fp16 for 6s [S37][S3]. Use 53-136 MB as the realistic download.
- Compute: README "roughly 1.5 times the duration of the track" (CPU, hardware unstated) [S1]. ONNX 6s on an Apple M4 Pro CPU: 1.6 s per 7.8 s segment, RTF 0.20, ~1.1 GB RAM [S37]; ONNX is 1.31x faster than PyTorch CPU on that machine [S3].
- Browser ports: `demucs-onnx` (onnxruntime-web, `executionProviders: ["wasm"]`, WebGPU only as a tag, no browser numbers) [S3]; `demucs-js` (WebGPU, "about 3x realtime" on the author's machine, "much, much slower" without WebGPU; its LICENSE.md for weights not read) [S20]; `htdemucs-web-onnx` (4-stem, fp16 126 MB, WebGPU, "~22x realtime back-to-back, ~8x with compositor-friendly pacing" on a Radeon RX 7600) [S19]; sevagh C++/WASM demixer: 7-min track takes ~41 min single-threaded or ~9 min with 8 workers [S2]; `unblend` supports `htdemucs_6s` in the browser, with a warning of "substantial memory" use [S28]; Kitmul article: htdemucs on ONNX Runtime Web WASM, "4-minute song takes roughly 3-5 minutes on a modern laptop" [S18].
- **Est. browser time for 90 s** (ESTIMATE, from the above): WASM single thread: RTF 0.75-1.25 from [S18] gives 68-113 s; the older sevagh build gives ~9 min single-thread, ~2 min with 8 workers [S2] (RTF 5.9 and 1.3); WebGPU 4-30 s from [S19][S20]. Memory and WASM threading inside an MV3 extension (SharedArrayBuffer needs cross-origin isolation) are UNVERIFIED.

### 3.2 Open-Unmix
- Four targets only, no guitar [S21]. `umxhq` weights page says "MIT License", 142.6 MB, trained on MUSDB18-HQ per PyPI [S4][S21]. `umxl` weights: "only licensed for non-commercial use (CC BY-NC-SA 4.0)", "private stems dataset of compressed stems", 452.5 MB [S5][S21].
- SDR ("other"): umxhq 4.28, umxl 4.89 [S21]. Browser: umx.js on TF.js, "very slow", do not separate tracks "longer than 30 seconds" [S40]. Not viable for 90 s.

### 3.3 Spleeter
- 2/4/5 stems; 5 stems = vocals, drums, bass, piano, other [S6][S7]. Code MIT [S7]; the JOSS paper says source code and pretrained models are "distributed under a MIT license"; training data are Deezer internal sets that "we cannot release ... for copyright reasons" [S6].
- Speed: "100 times faster than real-time" on a GPU [S6]. An ONNX 4-stem port runs 30 s of stereo 44.1 kHz in 1.69 s on CPU (~18x realtime), fp16 19.7 MB per stem; its licence label (Apache-2.0) vs upstream MIT is flagged unresolved by the port's author [S41].
- No guitar stem: not a separation solution for this task. Only attractive for size/speed.

### 3.4 BS-RoFormer / Mel-Band RoFormer and community weights
- Papers: BS-RoFormer 9.80 dB on MUSDB18HQ without extra data, 93.4 M params for the SDX'23 system, extra data = in-house 500 songs [S24]; Mel-RoFormer 9.64 dB average, 84.2 M params, MUSDB18HQ only [S23]. Neither paper releases code or weights [S23][S24].
- Code: `bs-roformer` on PyPI is MIT (lucidrains) and ships no weights; it points to the MSST repo for third-party weights [S32]. The MSST README states no licence for code or weights and lists no guitar-specific model; the 6-stem HTDemucs4 is listed with guitar/piano SDR as "---" [S9].
- **BS-RoFormer SW (6-stem with guitar)** is the best guitar separator I found: 9.01 dB guitar SDR (UVR 5.6 build) on MVSep's guitar leaderboard [S30], 9.05 on the MVSep algorithm page [S35], vs 5.22 for Demucs 6s on the same private set [S35]. The training and validation data are not named [S30][S31][S35]. The ONNX/WebGPU port exists (336 MB fp16, 4 s chunks, "Without these rewrites the model loads but produces all-zero output on WebGPU") [S34]. Provenance: "The pretrained weights themselves were rehosted by jarredou without a stated license ... no provenance information" [S34]; the `unblend` card labels the RoFormer weights CC-BY-NC-SA-4.0 and "non-commercial" [S28]. A GGUF mirror says MIT, based on the same upstream ONNX [S33]. Net: treat as **licence unknown / likely NC**.
- Browser time: no measurement published [S34]; ESTIMATE: at >300 MB and ~0.2 B params (GGUF card) [S33] it is several times heavier than Demucs 6s; only plausible on WebGPU.

### 3.5 MDX-Net / MDX23C / UVR
- UVR GUI code is MIT; "no explicit license or terms of use" for the models; UVR's developers trained the bundled models except Demucs v3/v4 4-stem [S12]. No guitar models mentioned [S12].
- MDX23C in MSST: "trained only on MUSDB18HQ" (4 stems) [S9]. MVSep reports MDX23C (2024.06) guitar SDR 6.34 dB on its private set [S35]. No browser port found. KUIELab-MDX-Net SDR 7.54 dB (4-stem, MUSDB18) from the Demucs paper table [S8]; its own paper and repo were not opened.

### 3.6 SCNet
- Paper: 9.0 dB on MUSDB18-HQ without extra data; CPU inference "only 48% of HT Demucs" [S13]. The `audiojs` ONNX int8 card: 12.9 MB int8 / 42.8 MB fp32, 10.1 M params, MIT per the weights' author (secondary), stems drums/bass/other/vocals, trained on MUSDB18-HQ, SDR "other" 6.15 dB [S38]. The original code page shows no licence text [S39].
- Relevance: not usable as is (no guitar stem), but it is the template for option (b): a ~10 M-parameter separator that fits in 13 MB.

### 3.7 Guitar-specific separation
- No released separator trained for "guitar from a full band" with a clear licence was found. Candidates seen: MVSep Guitar models (BS-Roformer/MDX23C/MelRoformer ensembles; web service, no licence or training data stated) [S35]; MSR Challenge 2025 systems with a "guitars" class, code and checkpoints said to be open-sourced, licence not stated, training on RawStems + MoisesDB (licence not stated for RawStems; MoisesDB is non-commercial research only) [S26][S11] (the repo itself was not reachable); GuitarDuets (CC BY 4.0 paper, 58.6 min real + 106 min synthetic, separates one guitar from another, not guitar from band) [S29].
- Nothing was found trained on GuitarSet or Guitar-TECHS for separation. UNVERIFIED (search only).

### 3.8 Browser projects at a glance
| Project | Model | Runtime | Evidence of speed | Weights licence statement |
|---|---|---|---|---|
| sevagh free-music-demixer (archived 2025-04-26) | htdemucs, htdemucs_6s, fp16 81/53 MB | C++ (Eigen) to WASM | 7-min track 41 min (1 thread), ~9 min (8 workers) [S2] | "proprietary and not covered by the MIT license" [S2] |
| demucs-onnx (PyPI) | ht-demucs ft/6s/specialists | onnxruntime-web WASM | native: 6s RTF 0.20 on M4 Pro [S3][S37] | claims MIT, "parity-verified" [S3] (re-upload, UNVERIFIED as a grant) |
| bakkot/demucs-js | htdemucs 4-stem | onnxruntime WebGPU | ~3x realtime, author machine [S20] | defers to LICENSE.md (not read) [S20] |
| monteslu/htdemucs-web-onnx | htdemucs fp16 126 MB, 21 pieces | WebGPU | ~22x / ~8x realtime on RX 7600 [S19] | "mit" metadata [S19] |
| Kitmul article | htdemucs | ORT-web WASM worker | 3-5 min for 4 min of audio [S18] | n/a |
| elicwhite BS-RoFormer SW ONNX | 6-stem RoFormer | ORT-web WebGPU | none published [S34] | no stated licence for weights [S34] |
| transformers.js audio models | UNVERIFIED: no separation model found in this search | | | |

## 4. Option (b): train our own on CC BY data only

### 4.1 Data (all CC BY 4.0 per LICENCES.md and the pages opened)
| Source | What | Size (primary) | Use |
|---|---|---|---|
| Slakh2100 (redux) | 2100 synthesized multitrack songs, 44.1 kHz mono FLAC stems + MIDI; "Every mix has at least 1 instance of" guitar [S16]; every mixture contains a guitar track with at least 50 notes [S15] | 145 h of mixtures; 1500/375/225 train/val/test; 104.3 GB download, ~500 GB as wav [S16][S15][S45] | Backing stems and synthetic guitar stems. Train split is ~104 h (ESTIMATE: 145 h x 1500/2100). Guitar-only hours are not published (UNVERIFIED) |
| BabySlakh | first 20 tracks of Slakh2100, 16 kHz WAV | 882.9 MB [S17] | Debugging; the eval backing pool is its tracks 18-20 |
| GuitarSet | real guitar, hexaphonic + mic, CC BY 4.0 [S42] | Zenodo page gives no count (UNVERIFIED; my recollection of the paper is 360 excerpts, ~3 h) | Real guitar to mix over Slakh backing (players 00-03; 04 = dev, 05 = held out) |
| Guitar-TECHS | real guitar, 3 players, DI + mics, CC BY 4.0 [S44] | 4.1 GB file listing (page also shows an inconsistent 8.6 TB statistic) [S44] | More real guitar; alignment up to 100 ms [LICENCES.md 5.7] |
| NOT usable | MUSDB18(-HQ), MoisesDB, MedleyDB (NC) [S43][S11] | | Excluded: that is why all pretrained separators above are a problem |

Leakage rule: the eval backing is BabySlakh tracks 18-20 (EVALUATION.md 1.4). Training on the full Slakh train split must exclude `Track00018`-`Track00020` (BabySlakh = "first 20 tracks of Slakh2100" [S17]; their split membership in the redux release is UNVERIFIED). Keep GuitarSet player 05 out of everything.

### 4.2 What to train
| Variant | Description | Params / size | Inference in browser |
|---|---|---|---|
| b1 separator | SCNet-like or small BS-RoFormer-like 2-stem model: guitar vs rest, input stereo/mono mix, output guitar stem; then Basic Pitch on the stem | ~10 M params, ~13 MB int8 / 43 MB fp32 (SCNet scale [S38]) | onnxruntime-web, already in the extension (v1.29.0 per LICENCES.md 4.2); ~30-60 s on WASM for 90 s (ESTIMATE, section 3.6) |
| b2 note classifier | Per-note "is this guitar" classifier on Basic Pitch posteriorgram + CQT patch, trained on GuitarSet-over-Slakh mixes | ~1-5 M params, 1-5 MB (ESTIMATE) | seconds |
| b3 hybrid | b1 trained with a note-level loss (transcribe the stem) | as b1 | as b1 |

Training on the owner's RTX 4090 is plausible for b1/b2: SCNet-size models have been trained by individuals on MUSDB (100 songs) [S39]; for 1500 Slakh tracks, ESTIMATE 1-3 days for b1, hours for b2 (no source). Mixing recipe: GuitarSet (real) over Slakh backing at -6, -12 and other ratios on the TRAIN split, like the eval sets; plus Slakh-guitar over Slakh-backing for volume.

### 4.3 Risks specific to (b)
- **Synthetic-to-real gap**: Slakh is sample-based synthesized audio [S15]; the eval backing is synthetic too, so the baseline numbers (and any (b) gain on eval-v1) may overstate real-band performance. There is no CC BY real multitrack band set among the reviewed datasets (NC ones excluded). Pretrained real-music separators (Demucs) may generalise better to YouTube audio than a Slakh-trained model. The repo rule forbids YouTube audio in repos (EVALUATION.md 8.1), so a real-band check needs a separate, legally clean plan (own recordings, or an owner-held local-only test).
- **Information ceiling**: the baseline gate trained on mixes already removes only about half of non-guitar notes (FINDINGS.md); b2 is a stronger version of the same idea, with no evidence yet that it passes that ceiling. Separation attacks the "Basic Pitch takes the backing's pitch" loss (42 % of guitar notes missed at -12 dB, FINDINGS.md); a note classifier cannot recover notes Basic Pitch never emitted.
- Slakh upstream layers (Lakh MIDI composition rights, sample-library EULAs) remain MEDIUM risk (LICENCES.md 3.3).

## 5. Option comparison for 16 Jan

Effort and gain are ESTIMATES unless a number is cited; there is no measurement yet of any option on eval-v1.

| | (a) separation front end | (b) own model on CC BY mixes | (c) both |
|---|---|---|---|
| What | Run a 6-stem separator (Demucs 6s or BS-RoFormer SW class) before Basic Pitch | b1 separator and/or b2 classifier trained by us | Own separator (b1) + stronger presence/note filter (b2) |
| Effort | Experiment: ~1 day (section 7). Productising Demucs in the extension: 1-2 weeks (ONNX packaging, chunking, WebGPU/WASM fallback, first-run download of 53-136 MB) | b2: ~1 week. b1: 3-5 weeks (data pipeline, training, ONNX export, tuning, browser port) | b1 + b2 + integration: 5-8 weeks |
| Expected gain | Unknown until measured. Ceiling set by guitar SDR ~3-5 dB for Demucs 6s [S11][S35]: bleed notes likely remain; Basic Pitch on a 3 dB-SDR stem may still invent notes. BS-RoFormer SW class (~9 dB on MVSep set [S35]) would be much better but is licence-blocked | b2 alone: probably small, because the gate already trained on mixes removes half; b1: could approach Demucs-class quality on in-domain data, unproven | Best expected, highest effort |
| Licence risk | **HIGH**: MUSDB18-HQ (NC/educational) in training [S43], undisclosed internal data [S8], no weights licence [S1], RoFormer provenance unknown [S34]. A free NC tool is the best case; any paid tier is blocked | **LOW-MEDIUM**: CC BY 4.0 data; upstream Slakh/Lakh layers remain (LICENCES.md 3.3); architecture code MIT | LOW-MEDIUM if (a) means our own separator; HIGH if it means pretrained Demucs |
| In-browser cost | 53-258 MB download; WASM ~1-2 min per 90 s (ESTIMATE) or WebGPU 5-30 s | b1: 13-43 MB, 30-60 s WASM (ESTIMATE); b2: 1-5 MB, seconds | b1 + b2: as b1 |
| Technical risk | Synthetic-backing eval vs real audio; MV3 WASM threading; memory | Synthetic-to-real gap; training failures; quality unproven | As both |

## 6. Recommendation

1. **Now (before 16 Jan): run the section 7 experiment** with `htdemucs_6s` as a research-only upper bound for a pretrained separator. It costs about a day, uses no GPU, and answers the core question: how far does a front-end separator move final F1/precision on mix-m06 and mix-m12? Do not treat its numbers as a shipping plan.
2. **Decide on 16 Jan as (c) in sequence, with the licence-clean variant**: if the experiment shows a large gain, build **b1 (own CC BY separator)** rather than shipping Demucs/RoFormer weights; keep b2 as a cheap complement. If the gain is small (final precision stays below ~0.2 at -6 dB, proposal not evidence), separation alone does not fix the problem and (b)/(c) need rethinking, not (a).
3. **Do not ship or host any pretrained separator weights** until LAWYER Q1-Q3 are answered. If the lawyer clears Demucs for a free, non-commercial tool, the fastest route is `htdemucs_6s` ONNX fp16 (136 MB) via onnxruntime-web WebGPU with a WASM fallback, downloaded on first use.
4. Confidence: high on the licence picture and on the lack of a clean pretrained guitar separator; medium on browser timings (estimates from three independent sources); low on expected quality gain (no measurement).

## 7. Next experiment: htdemucs_6s on eval-v1 mixed clips (GitHub-hosted, no GPU)

Goal: guitar stem of each mixed clip -> existing product CLI -> existing scorer; compare with the baseline run `2026-12-01-baseline-phase2d-hosted` (mix-m06: final F1 0.14, precision 0.10; mix-m12: F1 0.07, precision 0.06; clean F1 0.49, per FINDINGS.md).

Steps (new workflow, e.g. `.github/workflows/eval-separation.yml`, `workflow_dispatch`, `ubuntu-latest`, no secrets, copied from `eval-baseline.yml`):

Implemented in EXP-02 as input `separate=htdemucs_6s` of `eval-baseline.yml` instead of a new workflow (EVALUATION.md 7.1): Demucs 4.0.1 + torch 2.5.1 CPU in a venv per shard, up to 12 shards, separation in `eval_hosted.py separate-shard`, the CLI via `run-shard --wav-root`, and `eval_hosted.py compare-baseline` in the score job (side by side with the committed baseline `SUMMARY.md`, plus `compare` if a baseline `results.json` is ever committed). Suggested label: `sep-htdemucs6s-phase2d-hosted`.

1. `prepare` job: unchanged from `eval-baseline.yml` (resolve product commit, restore/download GuitarSet + BabySlakh cache, build eval-v1 test sets, plan shards). Hosted manifest sha must match the baseline's (`a457bd42...`, RUN_INFO.txt); if not, results are not comparable (EVALUATION.md 8.3).
2. Per shard, install CPU torch and Demucs: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu` then `pip install demucs` (package name per README [S1]). Weights download on first run from Meta's host at runtime; do not commit them.
3. For each clip in `mix-m06`, `mix-m12` and, as a control, `clean` (the 60 `clean` clips show whether separation hurts solo guitar):
   - `ffmpeg -v error -i <set>/wav/<clip_id>.wav -ac 2 -ar 44100 tmp/<clip_id>.wav` (eval WAVs are mono 44.1 kHz, EVALUATION.md 1.1; Demucs expects stereo).
   - `demucs -n htdemucs_6s -d cpu --shifts 0 -o sep tmp/<clip_id>.wav` (`--shifts 0`: no random time shift, so separation is deterministic per EVALUATION.md 8.2) (flags per README [S1]; the 6-stem run writes `guitar.wav`; `--two-stems=guitar` is not documented in the README (only vocals/drums/bass), so do not rely on it).
   - `ffmpeg -v error -i sep/htdemucs_6s/<clip_id>/guitar.wav -ac 1 -ar 44100 -c:a pcm_s16le sepwav/<set>/wav/<clip_id>.wav`.
4. Run the CLI on the separated WAVs with the same flags as the baseline (`node tools/transcribe.mjs <wav> <out> --instrument guitar --dump-stages`). Minimal code change: add a `--wav-root` option to `eval_hosted.py run-shard` so line 237 (`wav = (sets_dir / set_id / 'wav' / ...)`) reads from `sepwav/` while references, manifest and scoring still use the original sets dir. Label must contain `phase2d` and no date (workflow validation); suggest `sep-htdemucs6s-phase2d`.
5. Score unchanged: `python guitar_ear/score_transcription.py score --sets <eval-v1> --runs <runs> --label ... --product-repo product --out ...`, then `score_transcription.py compare <baseline results.json> <new results.json>` (EVALUATION.md section 7 step 4; comparable because both are hosted runs on the same set manifest; verify the `compare` output says comparable).
6. Read: per set, stage `basic_pitch` recall/precision (baseline recall 75.5 % / 58.2 % at -6/-12 dB), `final` F1/precision, loss breakdown (how many "pitch changed" losses disappear at -12 dB), and `clean` vs `clean` baseline (separation damage on solo guitar).
7. Cost (ESTIMATE): the hosted baseline used 6,713 CLI-seconds for 5,484 audio-seconds [RUN_INFO.txt]; mixed + clean = the same 180 clips, so ~6,700 s of CLI plus Demucs CPU at ~1.5x duration [S1] = ~8,200 s of Demucs, about 4 shards x ~1 h each. If too slow, run `max_clips=15` first (smoke) then the full set.
8. Hygiene: artifacts must stay JSON/logs only (the workflow already checks no audio is uploaded); never commit stems or Demucs weights (EVALUATION.md 8.1). Demucs was not trained on GuitarSet or Slakh as far as known (training data per [S1][S8]), so there is no leakage; the eval backing remains synthetic (section 4.3).
9. Proposed decision rule (my proposal, to agree before running): (a)-style front end is worth pursuing if mix-m06 final F1 and precision both reach >= 0.30 (about 2-3x baseline) and clean F1 does not drop by more than 0.03.

## 8. Questions for a lawyer (max 4)

1. Weights trained on MUSDB18-HQ ("Other (Non-Commercial)", "educational purposes only" [S43]) and other NC data (MedleyDB BY-NC-SA 4.0 sources [S43]): may such weights (htdemucs*, SCNet, MDX23C, Open-Unmix hq) be run inside, or downloaded by users of, a free non-commercial extension? Does the answer change if a paid tier is added later (LICENCES.md Q2)?
2. Demucs: code is MIT but Meta states nothing about the weights [S1], and part of the training data is an undisclosed internal set [S8]. Can we host or link the `.th`/ONNX weights (third-party re-uploads claim MIT [S3][S14][S37]; the sevagh port says its weights are "proprietary" [S2])? Or must the extension fetch only from Meta's own URL?
3. Community RoFormer/MVSep weights with no licence or provenance, or labelled CC-BY-NC-SA-4.0 [S34][S28]: is any use acceptable in a free tool, and does a share-alike label reach our extension code?
4. YouTube: the API Services policy forbids to "separate, isolate, or modify the audio or video components of any YouTube audiovisual content" (III.I.7) [S46]. Does a client-side tab-capture extension that separates stems locally fall under it, and does the answer differ for an own-trained separator vs a pretrained one (LICENCES.md Q5)?

## 9. Sources opened (this task)

S1 https://github.com/facebookresearch/demucs
S2 https://www.github.com/sevagh/free-music-demixer
S3 https://pypi.org/project/demucs-onnx/
S4 https://zenodo.org/records/3267291 (Open-Unmix UMX-HQ)
S5 https://zenodo.org/records/5069601 (Open-Unmix UMX-L)
S6 https://www.github.com/deezer/spleeter/blob/master/paper.md
S7 https://pypi.org/project/spleeter
S8 https://ar5iv.labs.arxiv.org/html/2211.08553 (Hybrid Transformers for Music Source Separation)
S9 https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/016f103397b8ca83fd718aba530ca306485d93dd/README.md?plain=1
S10 https://huggingface.co/AEmotionStudio/roformer-models/blob/main/README.md
S11 https://arxiv.org/pdf/2307.15913 (MoisesDB)
S12 https://github.com/Anjok07/ultimatevocalremovergui
S13 https://arxiv.org/abs/2401.13276 (SCNet)
S14 https://huggingface.co/AEmotionStudio/htdemucs-models/blob/main/README.md
S15 https://arxiv.org/pdf/1909.08494 (Slakh paper)
S16 https://zenodo.org/record/4599666 (Slakh2100-redux)
S17 https://zenodo.org/records/4603844 (BabySlakh v1)
S18 https://dev.to/aralroca/i-ran-a-neural-network-in-a-browser-tab-to-split-a-song-into-stems-10mk
S19 https://huggingface.co/monteslu/htdemucs-web-onnx
S20 https://github.com/bakkot/demucs-js
S21 https://pypi.org/project/openunmix/
S22 https://sigsep.github.io/open-unmix (consistent with S21; not cited separately above)
S23 https://arxiv.org/pdf/2310.01809 (Mel-Band RoFormer)
S24 https://arxiv.org/pdf/2309.02612 (BS-RoFormer)
S25 https://github.com/iver56/BS-RoFormer (fork; page showed no licence text or weights)
S26 https://arxiv.org/pdf/2602.09042 (MSR Challenge 2025 system paper)
S27 https://huggingface.co/sevagh/gaborformer
S28 https://huggingface.co/Ryan5453/unblend
S29 https://arxiv.org/html/2507.01172v1 (GuitarDuets)
S30 https://mvsep.com/quality_checker/leaderboard/guitar
S31 https://mvsep.com/news/64
S32 https://pypi.org/project/bs-roformer
S33 https://huggingface.co/studio409/BSRoformer-SW-6Stem-GGUF
S34 https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx
S35 https://mvsep.com/algorithms/17
S36 https://huggingface.co/silverdaw/bs-roformer-rhythm-onnx
S37 https://huggingface.co/adowu/htdemucs-6s-onnx
S38 https://huggingface.co/audiojs/scnet
S39 https://gh.r-mj.com/starrytong/SCNet (mirror of the SCNet GitHub README)
S40 https://sigsep.github.io/open-unmix/js.html
S41 https://huggingface.co/Best-Practice/spleeter-4stems-onnx
S42 https://zenodo.org/record/3371780 (GuitarSet)
S43 https://zenodo.org/record/3338372 (MUSDB18-HQ)
S44 https://zenodo.org/records/14963133 (Guitar-TECHS)
S45 https://interactiveaudiolab.github.io/resources/datasets/slakh.html
S46 https://developers.google.com/youtube/terms/developer-policies

Repo files read: `docs/LICENCES.md`, `docs/benchmarks/2026-12-01-baseline-phase2d-hosted/FINDINGS.md`, `RUN_INFO.txt`, `docs/EVALUATION.md`, `.github/workflows/eval-baseline.yml`, `guitar_ear/eval_hosted.py`.

Not opened / UNVERIFIED: the Demucs weights' host terms (dl.fbaipublicfiles.com), UVR model release notes, the KUIELab-MDX-Net paper and repo, the `xlance-msr` repo (blocked by the fetch allowlist), the lucidrains repo page itself (PyPI used), the GuitarSet paper (excerpt count), Chrome MV3 cross-origin-isolation behaviour, any transformers.js separation model, and the Slakh redux split-to-track-id mapping.

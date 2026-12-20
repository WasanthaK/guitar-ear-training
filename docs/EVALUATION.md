# Evaluation method — `eval-v1`

Every accuracy number for guitar transcription (baseline S3-04, any model or pipeline decision, the CI check) is produced by this method. A number produced any other way is not reported as accuracy.

- Spec version: **`eval-v1`**. Any change to sections 1–4 creates `eval-v2`; numbers from different spec versions are never compared.
- Code to build (S3-02): see section 9. Owner run (S3-04): section 7.
- "Product repo" = `WasanthaK/youtube-music-notes`; "this repo" = `WasanthaK/guitar-ear-training`.

---

## 1. Test sets

### 1.1 Sets

| Set id | Contents | Clips | Ratio |
|---|---|---|---|
| `clean` | GuitarSet player 05, mono mic audio, unchanged | 60 | — |
| `mix-m06` | same 60 guitar tracks + BabySlakh backing | 60 | −6 dB |
| `mix-m12` | same 60 guitar tracks + BabySlakh backing | 60 | −12 dB |
| `dev` (not held out) | GuitarSet player 04, built exactly like `clean` + both mixes | 58 × 3 | as above |
| `ci` | 3 × 10 s excerpts of player 04 (section 6) | 3 | — |

All WAVs: mono, PCM 16-bit, **44 100 Hz**. The CLI resamples internally (22 050 Hz for Basic Pitch, 16 kHz for Guitar Ear; `extension/tools/transcribe.mjs`), so the input rate only has to be fixed, and 44.1 kHz keeps the guitar full-band like a real capture.

### 1.2 Clean set

1. Clip list: every `*.jams` under `C:\guitar-ear-data\GuitarSet` whose stem satisfies `split_for_track(stem) == 'test'` (`guitar_ear/prepare_guitarset.py:16-22`, i.e. stem starts with `05_`), minus `KNOWN_BAD_TIMINGS` (`prepare_guitarset.py:10-13`; contains no player-05 track). The builder asserts **exactly 60** clips (5 styles × 3 progressions × 2 tempos × comp/solo).
2. Audio: `find_audio(audio_root, stem)` (`prepare_guitarset.py:25-36`, picks `<stem>_mic.wav`), decoded with
   `ffmpeg -v error -i <mic.wav> -f s16le -ac 1 -ar 44100 pipe:1` into numpy, then written with `write_pcm16(path, audio, 44100)` from `guitar_ear/prepare_phase2d_babyslakh.py`. No gain change, no normalisation.
3. `clip_id` = GuitarSet stem, e.g. `05_BN1-129-Eb_comp`.

### 1.3 Held-out rule (player 05)

Player 05 is never used for training, tuning, threshold choice, checkpoint/seed selection, or choosing any constant in this spec or in the product pipeline. Tune on `dev` (player 04).

How existing code enforces it today (by split label only):

| Where | What |
|---|---|
| `guitar_ear/prepare_guitarset.py:16-22` | labels player 05 `test`, 04 `val`, rest `train` |
| `guitar_ear/train.py:141-142`, `guitar_ear/train_phase2.py:167-168`, `train_phase2e.py:176-181` (branch `phase2e-rhythm` / S2-02) | trainers load only `train` and `val` |
| `guitar_ear/evaluate.py:340-374`, `.github/workflows/calibrate-guitar-ear-phase2d.yml` | thresholds chosen on `val`, applied unchanged to `test` |
| `guitar_ear/prepare_phase2c_mixes.py:124-127` | player-05 crops appear only in phase-2c `test` rows (carried into `phase2d-combined.jsonl`, `prepare_phase2d_babyslakh.py:278-279`) |

Gaps that must change (S3-02):

1. Add `allow_test: bool = False` to `load_manifest` (`guitar_ear/data.py:27`) and `load_rhythm_manifest` (`data_phase2e.py`, after S2-02 merges); raise `ValueError` when `split == 'test'` and `allow_test` is false. Evaluation scripts pass `allow_test=True`; trainers do not.
2. Product-side constants (`extension/src/guitarEnginePhase2d.js`: `PASSES`, `ONSET_CLUSTER_SECONDS`, gate thresholds, solver costs) have no held-out rule in code; this rule covers them: change them only on `dev` evidence.

### 1.4 Mixed sets

Reuse these functions from `guitar_ear/prepare_phase2d_babyslakh.py` unchanged (import them; do not copy): `parse_stem_classes`, `stem_path`, `sum_stems`, `assign_split`, `rms`, `fixed_crop`, `mix_at_snr`, `write_pcm16`, `read_pcm16`. Plus `stable_int` from `guitar_ear/prepare_phase2c_mixes.py:22-23`.

1. **Backing pool.** `tracks = sorted(p for p in Path(babyslakh_root).rglob('Track*') if p.is_dir() and (p/'metadata.yaml').exists() and (p/'stems').is_dir())` (same discovery as `prepare_phase2d_babyslakh.py:193-196`). Assert `len(tracks) == 20`. Pool = `[t for i, t in enumerate(tracks) if assign_split(i, 20) == 'test']` → assert 3 tracks (expected `Track00018`–`Track00020`). Only BabySlakh test-split tracks are used, so no backing audio was seen in training.
2. **Backing signal.** For a pool track: all stems with `parse_stem_classes(...)[id].strip().lower() != 'guitar'` (the `background_paths` rule, `prepare_phase2d_babyslakh.py:208-215`) → `sum_stems(paths, 16000)` → `scipy.signal.resample_poly(x, 441, 160).astype(np.float32)` (16 kHz → 44.1 kHz; BabySlakh exists only at 16 kHz, `download_babyslakh.py:13`). BabySlakh guitar stems are never in the backing (their notes are not in the reference).
3. **Stem assignment.** Sort the 60 clip ids ascending; clip `k` (0-based) gets pool track `k % 3`.
4. **Backing offset.** `L` = guitar length (samples). If backing length `B < L`, `np.tile` the backing until `B ≥ L`. Candidates `c_j = round(j * (B − L) / 15)`, `j = 0..15`, deduplicated. A candidate is valid when every full 2.0 s block of `backing[c:c+L]` has `rms ≥ 1e-3` (ignore a trailing partial block). Pick `valid[stable_int(f'eval-v1:20261129:{clip_id}:{track.name}') % len(valid)]`; if none valid, the candidate with the highest minimum block RMS. The same offset is used for every ratio.
5. **Mix.** `mixed = mix_at_snr(guitar, fixed_crop(backing, c, L), ratio_db)` with `ratio_db ∈ {−6.0, −12.0}`. Ratio definition (from `mix_at_snr`): 20·log10(RMS(scaled guitar) / RMS(backing)) over the whole clip, before the shared peak limit to 0.98. Write with `write_pcm16(path, mixed, 44100)`.
6. `clip_id` = `<stem>__m06` / `<stem>__m12`. Reference notes are identical to the clean clip (no time shift).
7. Seed constant `MIX_SEED = 20261129`; there is no other randomness.

### 1.5 Clip length

Full track, capped at **90.0 s** (the extension captures at most 90 s). If a track is longer: cut audio at 90.0 s, drop notes with `start ≥ 90.0`, clamp `end` to 90.0, record `truncated: true`. GuitarSet excerpts are short, so the cap is expected to bind on zero clips; the builder prints the count. Rationale: full tracks need no window-selection rule (no choice to tune), and the cap keeps clip conditions inside what the product sees.

### 1.6 Set manifest

The builder writes `<out>\manifest.json`: `{spec: "eval-v1", split, builder_commit, python, numpy, scipy, jams, ffmpeg_version, clips: [{set, clip_id, wav, wav_sha256, ref_sha256, duration, backing_track, backing_offset_s, truncated}]}`. Its SHA-256 is the **set id** used in every results file. Commit a copy as `docs/benchmarks/sets/eval-v1-<split>.manifest.json` (hashes only, no audio, no notes). Sets are built once; rebuilding must reproduce the same hashes, otherwise it is a new set.

---

## 2. Reference format

One JSON per clip, `refs\<clip_id>.json`:

```json
{
  "clip_id": "05_BN1-129-Eb_comp__m06",
  "source": "guitarset+babyslakh",
  "ratio_db": -6.0,
  "sample_rate": 44100,
  "duration": 31.462,
  "notes": [
    {"start": 0.512313, "end": 1.100000, "midi": 51, "string": 5, "fret": 6}
  ],
  "spec": "eval-v1",
  "gs_track": "05_BN1-129-Eb_comp",
  "backing": {"track": "Track00018", "offset_s": 12.345},
  "stats": {"notes": 412, "tab_invalid": 0, "overlap_truncated": 3, "duplicates_dropped": 0, "unison_pairs": 0}
}
```

Required keys: `clip_id, source ("guitarset" | "guitarset+babyslakh"), ratio_db (null for clean), sample_rate, duration (WAV samples / 44100), notes`. The rest are optional metadata. Also write `notes_in\<clip_id>.json` = `{"notes": [{"start","end","midi"}]}` (string/fret stripped) for the solver-only run.

Derivation from GuitarSet JAMS (per track):

1. `jam = jams.load(path)`; `anns = jam.search(namespace='note_midi')`; assert `len(anns) == 6`.
2. String index `s = int(ann.annotation_metadata.data_source)`, assert the six values are `{0..5}`. `s = 0` is low E. Open MIDI by `s`: `{0: 40, 1: 45, 2: 50, 3: 55, 4: 59, 5: 64}`. **Extension string = `6 − s`** (1 = high e, 6 = low E; matches `STRINGS` in `extension/src/guitarEnginePhase2d.js:5-12`).
3. Per observation: `start = obs.time`, `end = obs.time + obs.duration`, `midi = floor(obs.value + 0.5)` (value is fractional MIDI), `fret = midi − open[s]`. If `fret ∉ [0, 24]`: keep the note with `string = fret = null`, count `tab_invalid`.
4. Per string, sorted by start: notes with |Δstart| < 1 ms and same midi are duplicates → keep the longer (`duplicates_dropped`). If `end > next.start` on the same string, set `end = next.start` (`overlap_truncated`). Then `end = max(end, start + 0.001)`.
5. Across strings: equal pitch at |Δstart| < 50 ms on two strings (unison) → keep both (`unison_pairs`).
6. Apply the 90 s cap (1.5). Sort by `(start, midi, string)`. Round times to 6 decimals.

---

## 3. Measurement points

Product repo at a commit that contains PR #16 (S3-03c). `--dump-stages` writes `<out>.stages.json` = `{basic_pitch, guitar_ear_gate, decoder, final}`, each `[{start, end, midi, string, fret}]`.

| Stage | Produced at | Isolates (vs previous row) | Metrics |
|---|---|---|---|
| `basic_pitch` | merged strict/balanced/sensitive passes, before any filter (`guitarEnginePhase2d.js:324`) | Basic Pitch + pass merging | note |
| `guitar_ear_gate` | after teaching-candidate filter **and** Guitar Ear gate (`:326`) | filter + gate (both; not separable here) | note |
| `decoder` | after tempo grid + musical decoder (`:329`) | rhythm quantisation, musical clean-up | note |
| `final` | returned notes, after fretboard solver (`pipeline.js:136`) | notes dropped by the solver; string/fret | note, TAB, playable |
| `solver_only` | `--notes-in notes_in\<clip>.json` | fretboard solver alone on perfect notes | TAB, placed, playable |

Rules:
1. A pipeline run is valid only if `result.summary.guitarEar.available === true`. Otherwise (Basic Pitch fallback) the three early stages are empty: the clip is `invalid` with reason `guitar_ear_unavailable`. Exception: a run labelled `*-no-guitar-ear` (CLI flag `--no-guitar-ear`) scores `final` only.
2. `solver_only` output: `result.notes[i].guitar` is `{string, fret}` or `null`, index-aligned with the input. The scorer asserts equal length and equal `midi` per index. It depends only on the reference, so it runs once (on `clean` refs) and is reported under `clean`.
3. `string`/`fret` of the first three stages are `null` and ignored.

---

## 4. Metrics

### 4.1 Matching

`mir_eval==0.8.2`. MIDI → Hz: `440 * 2 ** ((m - 69) / 12)`. Intervals `np.array([[start, end], ...])`, shape `(0, 2)` when empty. Before matching, any note with `end < start + 0.001` gets `end = start + 0.001` (counted).

```python
pairs = mir_eval.transcription.match_notes(
    ref_iv, ref_hz, est_iv, est_hz,
    onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None, strict=False)
pairs_off = mir_eval.transcription.match_notes(
    ref_iv, ref_hz, est_iv, est_hz,
    onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=0.2,
    offset_min_tolerance=0.05, strict=False)
```

If either side is empty, `TP = 0` without calling mir_eval.

### 4.2 Per-clip metrics

| Metric | Definition | Stages |
|---|---|---|
| `precision`, `recall`, `f1` | `TP/n_est`, `TP/n_ref`, `2PR/(P+R)` with `TP = len(pairs)`; P = 0 when `n_est = 0`; F1 = 0 when P+R = 0 | all but solver_only |
| `precision_off`, `recall_off`, `f1_off` | same with `pairs_off` (secondary) | all but solver_only |
| `tab_accuracy` | among `pairs` whose ref note has non-null string: share where est `(string, fret)` == ref `(string, fret)`; null est counts wrong; undefined if no such pair | final |
| `tab_f1` | F1 where TP = pairs with correct `(string, fret)` | final |
| `tab_accuracy` (solver) | share of ref notes with non-null string whose output `guitar` equals ref `(string, fret)` | solver_only |
| `placed_share` | share of input notes with non-null `guitar` | solver_only |
| `playable_share` | see 4.3 | final, solver_only, reference |
| `onset_err_ms` | median of `est.start − ref.start` over `pairs` (diagnostic, signed) | all but solver_only |

Store the raw counts per clip (`n_ref, n_est, tp, tp_off, tab_pairs, tab_correct, n_playable, n_placed`) so that pooling and re-aggregation need no re-scoring.

### 4.3 Playable

A note is playable iff: `string ∈ 1..6`, `fret ∈ 0..24`, `fret == midi − open(string)` (open by extension string: 1→64, 2→59, 3→55, 4→50, 5→45, 6→40), and in its onset group no other note uses the same string and `max(fret) − min(fret) ≤ 4` over fretted (`fret > 0`) notes. Onset group: sort by start; a note joins the current group if `start − group_first_start ≤ 0.050 s`, else starts a new group. `playable_share = n_playable / n_notes` (null-string notes count as not playable). Also computed on the reference itself (row `reference`) as a sanity check of the rule.

### 4.4 Aggregation (per set × stage)

1. Clip order: `clip_id` ascending.
2. `mean`, `median` over clips where the metric is defined; report `n_clips_defined`.
3. `pooled`: from summed counts (`ΣTP/Σn_est`, `ΣTP/Σn_ref`, F1 from those; TAB = `Σtab_correct/Σtab_pairs`).
4. Bootstrap 95 % CI for `mean` and `pooled`: `rng = np.random.default_rng(20261129)`; `idx = rng.integers(0, n_clips, size=(1000, n_clips))`, generated once per set and reused for every stage and metric; per resample compute the statistic (nan-mean for mean); CI = `np.percentile(stats, [2.5, 97.5])`.
5. Headline numbers: `final` `f1` (clip mean, CI) and `final` `tab_accuracy` (pooled), per set.

### 4.5 Invalid clips

A clip is invalid if: CLI exit ≠ 0, output or stages file missing, Guitar Ear unavailable (3.1), any est `midi` not an integer in 0..127, or non-finite times. Invalid clips are listed in `invalid` and left out of the aggregates. A run with any invalid clip is marked `valid: false` and may not be used for a decision.

---

## 5. Output layout

```
docs/benchmarks/
  sets/eval-v1-test.manifest.json      # set ids (1.6)
  <YYYY-MM-DD>-<label>/                # label: [a-z0-9-]+, e.g. 2026-12-02-baseline-phase2d
    results.json
    SUMMARY.md
```

Raw CLI outputs stay on the PC under `C:\guitar-ear-data\eval-runs\<YYYY-MM-DD>-<label>\` (not committed).

### 5.1 `results.json`

```json
{
  "schema": "guitar-ear-eval-results/v1",
  "spec": "eval-v1",
  "label": "baseline-phase2d",
  "date": "2026-12-02",
  "valid": true,
  "provenance": {
    "training_commit": "<sha>", "product_commit": "<sha>", "product_dirty": false,
    "cli": "node tools/transcribe.mjs --instrument guitar --dump-stages",
    "cli_benchmark_mode": "node-cli-v1",
    "engine": "<result.engine>", "guitar_ear_model": "<summary.guitarEar.model>",
    "guitar_ear_onnx_sha256": "<sha256 of public/models/guitar-ear-v0.2d-core.onnx + .data>",
    "node": "v22.x.y",
    "npm_packages": {"@spotify/basic-pitch": "1.0.1", "@tensorflow/tfjs": "x", "onnxruntime-node": "1.29.0"},
    "python": "3.12.x", "mir_eval": "0.8.2", "numpy": "x", "scipy": "x",
    "scorer_sha256": "<sha256 of score_transcription.py>",
    "set_manifest_sha256": {"clean": "<sha>", "mix-m06": "<sha>", "mix-m12": "<sha>"},
    "run_outputs_sha256": "<sha256 over sorted 'name sha256' lines of all CLI outputs>",
    "os": "Windows-10-...", "wall_seconds": 0
  },
  "config": {
    "onset_tolerance_s": 0.05, "pitch_tolerance_cents": 50.0,
    "offset_ratio_secondary": 0.2, "offset_min_tolerance_s": 0.05,
    "playable": {"group_window_s": 0.05, "max_span_frets": 4, "max_fret": 24},
    "bootstrap": {"resamples": 1000, "seed": 20261129, "ci": 0.95}
  },
  "sets": {
    "clean": {
      "n_clips": 60,
      "stages": {
        "final": {
          "n_ref": 0, "n_est": 0,
          "f1": {"mean": 0.0, "median": 0.0, "pooled": 0.0, "ci95_mean": [0.0, 0.0], "ci95_pooled": [0.0, 0.0], "n_clips_defined": 60},
          "precision": {"...": "same shape"}, "recall": {}, "f1_off": {}, "precision_off": {}, "recall_off": {},
          "tab_accuracy": {}, "tab_f1": {}, "playable_share": {}, "onset_err_ms": {"median_pooled": 0.0}
        },
        "basic_pitch": {}, "guitar_ear_gate": {}, "decoder": {}, "solver_only": {}, "reference": {}
      }
    },
    "mix-m06": {}, "mix-m12": {}
  },
  "clips": [
    {"set": "clean", "clip_id": "05_BN1-129-Eb_comp", "duration": 31.462,
     "stages": {"final": {"n_ref": 0, "n_est": 0, "tp": 0, "tp_off": 0, "tab_pairs": 0, "tab_correct": 0,
                          "n_playable": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "f1_off": 0.0,
                          "tab_accuracy": 0.0, "tab_f1": 0.0, "playable_share": 0.0, "onset_err_ms": 0.0}}}
  ],
  "invalid": [{"set": "mix-m12", "clip_id": "...", "reason": "guitar_ear_unavailable"}]
}
```

Metrics not defined for a stage are omitted (not `null`, not 0).

### 5.2 `SUMMARY.md`

```markdown
# <label> — <date> (eval-v1)

Product <product_commit[:7]> · model <guitar_ear_model> · Node <node> · mir_eval 0.8.2 · valid: yes · invalid clips: 0

| Set | Stage | F1 mean [95% CI] | F1 median | F1 pooled | P pooled | R pooled | F1 off0.2 mean | TAB acc pooled [95% CI] | Playable |
|---|---|---|---|---|---|---|---|---|---|
| clean | basic_pitch | 0.000 [0.000–0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | — | — |
| clean | guitar_ear_gate | … | | | | | | — | — |
| clean | decoder | … | | | | | | — | — |
| clean | final | … | | | | | | 0.000 [0.000–0.000] | 0.000 |
| clean | solver_only | — | — | — | — | — | — | 0.000 [0.000–0.000] | 0.000 |
| clean | reference | — | — | — | — | — | — | — | 0.000 |
| mix-m06 | … | | | | | | | | |
| mix-m12 | … | | | | | | | | |

Median onset error (final, pooled): clean 0 ms · mix-m06 0 ms · mix-m12 0 ms
```

Three decimals everywhere; CI as `[lo–hi]`.

---

## 6. CI subset

| Clip id | Source track | Excerpt |
|---|---|---|
| `ci-rock-solo` | `04_Rock1-130-A_solo` | 10.0 s |
| `ci-funk-comp` | `04_Funk2-119-G_comp` | 10.0 s |
| `ci-jazz-comp` | `04_Jazz2-110-Bb_comp` | 10.0 s |

1. Player 04 (dev), not 05: the CI gate steers development, so it must not see held-out material.
2. Excerpt start `t0 = max(0, first_ref_onset − 0.5)`, length 10.0 s; notes with `t0 ≤ start < t0 + 10` kept, shifted by `−t0`, `end` clamped to 10.0. Built by `build_eval_sets.py --ci`. If a listed track is missing, the builder fails; replace it with the same style and comp/solo and record the change here.
3. Stored in the **product repo** (public; the regression happens there and its CI runs on GitHub-hosted Ubuntu, not the owner's PC): `extension/test-fixtures/eval-ci/` = `<clip>.wav`, `<clip>.ref.json`, `<clip>.notes_in.json`, `ATTRIBUTION.md`, `baseline.json`. Scorer copy at `eval/score_transcription.py`, byte-identical to this repo's `guitar_ear/score_transcription.py` (CI compares its sha256 with `baseline.json.provenance.scorer_sha256`).
4. `ATTRIBUTION.md` text (verbatim):

   > Audio excerpts and annotations in this folder are derived from GuitarSet: Q. Xi, R. M. Bittner, J. Pauwels, X. Ye and J. P. Bello, "GuitarSet: A Dataset for Guitar Transcription", 19th International Society for Music Information Retrieval Conference (ISMIR), Paris, 2018. https://zenodo.org/record/3371780. Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: 10-second excerpts of tracks 04_Rock1-130-A_solo, 04_Funk2-119-G_comp, 04_Jazz2-110-Bb_comp; converted to mono 16-bit 44.1 kHz WAV; note annotations converted to JSON with string/fret numbering 1 = high e.

5. CI step (in `build-extension.yml`, after the Node CLI test): `actions/setup-python` 3.12, `pip install numpy mir_eval==0.8.2`, run the CLI with `--dump-stages` on the 3 WAVs and `--notes-in` on the 3 `notes_in` files, then `python eval/score_transcription.py ci --fixtures extension/test-fixtures/eval-ci --runs $RUNNER_TEMP/eval-ci --baseline extension/test-fixtures/eval-ci/baseline.json`.
6. Fail when any of (pooled over the 3 clips, vs `baseline.json`):

   | Check | Fails if |
   |---|---|
   | CLI exit / invalid clip | any |
   | scorer sha256 or mir_eval version ≠ baseline | any (re-baseline needed) |
   | `final` note F1 (onset only) | drop > **0.03** |
   | `final` TAB accuracy | drop > **0.05** |
   | `solver_only` TAB accuracy | drop > **0.02** |

   Any metric rising > 0.03 passes with a `::warning::` "baseline stale".
7. `baseline.json` is the `results.json` of the CI subset produced **by the CI job itself** (Ubuntu), printed to the log and committed in a PR that says why it changed. Never generate it on Windows.

---

## 7. Commands (owner PC, PowerShell)

Prerequisites: Node 22 (`node --version` → `v22.*`), FFmpeg on PATH, product repo checked out at the commit under test (must include PR #16), `npm install` in `extension\`.

```powershell
$ErrorActionPreference = "Continue"   # native stderr must not abort the loop
$Py    = "C:\Users\User\youtube-music-notes\research\guitar_ear\.venv\Scripts\python.exe"
$Train = "C:\Users\User\guitar-ear-training"   # this repo's checkout; adjust
$Prod  = "C:\Users\User\youtube-music-notes"
$Data  = "C:\guitar-ear-data"

# 0. one-time setup
& $Py -m pip install -r "$Train\guitar_ear\requirements-eval.txt"
node --version
Push-Location "$Prod\extension"; npm install; Pop-Location

# 1. build sets (once; check printed manifest sha256 against docs/benchmarks/sets/ if it exists)
& $Py "$Train\guitar_ear\build_eval_sets.py" --split test --guitarset "$Data\GuitarSet" --babyslakh "$Data\BabySlakh" --out "$Data\eval-v1"
& $Py "$Train\guitar_ear\build_eval_sets.py" --split val  --guitarset "$Data\GuitarSet" --babyslakh "$Data\BabySlakh" --out "$Data\eval-v1-dev"
& $Py "$Train\guitar_ear\build_eval_sets.py" --ci         --guitarset "$Data\GuitarSet" --out "$Data\eval-v1-ci"

# 2. run the CLI (resumable: skips clips already done)
$Label = "2026-12-02-baseline-phase2d"
$Runs  = "$Data\eval-runs\$Label"
$sw = [Diagnostics.Stopwatch]::StartNew()
Push-Location "$Prod\extension"
foreach ($set in "clean", "mix-m06", "mix-m12") {
  New-Item -ItemType Directory -Force "$Runs\$set\pipeline" | Out-Null
  foreach ($wav in Get-ChildItem "$Data\eval-v1\$set\wav\*.wav" | Sort-Object Name) {
    $out = "$Runs\$set\pipeline\$($wav.BaseName).json"
    if (Test-Path "$Runs\$set\pipeline\$($wav.BaseName).stages.json") { continue }
    node tools/transcribe.mjs $wav.FullName $out --instrument guitar --dump-stages 2>&1 |
      Out-File -Append -Encoding utf8 "$Runs\$set\cli.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED $($wav.Name) (exit $LASTEXITCODE)" }
  }
}
New-Item -ItemType Directory -Force "$Runs\clean\solver" | Out-Null
foreach ($ref in Get-ChildItem "$Data\eval-v1\clean\notes_in\*.json" | Sort-Object Name) {
  node tools/transcribe.mjs --notes-in $ref.FullName "$Runs\clean\solver\$($ref.Name)" 2>&1 |
    Out-File -Append -Encoding utf8 "$Runs\clean\cli.log"
}
Pop-Location
"wall_seconds=$([int]$sw.Elapsed.TotalSeconds)" | Out-File -Encoding utf8 "$Runs\wall.txt"

# 3. score
& $Py "$Train\guitar_ear\score_transcription.py" score --sets "$Data\eval-v1" --runs $Runs `
    --label $Label --product-repo $Prod --out "$Train\docs\benchmarks\$Label"

# 4. compare two runs (validity checks + paired bootstrap)
& $Py "$Train\guitar_ear\score_transcription.py" compare `
    "$Train\docs\benchmarks\<A>\results.json" "$Train\docs\benchmarks\<B>\results.json"

# 5. determinism check (S3-04, once): two runs on the CI clips must give identical hashes
Push-Location "$Prod\extension"
foreach ($n in 1, 2) {
  New-Item -ItemType Directory -Force "$Data\eval-runs\det-$n" | Out-Null
  foreach ($wav in Get-ChildItem "$Data\eval-v1-ci\*.wav") {
    node tools/transcribe.mjs $wav.FullName "$Data\eval-runs\det-$n\$($wav.BaseName).json" --dump-stages 2>&1 | Out-Null
  }
}
Pop-Location
Get-ChildItem "$Data\eval-runs\det-*\*.stages.json" | Get-FileHash | Sort-Object { Split-Path $_.Path -Leaf } | Format-Table Hash, Path
```

Time the first clip; at the observed rate, the 180 pipeline runs may take hours (Basic Pitch runs on TF.js pure-JS CPU). Step 2 can be stopped and restarted.

### 7.1 Hosted run (GitHub Actions)

`.github/workflows/eval-baseline.yml` runs steps 1–3 on GitHub-hosted `ubuntu-latest` runners (never the owner's PC). Manual only; inputs `sets` (`clean` | `clean+mixed`), `label` (default `baseline-phase2d-hosted`; must contain `phase2d`; the run date is prefixed), `product_ref` (default `main`; must contain PR #16), `max_clips` (empty = all 60 stems; N = N clean stems spread over the sorted list, plus the same stems in each mix, for a smoke run). Research input `separate` (`none` default | `htdemucs_6s`, SEPARATION_OPTIONS.md 7): with `htdemucs_6s` each shard job installs CPU torch + Demucs (pinned, separate venv), separates its own planned clips (clean too, as a control) into a scratch WAV root on the runner, and runs the CLI with `eval_hosted.py run-shard --wav-root`; references, manifest and scoring are unchanged, up to 12 shards are planned, `hosted.json` gets a `separation` block (model, Demucs/torch versions, weights sha256, per-shard Demucs seconds), the label must contain `htdemucs6s`, and the `score` log adds a side-by-side table with the committed baseline `SUMMARY.md` and the 7 step 9 decision rule. Research only: the weights are fetched from Meta at runtime and never committed, uploaded or shipped (SEPARATION_OPTIONS.md 8). `separate=none` produces the same outputs as before.

- Jobs: `prepare` (resolve `product_ref` to one commit used by every job; GuitarSet + BabySlakh from Zenodo into the Actions cache, key on records 3371780 / 4603844; step 1; plan up to 6 shards balanced by clip duration) → `shard` × N (rebuild the sets from the cache and require the same manifest sha256; run step 2 with the same flags and layout, via `guitar_ear/eval_hosted.py run-shard`) → `score` (merge shards, step 3 with `mir_eval==0.8.2`, never the fallback matcher, then `guitar_ear/eval_loss_breakdown.py`).
- BabySlakh is downloaded even for `sets=clean`, because the builder always builds the whole test split; that keeps the manifest the same as a full build.
- The `score` log prints, between `===== EVAL-BASELINE: … =====` markers: run info (provenance, shard timings, CLI failures, invalid clips), `SUMMARY.md` in full, and `LOSS_BREAKDOWN.md`. That file holds a per-stage table (note P/R/F1, TAB accuracy, TAB-F1, incl. `solver_only`), the 10 clips per set with the lowest `final` F1 with their stage F1s, and where reference notes are lost (missed by `basic_pitch`, lost/regained at `guitar_ear_gate`, `decoder` and `final`, each with a cause) plus false positives per stage. These are diagnostics, not eval-v1 metrics.
- Artifact `eval-baseline-<date>-<label>` (30 days): `results.json`, `SUMMARY.md`, `LOSS_BREAKDOWN.md`, `loss_breakdown.json`, `hosted.json`, `plan.json`, the full set manifest, and the raw CLI JSON outputs and logs (`runs/`). The workflow checks that no audio is uploaded (8.1). Commit only `results.json` and `SUMMARY.md` to `docs/benchmarks/` (5).
- Differences from the PC run: `provenance.wall_seconds` is the summed CLI time over all shards, not elapsed time. `npm install --no-package-lock` keeps `product_dirty` false. The transitive `@tensorflow/tfjs` version is in `hosted.json` (`environment.tfjs`).
- Subset runs (`sets=clean`, or `max_clips` set) are scored against a filtered manifest. Its sha256 becomes `set_manifest_sha256`, and the full manifest's sha256 is in `hosted.json`. A subset run is never a baseline for a full run.
- Comparability: numbers from a hosted run are comparable to a PC run only if every 8.3 provenance condition holds. In particular, `set_manifest_sha256` must be equal. The manifest also records `builder_commit`, Python, numpy, scipy and FFmpeg versions, so in practice it differs between the PC and a hosted runner even for identical clips. `hosted.json` `content_sha256_full` (a hash over clip ids and WAV/reference hashes only) shows whether two builds hold the same clips, but `compare` still reports `NOT COMPARABLE`. Compare hosted runs with hosted runs.
- The CI subset baseline (6.7) remains the product CI job's own `results.json`. This workflow never produces or replaces `baseline.json`.
- A run with any invalid clip or a shard/environment mismatch fails its last step (results are still printed and uploaded) and may not be used for a decision (4.5).

---

## 8. Rules

### 8.1 Repository content
1. No YouTube audio, and no audio derived from it, in any repo, ever. Product benchmark recordings are evaluation-only and stay off-repo (`THIRD_PARTY_DATA.md`).
2. Never commit BabySlakh audio, eval WAVs, reference JSONs or CLI outputs to this repo. Only the 3 CI excerpts (CC BY 4.0, with `ATTRIBUTION.md`) are committed, in the product repo.

### 8.2 Determinism
1. Seeds: `MIX_SEED = 20261129` (mix offsets), bootstrap seed `20261129`. Nothing else is random.
2. Pinned: `mir_eval==0.8.2` (in `guitar_ear/requirements-eval.txt`, which also lists `numpy`, `scipy`, `jams>=0.3.4` at the versions recorded by the first baseline); product `@spotify/basic-pitch 1.0.1`, `onnxruntime-node 1.29.0` (exact in `extension/package.json`); Node 22. There is no npm lockfile, so `@tensorflow/tfjs` is recorded from `npm ls` in `results.json`.
3. Sets are fixed by the manifest hashes (1.6), not by library versions.
4. The CLI uses its own deterministic resampler (`transcribe.mjs` usage text). S3-04 verifies two identical runs give byte-identical `.stages.json` (7, step 5) and records the result in the baseline `SUMMARY.md`.

### 8.3 Valid comparison between two runs
All must hold, else `compare` prints `NOT COMPARABLE: <reason>` and exits 1:
1. Same `spec`, same `set_manifest_sha256` per set, same clip list.
2. Same `scorer_sha256`, `mir_eval`, `config`.
3. Both `valid: true` (no invalid clips).
4. Same `cli_benchmark_mode` (`node-cli-v1`). Node-CLI numbers are never compared with Chrome-extension numbers (different resampler).
5. Same Node major and `npm_packages`, unless the package change is the thing being tested (say so in the label).
6. Exactly one intended difference (model, product commit, or CLI flag), named in both labels.
7. Both scored by `mir_eval` (`provenance.matcher == "mir_eval"`); a run scored by the numpy fallback matcher (`EVAL_ALLOW_FALLBACK_MATCHER=1`, for tests without mir_eval only) is never comparable.

### 8.4 Claims
1. "B is better than A" on a set requires the paired bootstrap 95 % CI of Δ (clip-mean `final` F1, same `idx` matrix as 4.4) to lie entirely above 0. Otherwise report "no detectable difference".
2. Model/pipeline decision default: adopt B if it is better (8.4.1) on `mix-m06` or `mix-m12`, and not worse (CI of Δ not entirely below 0) on any set, and `final` TAB accuracy pooled does not drop by more than 0.01 on any set.
3. `dev` numbers are never reported as held-out accuracy.

---

## 9. Files S3-02 creates

| File | Repo | Purpose |
|---|---|---|
| `guitar_ear/build_eval_sets.py` | this | sections 1–2; args `--split test|val`, `--ci`, `--guitarset`, `--babyslakh`, `--out`; output `<out>\{clean,mix-m06,mix-m12}\{wav,refs,notes_in}\` + `manifest.json`; with `--ci` a flat folder in the section-6 layout (`<clip>.wav`, `<clip>.ref.json`, `<clip>.notes_in.json`, `ATTRIBUTION.md`) |
| `guitar_ear/score_transcription.py` | this | sections 3–5 and 8.3; subcommands `score`, `compare`, `ci`; depends only on numpy + mir_eval (+ stdlib) |
| `guitar_ear/requirements-eval.txt` | this | 8.2 |
| `guitar_ear/test_eval_scoring.py` | this | pytest on hand-made refs/estimates: exact match → F1 1.0; 60 ms onset shift → 0; 1-semitone error → 0; wrong string same pitch → TAB 0; JAMS string mapping `data_source 5 → string 1`; bootstrap reproducible |
| `guitar_ear/data.py` change | this | 1.3 gap 1 |
| `extension/test-fixtures/eval-ci/*`, `eval/score_transcription.py`, CI step | product | section 6 (separate product PR) |

---

## 10. Open questions (defaults apply unless the owner says otherwise)

1. **Mix ratios.** Default −6 and −12 dB (guitar RMS vs backing RMS). Adding 0 dB costs 60 more pipeline runs.
2. **CI location.** Default: fixtures and a scorer copy in the product repo, gate in `build-extension.yml`. Alternative: a GitHub-hosted job in this repo that checks out the public product repo (keeps one scorer copy, but is manual-only under the S2-01 policy, so it does not gate product PRs).
3. **CI clips from player 04, not 05.** Default 04, so the held-out set never steers development.
4. **Playable span.** Default `max − min fret ≤ 4` within an onset group. Before any candidate is scored, S3-04 checks the `reference` playable share on `clean`. If it is below 0.98, the owner chooses 5 and the spec is bumped. This check uses no estimate.

## 11. Chord score (CHORD-01, report only)

Added 20 Dec 2026 for the product's chord names (youtube-music-notes PR #34). It doesn't change sections 1–9: the sets, references, note metrics, gates and hashes stay the same.

- The prepare job runs `guitar_ear/chord_eval.py refs`, which copies every `chord` annotation from each test track's JAMS file into `sets-json/chords/<track>.json`, with its metadata. Nothing is assumed about which annotation is instructed and which is performed, so each one is scored separately and reported under its own `data_source`.
- The score job runs `guitar_ear/chord_eval.py score` on the pipeline outputs' `chords` field and writes `chords.json` next to `results.json`. It uses `mir_eval.chord` metrics (`root`, `majmin`, `thirds`, `sevenths`, `mirex`), weighted by time and pooled per set. Clip windows follow the reference (`duration`, and `excerpt_start_s` where there is one).
- Runs from a product commit without chord names count as `no_chords`. A failure in this step only gives a warning, so it can't fail a note run.
- Tests: `guitar_ear/test_chord_eval.py` (in eval-tests.yml).

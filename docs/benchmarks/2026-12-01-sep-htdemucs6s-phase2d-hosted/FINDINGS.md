# EXP-02 findings: guitar separation (htdemucs_6s) in front of the pipeline

**Research only.** Demucs `htdemucs_6s` weights have no stated licence and were trained partly on non-commercial data (SEPARATION_OPTIONS.md §8). This measures what separation *could* do. It is not a shipping candidate.

Run [46701910656](https://github.com/WasanthaK/guitar-ear-training/actions/runs/46701910656): 180 clips, 0 invalid, mir_eval 0.8.2. The product is the same commit as the baseline (`c8c4cd9`, *before* the EXP-01 decoder fix), so the only difference is separation. Tables: [BASELINE_COMPARE.md](BASELINE_COMPARE.md), [SUMMARY.md](SUMMARY.md), [LOSS_BREAKDOWN.md](LOSS_BREAKDOWN.md).

## Result (final stage, pooled)

| Set | F1 | Precision | Recall | TAB acc |
|---|---|---|---|---|
| Clean guitar | 0.491 → 0.500 | 0.434 → 0.446 | 0.566 → 0.568 | 0.500 → 0.504 |
| Band mix −6 dB | 0.136 → **0.348** (×2.6) | 0.101 → **0.274** | 0.209 → **0.478** | 0.490 → 0.513 |
| Band mix −12 dB | 0.074 → **0.288** (×3.9) | 0.062 → **0.229** | 0.090 → **0.388** | 0.437 → 0.483 |

- **Separation is the biggest single lever found so far for band recordings.** F1 rises 2.6× at −6 dB and 3.9× at −12 dB, and solo guitar is not harmed.
- **Basic Pitch recall on mixes rises** (−6 dB 0.755 → 0.861; −12 dB 0.582 → 0.745). It stops taking the backing's pitch for the guitar's.
- **Decision rule (SEPARATION_OPTIONS §7.9):**
  - F1 ≥ 0.30: passes (0.348).
  - Precision ≥ 0.30: a near miss (0.274).
  - Clean drop ≤ 0.03: passes (it rose).
  - The tool printed "NOT DECIDABLE" only because `set_manifest_sha256` differs. The manifest records the training-repo commit that built the sets, and this run came from a branch. The set *content* is identical: `content_sha256_full` is `e26d127e…` in both runs.

## Speed (relevant to running it in the browser)

- **Total time:** Demucs took 4,116 CPU-seconds for 5,484 s of audio on 4-vCPU runners. That is **0.75× real time**, faster than real time on CPU in Python/PyTorch.
- **Weights:** 55 MB.
- **In the browser:** ONNX in WASM is typically 2–4× slower than native PyTorch CPU. That suggests about 2–4 minutes for a 90 s capture without WebGPU. This is an estimate, not measured.

## Next

1. **Combined run:** separation plus the EXP-01 decoder fix (now on product main), [run 46711811664](https://github.com/WasanthaK/guitar-ear-training/actions/runs/46711811664). EXP-01 alone raised mix precision by about 40 %, so the precision bar may be met.
2. **If the combined run clears the bar:** the 16 Jan decision is no longer "whether" to separate but "which separator we can ship". That points to training our own small CC BY separator (SEPARATION_OPTIONS §6), using this run as the upper-bound reference.

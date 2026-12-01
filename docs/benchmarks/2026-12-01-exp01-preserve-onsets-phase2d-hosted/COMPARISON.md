# EXP-01: decoder keeps detected onsets vs baseline

Baseline: [2026-12-01-baseline-phase2d-hosted](../2026-12-01-baseline-phase2d-hosted/FINDINGS.md). The experiment changes only the product branch `sprint/EXP-01-decoder-keep-onsets` (`DECODER_PRESERVE_ONSETS = true`). Same 180 clips, same scorer, mir_eval 0.8.2, 0 invalid clips.

Final stage, pooled:

| Set | Recall | Precision | F1 pooled | F1 mean [95% CI] | TAB acc |
|---|---|---|---|---|---|
| Clean | 0.566 → **0.766** | 0.434 → **0.587** | 0.491 → **0.664** | 0.555 → **0.689** [0.661–0.714] | 0.500 → 0.513 |
| Mix −6 dB | 0.209 → **0.297** | 0.101 → **0.144** | 0.136 → **0.194** | 0.126 → **0.192** | 0.490 → 0.481 |
| Mix −12 dB | 0.090 → **0.154** | 0.062 → **0.107** | 0.074 → **0.126** | 0.069 → **0.126** | 0.437 → 0.459 |

- **Notes lost at the decoder (clean): 3,207 → 1,428.** "Onset moved" fell from 2,138 to 295. What remains is mostly "pitch changed" (1,044): notes pruned out of chords. That's the target for the next experiment, the chord-voicing rules in `guitarMusicalDecoder.js:41-152`.
- **The gain beats the prediction** (clean F1 0.59–0.64 predicted, 0.664 measured), and the bootstrap intervals don't overlap with the baseline's on clean.
- **Earlier stages are unchanged,** so the experiment touched only the decoder.
- **The fretboard solver is unchanged in this experiment,** so `solver_only` TAB stays at 0.561.

Known side effects:
- **Rhythm guitar voice:** the Diagnostics "Rhythm guitar" test voice splits strums wider than 40 ms.
- **TAB position:** notes sit at their detected onsets, slightly off the beat lines.

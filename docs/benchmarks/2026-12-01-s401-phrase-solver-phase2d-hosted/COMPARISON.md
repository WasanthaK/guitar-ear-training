# S4-01: whole-phrase fretboard solver vs baseline

Baseline: [2026-12-01-baseline-phase2d-hosted](../2026-12-01-baseline-phase2d-hosted/FINDINGS.md). Product branch `sprint/S4-01-phrase-solver` (`SOLVER = 'phrase'`). The branch predates the EXP-01 decoder fix, so note-level numbers compare with the original baseline. Same 180 clips, 0 invalid.

| Measure (pooled) | Baseline (cluster solver) | Phrase solver |
|---|---|---|
| **Solver only, clean (true notes in): TAB accuracy** | 0.561 [0.491–0.634] | **0.642** [0.561–0.714] |
| Final TAB accuracy, clean | 0.500 | **0.536** |
| Final TAB accuracy, mix −6 dB | 0.490 | 0.492 |
| Final TAB accuracy, mix −12 dB | 0.437 | **0.463** |
| Playable share, clean / −6 / −12 | 0.978 / 0.822 / 0.808 | **0.987 / 0.926 / 0.932** |
| Note F1, clean (should be ~unchanged) | 0.491 | 0.492 |

- **Solver-only TAB accuracy is up 8.1 points.** The new solver's weights come from first principles only; nothing was fitted to these clips (eval-v1 §8). Tuning on GuitarSet players 00–04 could add more.
- **Playable share on mixes rose from about 0.81–0.82 to about 0.93.** Fewer impossible stretches when the input notes are noisy.
- **Note F1 is essentially unchanged.** The small differences come from how unplaceable notes are handled.
- **Next:** the product PR merges main (with EXP-01) into this branch, and a combined eval run follows.

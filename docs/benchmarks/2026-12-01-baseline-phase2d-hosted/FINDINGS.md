# Baseline findings: Phase-2d, eval-v1, 1 Dec 2026

Run: [eval-baseline #46689510324](https://github.com/WasanthaK/guitar-ear-training/actions/runs/46689510324), GitHub-hosted. Product `c8c4cd9`, model `guitar-ear-v0.2d-hardneg.best.pt`, mir_eval 0.8.2. 60 held-out GuitarSet player-05 tracks × 3 sets (clean, mixed at −6 dB, mixed at −12 dB), 180 clips, 0 invalid. Full tables: [SUMMARY.md](SUMMARY.md), [LOSS_BREAKDOWN.md](LOSS_BREAKDOWN.md).

## The answer in one line

On solo guitar the pipeline hears almost every note, then the **decoder throws away 37 % of them, mostly by moving their timing**. Once a backing band is added, the pipeline **cannot tell the guitar from the other instruments**: 90–94 % of what it writes down isn't guitar.

## Key numbers (pooled over all clips)

| Set | Notes found by Basic Pitch | Notes in final TAB (recall) | Final note F1 | Final precision | Right string+fret (TAB acc) |
|---|---|---|---|---|---|
| Clean guitar | 96.4 % | 56.6 % | 0.49 (mean 0.56) | 0.43 | 0.50 |
| Mixed, guitar −6 dB | 75.5 % | 20.9 % | 0.14 | 0.10 | 0.49 |
| Mixed, guitar −12 dB | 58.2 % | 9.0 % | 0.07 | 0.06 | 0.44 |
| Solver fed the true notes | — | — | — | — | 0.56 |

## Findings

1. **The decoder is the biggest loss on clean guitar.**
   - It loses 3,207 of 8,715 real notes (36.8 %).
   - 2,138 of those are **"onset moved"**: the note is still there with the same pitch, but its start time was shifted 50–200 ms. That looks like snapping notes to the beat grid.
   - Another 642 had their pitch changed and 427 were removed.
   - Without the timing shift, clean recall would be roughly 80 % instead of 57 %.
   - This is probably most of the "something is missing" heard in Chrome.
2. **With a backing band, separating the guitar is the core problem.**
   - Basic Pitch writes down every instrument: 140,000 note candidates against 8,715 real guitar notes at −6 dB.
   - The Guitar Ear filter removes only about half of them, so precision stays at 5–10 %.
   - At −12 dB, Basic Pitch also misses 42 % of the guitar notes, mostly as "pitch changed": it takes the backing's pitch at the same moment.
   - No tuning of the later stages can fix this. It needs either a much better guitar-presence model or guitar source separation in front of the pipeline.
3. **The fretboard solver is wrong about half the time, even with perfect notes.**
   - Solver-only TAB accuracy is 0.56. Final TAB accuracy is 0.50 clean and 0.44–0.49 mixed.
   - Its choices are almost always *playable* (98–100 %) but often *not where the player put them*.
   - This is the case for S4-01 (whole-phrase solver).
4. **Timing that survives is accurate.** Median onset error of matched notes is −3 to −8 ms.
5. **Accompaniment ("comp") clips are the hardest on clean audio.** All 10 lowest clean clips are comp (strummed chords): the decoder collapses dense chords. Solo clips dominate the worst mixed clips, because few, quieter notes get buried.

## What this means for a learner

- On solo-guitar videos the app gets about half the notes right, and half the string/fret choices.
- On normal band recordings it currently produces mostly wrong notes.
- Learners mostly use band recordings, so finding 2 is the one that decides whether the tool is useful.

## Suggested next steps (for discussion, not yet in the plan)

1. **Quick experiment:** score the decoder with its onset shift disabled, keeping the original Basic Pitch onsets and only grouping notes into chords. The CLI and scorer already support this comparison. If finding 1 is right, clean F1 should rise sharply.
2. **S4-01 whole-phrase fretboard solver:** finding 3 confirms it's worth building, judged by `solver_only` TAB accuracy (0.56 baseline).
3. **The 16 Jan decision (S4-03) should centre on finding 2.** The options are:
   - (a) a guitar-separation front end, which needs a licence check of the separation model's weights (Demucs weights are UNVERIFIED in the licence review);
   - (b) a much stronger guitar-presence model trained on mixes;
   - (c) both.
   Note-level tuning won't move the mixed numbers.

## Caveats

- **Mix ratios:** −6 and −12 dB put the guitar 6–12 dB *below* the backing. That's harder than many guitar-focused videos, but realistic for band mixes. A 0 dB set was not run.
- **Not comparable with PC runs:** hosted numbers compare only with other hosted runs (EVALUATION.md §7.1), because the set manifest records library versions.
- **Phase-2d only:** the shipped model. Phase-2e was not evaluated.

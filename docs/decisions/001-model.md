# Decision 001: which model to train next (S4-03)

Status: **approved by the owner, as written, on 17 Dec 2026** · Drafted 16 Dec 2026 · Due 16 Jan 2027

## Decision

**Train the audio side: finish and ship our own guitar separator (`sep-v1`, option E in SEPARATOR_PLAN §9) in front of Guitar Ear.** Do not train a learned notes-to-TAB model or a single audio-to-TAB network this round. Keep the EXP-01 decoder fix and the S4-01 phrase solver. Retraining Guitar Ear's pitch and onset heads is the next audio experiment (EXP-03), after `sep-v1` ships.

## The numbers behind it

All hosted eval-v1, 180 held-out clips (GuitarSet player 05, clean and over Slakh backing at −6 and −12 dB), final stage, pooled.

| Pipeline | Clean F1 | −6 dB F1 | −12 dB F1 | TAB acc (clean / −6 / −12) |
|---|---|---|---|---|
| Baseline (1 Dec) | 0.491 | 0.136 | 0.074 | 0.500 / 0.490 / 0.437 |
| EXP-01 + S4-01 solver (product main) | 0.665 | 0.202 | 0.130 | 0.564 / 0.496 / 0.477 |
| EXP-01 + Demucs `htdemucs_6s`, no solver (research only) | 0.671 | 0.423 | 0.342 | 0.519 / 0.521 / 0.486 |
| **+ our `sep-v1-pilot`, fp32, Python** (run 47380569053) | **0.667** | **0.539** | **0.448** | 0.565 / 0.510 / 0.507 |
| + our `sep-v1-pilot`, the extension's JS path (run 47458903078) | 0.667 | 0.538 | 0.449 | 0.563 / 0.507 / 0.508 |
| + our `sep-v1-pilot`, int8 (run 47380587161) | 0.586 | 0.284 | 0.144 | rejected |

Applying the S4-03 rule:

- **Notes on band mixes are where most accuracy is lost.** Without separation, F1 on a −6 dB mix is 0.202 against 0.665 on clean guitar, and 85 % of the notes written on that mix are not in the reference. TAB accuracy hardly moves between clean and mixed (0.56 vs 0.50), so the gap is notes, not fingering. That is the "train the audio model" branch.
- **Within the audio side, the front end is the largest lever measured.** Our separator lifts −6 dB F1 from 0.202 to 0.539 (×2.7) and beats Demucs (0.423), with no loss on clean guitar. With it, 59 % of reference notes survive at −6 dB, against 32 % before. The remaining loss is spread over Basic Pitch (18 % missed) and the decoder (16 % lost, mostly pitch changes), which is what EXP-03 would target.
- **TAB is the second weakness, not the first.** With the S4-01 solver, placing the true notes gets 0.642 of strings and frets right, and 97–99 % of chords are playable. A learned notes-to-TAB model needs much more TAB than the licence review clears (below), so it is not funded now.
- **"Train nothing" doesn't fit:** band-mix F1 without separation is 0.20.

## Data and licence status (LICENCES.md, S4-02)

- **Separator training data:** Slakh2100-redux, GuitarSet players 00–03, Guitar-TECHS and NSynth, all CC BY 4.0. Medium risk: Slakh is rendered from Lakh MIDI of copyrighted songs and from unnamed sample libraries. Player 05 and the eval backing tracks (Track00018–20) are excluded in code.
- **Weights:** released by the owner on 4 Dec 2026 under CC BY-NC 4.0 (`sep-v1-pilot`, a pre-release). That licence binds others, not the owner, so a paid tier stays open. Whether trained weights carry the dataset attribution duties is unsettled (LICENCES §1.3, for a lawyer).
- **Not used:** MUSDB18, MoisesDB, SynthTab, DadaGP, anything made by Demucs, and any YouTube audio.
- **TAB data for a learned solver:** only GuitarSet and Guitar-TECHS are clean (a few hours). DadaGP needs the authors' permission; SynthTab is non-commercial; tab sites forbid scraping.

## Size and speed budget (browser, CPU)

Gate G1 (SEPARATOR_PLAN §5.3): 90 s of audio in ≤ 120 s single-thread WASM and ≤ 60 s multi-thread on the owner's laptop, model ≤ 15 MB, peak memory ≤ 600 MB.

- **Size:** the pilot model is 9 MB fp32. The int8 file (3 MB) loses too much (−6 dB F1 0.284), so the extension uses fp32.
- **Speed:** a random-weight model of the same size took 53 s single-thread and 23 s with 4 threads for 90 s of audio, in headless Chrome on a 4-vCPU runner (run 46788467257). The extension currently runs single-thread. The Node CLI separates at about 0.09× real time.
- **Memory:** that same run peaked at 923 MB in the renderer, **over the 600 MB budget**. This is the main open item for shipping.
- Not measured yet: the owner's laptop, and a real 90 s capture inside the extension.

## The score `sep-v1` must beat to ship

Gate G5 on held-out eval-v1, at one product commit, against no separation:

- −6 dB pooled final F1 **≥ 0.35** (≥ 0.42 means parity with Demucs). The pilot has 0.539.
- Better than no separation on both −6 and −12 dB. The pilot is: 0.539 vs 0.202 and 0.448 vs 0.130.
- Clean F1 drop ≤ 0.03 and TAB accuracy drop ≤ 0.01. The pilot has +0.002 F1 and +0.001 TAB.
- Gate G6: the extension's JS path within ±0.01 of the Python run on every set. The pilot passes (0.000, −0.001, +0.001).
- Still to pass: the owner's listening check on real band recordings, laptop timing, and peak memory ≤ 600 MB.

Until all of these pass, the switch stays off by default and labelled beta (product PR #26). Any later model, EXP-03 included, must beat 0.667 / 0.538 / 0.449 F1 and 0.563 clean TAB accuracy, with no set dropping more than 0.01.

## What would change this decision

- **The listening check fails on real band recordings.** eval-v1's backing uses the same renderer as the training data, so 0.539 may flatter the model. Then ship nothing new (option D, "best on solo guitar") and look for real-band training audio that is licence-clean.
- **Memory or laptop speed can't meet the budget** with the current model. Then shrink to the `c_small` preset (2.9 MB; 15 s single-thread in the same test) and rerun G5.
- **Legal advice says the CC BY-NC weights or the Lakh MIDI compositions block a paid tier.** Then retrain on cleared data or change the weights licence.
- **A large, permission-cleared TAB dataset appears** (for example DadaGP with the authors' consent). Then compare a single audio-to-TAB network against Guitar Ear plus a learned solver on clean TAB-F1 (0.375 today).
- **After `sep-v1`, clean F1 stays near 0.67 with the decoder still losing about 16 % of notes.** Then fund EXP-03, the Guitar Ear pitch and onset head retrain.

## Sign-off

Decision: ☒ As written ☐ With changes ☐ Other

Approved by the owner on 17 Dec 2026 (Asia/Colombo). Merging this change is the owner's sign-off.

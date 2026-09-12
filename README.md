# Guitar Ear Training

Private training repository for the Guitar Ear component used by youtube-music-notes.

## Goal

Train a compact frame-level listener that predicts:

- guitar presence/activity
- guitar attack probability

Phase 1 uses GuitarSet primarily for attack learning. GuitarSet is positive-only guitar material, so the presence head must not be interpreted as a reliable guitar/non-guitar classifier yet. Phase 2 must add non-guitar negatives and mixtures.

## Runner

The repository is intended for the Windows self-hosted GitHub Actions runner attached to the RTX 4090 machine.

Current Python/CUDA environment:

- Python 3.12 venv: `C:\Users\User\youtube-music-notes\research\guitar_ear\.venv`
- PyTorch 2.9.1 + CUDA 12.6
- NVIDIA GeForce RTX 4090
- FFmpeg 9.x

## Persistent data

Runner datasets and checkpoints are stored outside the GitHub Actions workspace so checkout cleanup and machine restarts do not remove them:

- GuitarSet source: `C:\guitar-ear-data\GuitarSet`
- source manifest: `C:\guitar-ear-data\guitarset.jsonl`
- optimized cached manifest: `C:\guitar-ear-data\guitarset.cached.jsonl`
- 16 kHz mono PCM cache: `C:\guitar-ear-data\cache16k`
- persistent checkpoints: `C:\guitar-ear-data\checkpoints`

The optimized trainer saves an atomic resume checkpoint after every epoch and resumes from the next epoch after interruption.

## Dataset split

GuitarSet is split by performer to reduce leakage:

- players other than 04/05: train
- player 04: validation — 58 usable tracks
- player 05: held-out test — 60 usable tracks
- total usable tracks — 358

Known bad-timing tracks are excluded by `prepare_guitarset.py`.

## Optimized training pipeline

The original loader launched FFmpeg for every sample and decoded an entire recording before retaining a 3-second crop. The optimized path converts GuitarSet once to cached 16 kHz mono PCM WAV and reads only the requested crop.

Normal optimized settings:

- batch size 32
- 4 persistent DataLoader workers
- pinned memory on CUDA
- prefetch factor 2

A 30-epoch batch-8 baseline took roughly 6 minutes 40 seconds. The cached batch-32 path can perform equivalent amounts of optimization far faster; the current best Phase-1 checkpoint came from the optimized run and was selected at epoch 103.

## Shared GPU policy

Guitar Ear is intentionally allowed to coexist with other RTX 4090 workloads such as Ollama. GPU utilization by itself is not a blocker.

A real batch-32 forward/backward smoke test measured approximately:

- peak CUDA allocated memory: 1.65 GiB
- peak CUDA reserved memory: 2.43 GiB

The optimized training workflow therefore selects batch size from currently free VRAM:

- 5000 MiB or more free: requested batch size, normally 32
- 3500–4999 MiB free: cap at 16
- 2200–3499 MiB free: cap at 8
- below 2200 MiB free: refuse training to protect the active GPU workload

This policy is deliberately conservative around the measured batch-32 memory peak.

## Phase 1 results

Best checkpoint:

`C:\guitar-ear-data\checkpoints\guitar-ear-v0.1-optimized.best.pt`

Checkpoint metadata:

- best epoch: 103
- validation attack F1 used for checkpoint selection: 0.8341
- training phase: `phase1_guitarset_attack_learning`

### Full-recording frame evaluation

Thresholds are selected using player 04 validation data only and then applied unchanged to held-out player 05.

Held-out player-05 frame attack metrics at threshold 0.525:

- precision: 0.8794
- recall: 0.8804
- F1: 0.8799
- macro track F1: 0.8801

### Physical attack event evaluation

GuitarSet chord/accompaniment annotations often contain one note onset per string separated by only a few milliseconds. Treating every note onset as an independent physical attack badly understates attack-detection recall. The label-spacing analysis found that accompaniment tracks have a median consecutive note-onset gap of about 15.7 ms, while solo tracks have a median gap around 240.5 ms.

For physical attack evaluation, near-simultaneous reference note onsets are clustered within 25 ms, predicted peaks are separated by at least 50 ms, and matches allow ±50 ms. Both the detection threshold and all tuning choices are fixed before scoring player 05.

Held-out player-05 physical attack results at validation-selected threshold 0.575:

- precision: 0.9439
- recall: 0.9333
- event F1: 0.9386
- macro track F1: 0.9366
- matched timing MAE: about 5.1 ms

These results validate Phase-1 attack detection on held-out GuitarSet performers. They do not prove robustness on mixed commercial recordings and do not validate guitar presence discrimination.

## Workflows

- `RTX 4090 Runner Check` — runner/CUDA health check.
- `CUDA Smoke Test` — small CUDA compute test.
- `Prepare GuitarSet` — dataset download and manifest preparation.
- `Train Guitar Ear` — baseline/resumable trainer.
- `Train Guitar Ear Optimized` — cached, shared-GPU-aware training path.
- `Evaluate Guitar Ear Held-Out Test` — full-recording held-out evaluation.
- `Analyze GuitarSet Attack Labels` — note-onset spacing diagnostics.
- `Guitar Ear Training Memory Smoke` — real forward/backward VRAM coexistence test.

## Next phases

1. Phase 1 attack learning and performer-held-out validation — complete.
2. Add licensed non-guitar negatives and synthetic mixtures so the presence head learns guitar vs non-guitar.
3. Evaluate presence and attack robustness on mixtures and out-of-domain recordings.
4. Evaluate the selected model on real product benchmark clips without using those clips for training.
5. Integrate the Guitar Ear gate ahead of pitch transcription and compare the full pipeline against the previous Basic Pitch-only baseline.

# Guitar Ear Training

Private training repository for the Guitar Ear component used by youtube-music-notes.

## Goal

Train a compact frame-level listener that predicts:

- guitar presence/activity
- guitar attack probability

The first phase uses GuitarSet primarily for attack learning. GuitarSet is positive-only guitar material, so later phases must add non-guitar negatives and synthetic mixtures before presence scores should be treated as a reliable instrument detector.

## Runner

The repository is intended for the Windows self-hosted GitHub Actions runner attached to the RTX 4090 machine.

Current Python/CUDA environment:

- Python 3.12 venv: `C:\Users\User\youtube-music-notes\research\guitar_ear\.venv`
- PyTorch 2.9.1 + CUDA 12.6
- NVIDIA GeForce RTX 4090
- FFmpeg 9.x

## Persistent data

Runner datasets are stored outside the GitHub Actions workspace so repeated checkouts do not re-download them:

- `C:\guitar-ear-data\GuitarSet`
- `C:\guitar-ear-data\guitarset.jsonl`

Dataset and model checkpoints are not committed to Git.

## Workflows

- `RTX 4090 Runner Check` — manual health/safety check.
- `CUDA Smoke Test` — manual small CUDA compute test.
- `Prepare GuitarSet` — manual dataset download and manifest preparation.
- `Train Guitar Ear` — manual guarded training workflow. Defaults to 3 epochs and batch size 8 for the first validation run.

The training workflow refuses to start when GPU utilization is above 25% or free VRAM is below 12 GB.

## Dataset split

GuitarSet is split by performer to reduce leakage:

- players other than 04/05: train
- player 04: validation
- player 05: test

Known bad-timing tracks are excluded by `prepare_guitarset.py`.

## Next phases

1. Validate the data pipeline and a short 3-epoch run.
2. Train the first 30-epoch Guitar Ear v0.1 attack model.
3. Add non-guitar negatives and synthetic guitar/non-guitar mixtures.
4. Evaluate on held-out real-world clips and integrate the Guitar Ear gate before pitch transcription.

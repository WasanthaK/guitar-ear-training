# Third-Party Training Data

This repository does not commit third-party audio. Datasets are downloaded to persistent runner storage and are used according to their published licenses.

## GuitarSet

Purpose: Phase 1 guitar attack learning and positive guitar examples.

Source: GuitarSet / Zenodo record 3371780.

Material used by the training pipeline:

- annotations
- mono microphone audio

License recorded in generated manifests: CC BY 4.0.

The performer split used by this project holds player 04 for validation and player 05 for test. Two known timing-problem tracks are excluded by the preparation script.

## NSynth

Purpose: Phase 2 non-guitar negatives for the initial guitar-presence prototype.

Official source: Google Magenta NSynth dataset.

Published license: Creative Commons Attribution 4.0 International (CC BY 4.0).

Initial Phase 2 experiment downloads only:

- `nsynth-valid.jsonwav.tar.gz`
- `nsynth-test.jsonwav.tar.gz`

The full NSynth train archive is intentionally not required for the first presence experiment. Guitar-family examples are excluded from the negative pool. The valid archive is split by instrument identity into product train/validation negatives, and the official NSynth test instruments remain held out for product test negatives.

Attribution/citation requirements must be carried into any product or publication that uses models trained on this material.

## Slakh2100 — planned Phase 2b

Purpose: realistic synthetic polyphonic mixtures and non-guitar stems after the NSynth presence plumbing is validated.

Published license: Creative Commons Attribution 4.0 International (CC BY 4.0).

Slakh2100 is substantially larger than the initial NSynth prototype and is not downloaded by the current Phase 2 preparation workflow.

## Dataset policy

Do not add arbitrary commercial recordings, YouTube audio, or datasets carrying non-commercial restrictions to the training corpus. Product benchmark recordings may be used for evaluation only unless a separate training license has been verified and documented.

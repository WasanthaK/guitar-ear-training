# Stage diagnostics — 2026-12-01-sep-htdemucs6s-exp01-phase2d-hosted (eval-v1)

## Per-stage table (pooled)

| Set | Stage | n_ref | n_est | P | R | F1 | F1 mean | TAB acc | TAB-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | basic_pitch | 8715 | 34568 | 0.243 | 0.964 | 0.388 | 0.398 | — | — |
| clean | guitar_ear_gate | 8715 | 20125 | 0.403 | 0.932 | 0.563 | 0.589 | — | — |
| clean | decoder | 8715 | 11134 | 0.597 | 0.763 | 0.670 | 0.699 | — | — |
| clean | final | 8715 | 11096 | 0.599 | 0.763 | 0.671 | 0.699 | 0.519 | 0.348 |
| clean | solver_only | 8715 | 8715 | — | — | — | — | 0.561 | 0.561 * |
| mix-m06 | basic_pitch | 8715 | 63273 | 0.119 | 0.861 | 0.209 | 0.218 | — | — |
| mix-m06 | guitar_ear_gate | 8715 | 34130 | 0.204 | 0.799 | 0.325 | 0.341 | — | — |
| mix-m06 | decoder | 8715 | 16406 | 0.311 | 0.585 | 0.406 | 0.420 | — | — |
| mix-m06 | final | 8715 | 15227 | 0.332 | 0.580 | 0.423 | 0.431 | 0.521 | 0.220 |
| mix-m12 | basic_pitch | 8715 | 64070 | 0.101 | 0.745 | 0.178 | 0.190 | — | — |
| mix-m12 | guitar_ear_gate | 8715 | 34333 | 0.167 | 0.656 | 0.266 | 0.285 | — | — |
| mix-m12 | decoder | 8715 | 16098 | 0.253 | 0.467 | 0.328 | 0.342 | — | — |
| mix-m12 | final | 8715 | 14727 | 0.272 | 0.460 | 0.342 | 0.347 | 0.486 | 0.166 |

TAB is defined only for `final` and `solver_only` (earlier stages carry no string/fret). `*` solver_only TAB-F1 is derived here (TP = correctly placed notes), not an eval-v1 metric.

## Lowest final F1 (10 per set)

### clean

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_SS1-100-C#_comp | 28.8 | 102 | 0.160 | 0.247 | 0.337 | 0.337 | 0.214 | 0.784 | 0.850 | 0.843 |
| 05_SS1-68-E_comp | 42.3 | 143 | 0.208 | 0.330 | 0.430 | 0.440 | 0.338 | 0.629 | 0.978 | 1.000 |
| 05_SS2-88-F_comp | 43.6 | 196 | 0.190 | 0.287 | 0.448 | 0.448 | 0.345 | 0.638 | 0.848 | 0.898 |
| 05_SS3-98-C_comp | 39.2 | 199 | 0.230 | 0.345 | 0.517 | 0.520 | 0.418 | 0.688 | 0.861 | 1.000 |
| 05_Funk1-114-Ab_comp | 25.3 | 181 | 0.449 | 0.638 | 0.572 | 0.572 | 0.536 | 0.613 | 0.919 | 0.961 |
| 05_Rock2-142-D_comp | 27.0 | 460 | 0.645 | 0.769 | 0.571 | 0.573 | 0.815 | 0.441 | 0.261 | 0.402 |
| 05_Rock2-85-F_comp | 45.2 | 325 | 0.456 | 0.591 | 0.580 | 0.584 | 0.515 | 0.674 | 0.575 | 0.582 |
| 05_SS3-84-Bb_comp | 45.7 | 211 | 0.262 | 0.391 | 0.586 | 0.587 | 0.495 | 0.720 | 0.796 | 0.848 |
| 05_SS2-107-Ab_comp | 35.9 | 222 | 0.360 | 0.511 | 0.602 | 0.604 | 0.552 | 0.667 | 0.676 | 0.694 |
| 05_BN1-147-Gb_comp | 19.6 | 96 | 0.321 | 0.470 | 0.605 | 0.608 | 0.452 | 0.927 | 0.584 | 0.667 |

### mix-m06

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_BN1-147-Gb_solo__m06 | 19.6 | 27 | 0.048 | 0.086 | 0.110 | 0.126 | 0.074 | 0.444 | 0.083 | 0.037 |
| 05_BN3-119-G_solo__m06 | 32.3 | 62 | 0.055 | 0.084 | 0.129 | 0.213 | 0.135 | 0.500 | 0.161 | 0.081 |
| 05_BN1-129-Eb_solo__m06 | 22.3 | 44 | 0.103 | 0.177 | 0.227 | 0.227 | 0.141 | 0.591 | 0.385 | 0.273 |
| 05_SS1-100-C#_comp__m06 | 28.8 | 102 | 0.111 | 0.185 | 0.239 | 0.240 | 0.144 | 0.725 | 0.635 | 0.843 |
| 05_Funk1-97-C_solo__m06 | 29.7 | 58 | 0.066 | 0.110 | 0.194 | 0.246 | 0.160 | 0.534 | 0.226 | 0.362 |
| 05_SS2-88-F_comp__m06 | 43.6 | 196 | 0.127 | 0.195 | 0.243 | 0.249 | 0.163 | 0.526 | 0.883 | 0.898 |
| 05_SS3-84-Bb_solo__m06 | 45.7 | 111 | 0.103 | 0.185 | 0.263 | 0.277 | 0.172 | 0.703 | 0.372 | 0.414 |
| 05_SS3-98-C_comp__m06 | 39.2 | 199 | 0.156 | 0.236 | 0.280 | 0.280 | 0.183 | 0.598 | 0.908 | 1.000 |
| 05_SS1-68-E_comp__m06 | 42.3 | 143 | 0.142 | 0.232 | 0.281 | 0.288 | 0.193 | 0.566 | 0.790 | 1.000 |
| 05_Funk3-112-C#_solo__m06 | 34.3 | 70 | 0.117 | 0.223 | 0.297 | 0.297 | 0.185 | 0.757 | 0.547 | 0.371 |

### mix-m12

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_BN1-147-Gb_solo__m12 | 19.6 | 27 | 0.032 | 0.050 | 0.092 | 0.093 | 0.053 | 0.370 | 0.000 | 0.037 |
| 05_Jazz2-187-F#_comp__m12 | 20.5 | 247 | 0.098 | 0.089 | 0.115 | 0.094 | 0.211 | 0.061 | 0.600 | 0.530 |
| 05_BN3-119-G_solo__m12 | 32.3 | 62 | 0.038 | 0.059 | 0.105 | 0.137 | 0.090 | 0.290 | 0.056 | 0.081 |
| 05_Funk1-97-C_solo__m12 | 29.7 | 58 | 0.049 | 0.073 | 0.102 | 0.145 | 0.091 | 0.362 | 0.524 | 0.362 |
| 05_SS3-84-Bb_solo__m12 | 45.7 | 111 | 0.078 | 0.120 | 0.157 | 0.171 | 0.107 | 0.432 | 0.292 | 0.414 |
| 05_BN1-129-Eb_solo__m12 | 22.3 | 44 | 0.076 | 0.135 | 0.173 | 0.173 | 0.110 | 0.409 | 0.222 | 0.273 |
| 05_SS2-88-F_comp__m12 | 43.6 | 196 | 0.119 | 0.162 | 0.187 | 0.186 | 0.128 | 0.342 | 0.881 | 0.898 |
| 05_SS1-68-E_solo__m12 | 42.3 | 78 | 0.051 | 0.076 | 0.131 | 0.189 | 0.119 | 0.462 | 0.056 | 0.333 |
| 05_SS2-107-Ab_comp__m12 | 35.9 | 222 | 0.163 | 0.191 | 0.200 | 0.204 | 0.216 | 0.194 | 0.605 | 0.694 |
| 05_SS3-98-C_comp__m12 | 39.2 | 199 | 0.133 | 0.186 | 0.211 | 0.211 | 0.145 | 0.382 | 0.882 | 1.000 |

## Where notes are lost

Reference notes, followed stage by stage (onset 50 ms, pitch 50 cents). `lost at X` = matched at the previous stage, unmatched at X; `regained` = the reverse. Percentages are of n_ref.

| Set | clips | n_ref | missed by basic_pitch | matched at basic_pitch | lost at guitar_ear_gate | lost at decoder | lost at final | regained | matched at final |
|---|---|---|---|---|---|---|---|---|---|
| clean | 60 | 8715 | 317 (3.6%) | 8398 (96.4%) | 279 (3.2%) | 1467 (16.8%) | 3 (0.0%) | 0 (0.0%) | 6649 (76.3%) |
| mix-m06 | 60 | 8715 | 1209 (13.9%) | 7506 (86.1%) | 540 (6.2%) | 1870 (21.5%) | 37 (0.4%) | 0 (0.0%) | 5059 (58.0%) |
| mix-m12 | 60 | 8715 | 2221 (25.5%) | 6494 (74.5%) | 774 (8.9%) | 1650 (18.9%) | 65 (0.7%) | 0 (0.0%) | 4005 (46.0%) |

Cause of each miss/loss: `merged` = a same-pitch estimate within 50 ms is matched to another reference note; `onset_moved` = same pitch 50–200 ms away; `pitch_changed` = another pitch within 50 ms; `removed` = nothing nearby.

| Set | Where | count | merged | onset_moved | pitch_changed | removed |
|---|---|---|---|---|---|---|
| clean | missed by basic_pitch | 317 | 9 | 163 | 139 | 6 |
| clean | lost at guitar_ear_gate | 279 | 0 | 74 | 163 | 42 |
| clean | lost at decoder | 1467 | 0 | 285 | 1076 | 106 |
| clean | lost at final | 3 | 0 | 0 | 2 | 1 |
| mix-m06 | missed by basic_pitch | 1209 | 8 | 357 | 815 | 29 |
| mix-m06 | lost at guitar_ear_gate | 540 | 0 | 171 | 311 | 58 |
| mix-m06 | lost at decoder | 1870 | 0 | 468 | 1222 | 180 |
| mix-m06 | lost at final | 37 | 0 | 2 | 13 | 22 |
| mix-m12 | missed by basic_pitch | 2221 | 5 | 553 | 1557 | 106 |
| mix-m12 | lost at guitar_ear_gate | 774 | 1 | 238 | 468 | 67 |
| mix-m12 | lost at decoder | 1650 | 0 | 411 | 1034 | 205 |
| mix-m12 | lost at final | 65 | 0 | 3 | 16 | 46 |

False positives (estimates with no reference match) per stage:

| Set | Stage | n_est | TP | FP | FP share of estimates |
|---|---|---|---|---|---|
| clean | basic_pitch | 34568 | 8398 | 26170 | 0.757 |
| clean | guitar_ear_gate | 20125 | 8119 | 12006 | 0.597 |
| clean | decoder | 11134 | 6652 | 4482 | 0.403 |
| clean | final | 11096 | 6649 | 4447 | 0.401 |
| mix-m06 | basic_pitch | 63273 | 7506 | 55767 | 0.881 |
| mix-m06 | guitar_ear_gate | 34130 | 6966 | 27164 | 0.796 |
| mix-m06 | decoder | 16406 | 5096 | 11310 | 0.689 |
| mix-m06 | final | 15227 | 5059 | 10168 | 0.668 |
| mix-m12 | basic_pitch | 64070 | 6494 | 57576 | 0.899 |
| mix-m12 | guitar_ear_gate | 34333 | 5720 | 28613 | 0.833 |
| mix-m12 | decoder | 16098 | 4070 | 12028 | 0.747 |
| mix-m12 | final | 14727 | 4005 | 10722 | 0.728 |

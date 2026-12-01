# Stage diagnostics — 2026-12-01-exp01-preserve-onsets-phase2d-hosted (eval-v1)

## Per-stage table (pooled)

| Set | Stage | n_ref | n_est | P | R | F1 | F1 mean | TAB acc | TAB-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | basic_pitch | 8715 | 35938 | 0.234 | 0.964 | 0.376 | 0.386 | — | — |
| clean | guitar_ear_gate | 8715 | 21004 | 0.386 | 0.930 | 0.546 | 0.573 | — | — |
| clean | decoder | 8715 | 11415 | 0.585 | 0.766 | 0.663 | 0.688 | — | — |
| clean | final | 8715 | 11377 | 0.587 | 0.766 | 0.664 | 0.689 | 0.513 | 0.341 |
| clean | solver_only | 8715 | 8715 | — | — | — | — | 0.561 | 0.561 * |
| mix-m06 | basic_pitch | 8715 | 140211 | 0.047 | 0.755 | 0.088 | 0.087 | — | — |
| mix-m06 | guitar_ear_gate | 8715 | 74938 | 0.071 | 0.609 | 0.127 | 0.124 | — | — |
| mix-m06 | decoder | 8715 | 21221 | 0.136 | 0.330 | 0.192 | 0.190 | — | — |
| mix-m06 | final | 8715 | 17940 | 0.144 | 0.297 | 0.194 | 0.192 | 0.481 | 0.093 |
| mix-m12 | basic_pitch | 8715 | 137027 | 0.037 | 0.582 | 0.070 | 0.069 | — | — |
| mix-m12 | guitar_ear_gate | 8715 | 61766 | 0.051 | 0.359 | 0.089 | 0.088 | — | — |
| mix-m12 | decoder | 8715 | 15258 | 0.099 | 0.173 | 0.126 | 0.126 | — | — |
| mix-m12 | final | 8715 | 12570 | 0.107 | 0.154 | 0.126 | 0.126 | 0.459 | 0.058 |

TAB is defined only for `final` and `solver_only` (earlier stages carry no string/fret). `*` solver_only TAB-F1 is derived here (TP = correctly placed notes), not an eval-v1 metric.

## Lowest final F1 (10 per set)

### clean

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_SS1-100-C#_comp | 28.8 | 102 | 0.154 | 0.248 | 0.338 | 0.338 | 0.216 | 0.784 | 0.912 | 0.843 |
| 05_SS2-88-F_comp | 43.6 | 196 | 0.183 | 0.279 | 0.422 | 0.421 | 0.322 | 0.607 | 0.908 | 0.898 |
| 05_SS1-68-E_comp | 42.3 | 143 | 0.206 | 0.317 | 0.424 | 0.431 | 0.330 | 0.622 | 0.978 | 1.000 |
| 05_SS3-98-C_comp | 39.2 | 199 | 0.219 | 0.326 | 0.526 | 0.531 | 0.427 | 0.704 | 0.957 | 1.000 |
| 05_Funk1-114-Ab_comp | 25.3 | 181 | 0.438 | 0.628 | 0.551 | 0.552 | 0.522 | 0.586 | 0.915 | 0.961 |
| 05_SS3-84-Bb_comp | 45.7 | 211 | 0.256 | 0.383 | 0.551 | 0.553 | 0.454 | 0.706 | 0.812 | 0.848 |
| 05_Jazz1-130-D_solo | 22.1 | 58 | 0.256 | 0.444 | 0.565 | 0.565 | 0.413 | 0.897 | 0.269 | 0.345 |
| 05_Rock2-85-F_comp | 45.2 | 325 | 0.442 | 0.581 | 0.564 | 0.568 | 0.504 | 0.652 | 0.552 | 0.582 |
| 05_Rock2-142-D_comp | 27.0 | 460 | 0.646 | 0.770 | 0.578 | 0.579 | 0.806 | 0.452 | 0.260 | 0.402 |
| 05_BN1-147-Gb_comp | 19.6 | 96 | 0.311 | 0.466 | 0.610 | 0.610 | 0.452 | 0.938 | 0.533 | 0.667 |

### mix-m06

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_BN3-154-E_comp__m06 | 24.9 | 185 | 0.082 | 0.107 | 0.082 | 0.086 | 0.086 | 0.086 | 0.562 | 0.286 |
| 05_Jazz2-187-F#_comp__m06 | 20.5 | 247 | 0.097 | 0.101 | 0.151 | 0.087 | 0.153 | 0.061 | 0.067 | 0.530 |
| 05_BN2-166-Ab_solo__m06 | 23.1 | 67 | 0.046 | 0.069 | 0.099 | 0.099 | 0.084 | 0.119 | 0.625 | 0.388 |
| 05_Rock1-130-A_comp__m06 | 22.1 | 312 | 0.131 | 0.129 | 0.118 | 0.102 | 0.113 | 0.093 | 0.483 | 0.205 |
| 05_BN1-147-Gb_solo__m06 | 19.6 | 27 | 0.028 | 0.048 | 0.101 | 0.118 | 0.067 | 0.481 | 0.231 | 0.037 |
| 05_Jazz1-200-B_comp__m06 | 14.4 | 175 | 0.124 | 0.136 | 0.115 | 0.119 | 0.155 | 0.097 | 0.235 | 0.217 |
| 05_BN1-129-Eb_solo__m06 | 22.3 | 44 | 0.041 | 0.082 | 0.127 | 0.127 | 0.078 | 0.341 | 0.267 | 0.273 |
| 05_Funk1-114-Ab_solo__m06 | 25.3 | 60 | 0.042 | 0.073 | 0.123 | 0.127 | 0.074 | 0.450 | 0.259 | 0.783 |
| 05_Rock2-142-D_comp__m06 | 27.0 | 460 | 0.176 | 0.190 | 0.148 | 0.142 | 0.187 | 0.115 | 0.245 | 0.402 |
| 05_Funk3-112-C#_solo__m06 | 34.3 | 70 | 0.055 | 0.093 | 0.136 | 0.144 | 0.085 | 0.486 | 0.588 | 0.371 |

### mix-m12

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_Jazz2-187-F#_comp__m12 | 20.5 | 247 | 0.050 | 0.047 | 0.050 | 0.035 | 0.064 | 0.024 | 0.167 | 0.530 |
| 05_BN3-154-E_comp__m12 | 24.9 | 185 | 0.057 | 0.049 | 0.037 | 0.037 | 0.058 | 0.027 | 0.800 | 0.286 |
| 05_BN1-147-Gb_solo__m12 | 19.6 | 27 | 0.018 | 0.032 | 0.060 | 0.043 | 0.025 | 0.148 | 0.250 | 0.037 |
| 05_Rock1-130-A_comp__m12 | 22.1 | 312 | 0.048 | 0.039 | 0.039 | 0.043 | 0.081 | 0.029 | 0.444 | 0.205 |
| 05_BN2-166-Ab_solo__m12 | 23.1 | 67 | 0.033 | 0.051 | 0.043 | 0.043 | 0.042 | 0.045 | 0.333 | 0.388 |
| 05_Rock2-142-D_comp__m12 | 27.0 | 460 | 0.123 | 0.118 | 0.059 | 0.054 | 0.087 | 0.039 | 0.444 | 0.402 |
| 05_Funk1-97-C_solo__m12 | 29.7 | 58 | 0.034 | 0.039 | 0.066 | 0.070 | 0.053 | 0.103 | 0.500 | 0.362 |
| 05_Jazz3-150-C_comp__m12 | 25.6 | 227 | 0.099 | 0.111 | 0.071 | 0.071 | 0.109 | 0.053 | 0.167 | 0.511 |
| 05_Jazz1-200-B_comp__m12 | 14.4 | 175 | 0.105 | 0.105 | 0.076 | 0.077 | 0.069 | 0.086 | 0.133 | 0.217 |
| 05_SS3-98-C_comp__m12 | 39.2 | 199 | 0.068 | 0.079 | 0.083 | 0.079 | 0.077 | 0.080 | 0.688 | 1.000 |

## Where notes are lost

Reference notes, followed stage by stage (onset 50 ms, pitch 50 cents). `lost at X` = matched at the previous stage, unmatched at X; `regained` = the reverse. Percentages are of n_ref.

| Set | clips | n_ref | missed by basic_pitch | matched at basic_pitch | lost at guitar_ear_gate | lost at decoder | lost at final | regained | matched at final |
|---|---|---|---|---|---|---|---|---|---|
| clean | 60 | 8715 | 311 (3.6%) | 8404 (96.4%) | 298 (3.4%) | 1428 (16.4%) | 3 (0.0%) | 0 (0.0%) | 6675 (76.6%) |
| mix-m06 | 60 | 8715 | 2131 (24.5%) | 6584 (75.5%) | 1276 (14.6%) | 2430 (27.9%) | 292 (3.4%) | 0 (0.0%) | 2586 (29.7%) |
| mix-m12 | 60 | 8715 | 3643 (41.8%) | 5072 (58.2%) | 1940 (22.3%) | 1625 (18.6%) | 166 (1.9%) | 0 (0.0%) | 1341 (15.4%) |

Cause of each miss/loss: `merged` = a same-pitch estimate within 50 ms is matched to another reference note; `onset_moved` = same pitch 50–200 ms away; `pitch_changed` = another pitch within 50 ms; `removed` = nothing nearby.

| Set | Where | count | merged | onset_moved | pitch_changed | removed |
|---|---|---|---|---|---|---|
| clean | missed by basic_pitch | 311 | 10 | 160 | 135 | 6 |
| clean | lost at guitar_ear_gate | 298 | 0 | 82 | 171 | 45 |
| clean | lost at decoder | 1428 | 0 | 295 | 1044 | 89 |
| clean | lost at final | 3 | 0 | 0 | 2 | 1 |
| mix-m06 | missed by basic_pitch | 2131 | 10 | 611 | 1505 | 5 |
| mix-m06 | lost at guitar_ear_gate | 1276 | 0 | 317 | 785 | 174 |
| mix-m06 | lost at decoder | 2430 | 0 | 511 | 1264 | 655 |
| mix-m06 | lost at final | 292 | 0 | 14 | 61 | 217 |
| mix-m12 | missed by basic_pitch | 3643 | 6 | 689 | 2940 | 8 |
| mix-m12 | lost at guitar_ear_gate | 1940 | 1 | 329 | 1140 | 470 |
| mix-m12 | lost at decoder | 1625 | 0 | 284 | 779 | 562 |
| mix-m12 | lost at final | 166 | 0 | 4 | 30 | 132 |

False positives (estimates with no reference match) per stage:

| Set | Stage | n_est | TP | FP | FP share of estimates |
|---|---|---|---|---|---|
| clean | basic_pitch | 35938 | 8404 | 27534 | 0.766 |
| clean | guitar_ear_gate | 21004 | 8106 | 12898 | 0.614 |
| clean | decoder | 11415 | 6678 | 4737 | 0.415 |
| clean | final | 11377 | 6675 | 4702 | 0.413 |
| mix-m06 | basic_pitch | 140211 | 6584 | 133627 | 0.953 |
| mix-m06 | guitar_ear_gate | 74938 | 5308 | 69630 | 0.929 |
| mix-m06 | decoder | 21221 | 2878 | 18343 | 0.864 |
| mix-m06 | final | 17940 | 2586 | 15354 | 0.856 |
| mix-m12 | basic_pitch | 137027 | 5072 | 131955 | 0.963 |
| mix-m12 | guitar_ear_gate | 61766 | 3132 | 58634 | 0.949 |
| mix-m12 | decoder | 15258 | 1507 | 13751 | 0.901 |
| mix-m12 | final | 12570 | 1341 | 11229 | 0.893 |

# Stage diagnostics — 2026-12-01-s401-phrase-solver-phase2d-hosted (eval-v1)

## Per-stage table (pooled)

| Set | Stage | n_ref | n_est | P | R | F1 | F1 mean | TAB acc | TAB-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | basic_pitch | 8715 | 35938 | 0.234 | 0.964 | 0.376 | 0.386 | — | — |
| clean | guitar_ear_gate | 8715 | 21004 | 0.386 | 0.930 | 0.546 | 0.573 | — | — |
| clean | decoder | 8715 | 11415 | 0.433 | 0.566 | 0.491 | 0.555 | — | — |
| clean | final | 8715 | 11357 | 0.435 | 0.566 | 0.492 | 0.556 | 0.536 | 0.264 |
| clean | solver_only | 8715 | 8715 | — | — | — | — | 0.642 | 0.642 * |
| mix-m06 | basic_pitch | 8715 | 140211 | 0.047 | 0.755 | 0.088 | 0.087 | — | — |
| mix-m06 | guitar_ear_gate | 8715 | 74938 | 0.071 | 0.609 | 0.127 | 0.124 | — | — |
| mix-m06 | decoder | 8715 | 21221 | 0.095 | 0.231 | 0.134 | 0.124 | — | — |
| mix-m06 | final | 8715 | 18919 | 0.104 | 0.225 | 0.142 | 0.131 | 0.492 | 0.070 |
| mix-m12 | basic_pitch | 8715 | 137027 | 0.037 | 0.582 | 0.070 | 0.069 | — | — |
| mix-m12 | guitar_ear_gate | 8715 | 61766 | 0.051 | 0.359 | 0.089 | 0.088 | — | — |
| mix-m12 | decoder | 8715 | 15258 | 0.058 | 0.102 | 0.074 | 0.069 | — | — |
| mix-m12 | final | 8715 | 13317 | 0.064 | 0.098 | 0.077 | 0.072 | 0.463 | 0.036 |

TAB is defined only for `final` and `solver_only` (earlier stages carry no string/fret). `*` solver_only TAB-F1 is derived here (TP = correctly placed notes), not an eval-v1 metric.

## Lowest final F1 (10 per set)

### clean

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_Jazz1-200-B_comp | 14.4 | 175 | 0.437 | 0.601 | 0.157 | 0.157 | 0.166 | 0.149 | 0.308 | 0.863 |
| 05_SS2-88-F_comp | 43.6 | 196 | 0.183 | 0.279 | 0.172 | 0.174 | 0.133 | 0.250 | 0.918 | 1.000 |
| 05_SS3-84-Bb_comp | 45.7 | 211 | 0.256 | 0.383 | 0.174 | 0.175 | 0.144 | 0.223 | 0.894 | 0.867 |
| 05_SS3-98-C_comp | 39.2 | 199 | 0.219 | 0.326 | 0.222 | 0.224 | 0.180 | 0.296 | 0.831 | 1.000 |
| 05_Rock2-142-D_comp | 27.0 | 460 | 0.646 | 0.770 | 0.242 | 0.243 | 0.339 | 0.189 | 0.287 | 0.654 |
| 05_SS2-107-Ab_comp | 35.9 | 222 | 0.360 | 0.488 | 0.254 | 0.254 | 0.224 | 0.293 | 0.738 | 0.725 |
| 05_Jazz1-130-D_comp | 22.1 | 141 | 0.407 | 0.600 | 0.264 | 0.265 | 0.260 | 0.270 | 0.737 | 0.752 |
| 05_SS1-68-E_comp | 42.3 | 143 | 0.206 | 0.317 | 0.281 | 0.286 | 0.219 | 0.413 | 1.000 | 1.000 |
| 05_BN2-166-Ab_comp | 23.1 | 173 | 0.353 | 0.529 | 0.317 | 0.317 | 0.274 | 0.376 | 0.585 | 0.659 |
| 05_BN2-131-B_comp | 29.3 | 202 | 0.349 | 0.511 | 0.318 | 0.318 | 0.281 | 0.366 | 0.486 | 0.574 |

### mix-m06

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_BN2-166-Ab_solo__m06 | 23.1 | 67 | 0.046 | 0.069 | 0.025 | 0.025 | 0.022 | 0.030 | 0.500 | 0.433 |
| 05_Jazz3-137-Eb_comp__m06 | 28.0 | 235 | 0.135 | 0.159 | 0.035 | 0.036 | 0.039 | 0.034 | 0.500 | 0.991 |
| 05_BN2-131-B_solo__m06 | 29.3 | 69 | 0.060 | 0.092 | 0.038 | 0.042 | 0.030 | 0.072 | 0.200 | 0.174 |
| 05_BN3-119-G_comp__m06 | 32.3 | 180 | 0.124 | 0.194 | 0.043 | 0.045 | 0.041 | 0.050 | 0.889 | 0.606 |
| 05_BN1-147-Gb_comp__m06 | 19.6 | 96 | 0.088 | 0.129 | 0.040 | 0.048 | 0.044 | 0.052 | 0.200 | 0.667 |
| 05_BN3-154-E_comp__m06 | 24.9 | 185 | 0.082 | 0.107 | 0.056 | 0.059 | 0.058 | 0.059 | 0.545 | 0.286 |
| 05_Jazz1-200-B_comp__m06 | 14.4 | 175 | 0.124 | 0.136 | 0.075 | 0.061 | 0.090 | 0.046 | 0.125 | 0.863 |
| 05_SS3-84-Bb_comp__m06 | 45.7 | 211 | 0.085 | 0.122 | 0.072 | 0.066 | 0.058 | 0.076 | 0.750 | 0.867 |
| 05_SS3-98-C_comp__m06 | 39.2 | 199 | 0.081 | 0.123 | 0.070 | 0.068 | 0.056 | 0.085 | 0.647 | 1.000 |
| 05_Funk3-98-A_solo__m06 | 39.2 | 65 | 0.051 | 0.082 | 0.067 | 0.072 | 0.046 | 0.169 | 0.455 | 0.400 |

### mix-m12

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_Funk1-97-C_solo__m12 | 29.7 | 58 | 0.034 | 0.039 | 0.006 | 0.007 | 0.005 | 0.017 | 0.000 | 0.345 |
| 05_Rock1-130-A_comp__m12 | 22.1 | 312 | 0.048 | 0.039 | 0.013 | 0.014 | 0.024 | 0.010 | 0.333 | 0.205 |
| 05_BN3-154-E_comp__m12 | 24.9 | 185 | 0.057 | 0.049 | 0.015 | 0.015 | 0.024 | 0.011 | 0.500 | 0.286 |
| 05_BN2-166-Ab_solo__m12 | 23.1 | 67 | 0.033 | 0.051 | 0.014 | 0.015 | 0.015 | 0.015 | 1.000 | 0.433 |
| 05_Rock2-142-D_comp__m12 | 27.0 | 460 | 0.123 | 0.118 | 0.021 | 0.018 | 0.030 | 0.013 | 0.667 | 0.654 |
| 05_BN2-131-B_solo__m12 | 29.3 | 69 | 0.047 | 0.064 | 0.034 | 0.020 | 0.015 | 0.029 | 0.500 | 0.174 |
| 05_SS3-84-Bb_comp__m12 | 45.7 | 211 | 0.083 | 0.102 | 0.026 | 0.023 | 0.021 | 0.024 | 0.400 | 0.867 |
| 05_Funk2-108-Eb_solo__m12 | 35.5 | 61 | 0.043 | 0.070 | 0.034 | 0.029 | 0.019 | 0.066 | 0.500 | 0.607 |
| 05_Jazz3-137-Eb_comp__m12 | 28.0 | 235 | 0.098 | 0.107 | 0.029 | 0.030 | 0.036 | 0.026 | 0.667 | 0.991 |
| 05_BN2-131-B_comp__m12 | 29.3 | 202 | 0.065 | 0.079 | 0.031 | 0.032 | 0.046 | 0.025 | 0.200 | 0.574 |

## Where notes are lost

Reference notes, followed stage by stage (onset 50 ms, pitch 50 cents). `lost at X` = matched at the previous stage, unmatched at X; `regained` = the reverse. Percentages are of n_ref.

| Set | clips | n_ref | missed by basic_pitch | matched at basic_pitch | lost at guitar_ear_gate | lost at decoder | lost at final | regained | matched at final |
|---|---|---|---|---|---|---|---|---|---|
| clean | 60 | 8715 | 311 (3.6%) | 8404 (96.4%) | 298 (3.4%) | 3207 (36.8%) | 0 (0.0%) | 38 (0.4%) | 4937 (56.6%) |
| mix-m06 | 60 | 8715 | 2131 (24.5%) | 6584 (75.5%) | 1276 (14.6%) | 3347 (38.4%) | 47 (0.5%) | 50 (0.6%) | 1964 (22.5%) |
| mix-m12 | 60 | 8715 | 3643 (41.8%) | 5072 (58.2%) | 1940 (22.3%) | 2295 (26.3%) | 32 (0.4%) | 48 (0.6%) | 853 (9.8%) |

Cause of each miss/loss: `merged` = a same-pitch estimate within 50 ms is matched to another reference note; `onset_moved` = same pitch 50–200 ms away; `pitch_changed` = another pitch within 50 ms; `removed` = nothing nearby.

| Set | Where | count | merged | onset_moved | pitch_changed | removed |
|---|---|---|---|---|---|---|
| clean | missed by basic_pitch | 311 | 10 | 160 | 135 | 6 |
| clean | lost at guitar_ear_gate | 298 | 0 | 82 | 171 | 45 |
| clean | lost at decoder | 3207 | 0 | 2138 | 642 | 427 |
| clean | lost at final | 0 | 0 | 0 | 0 | 0 |
| mix-m06 | missed by basic_pitch | 2131 | 10 | 611 | 1505 | 5 |
| mix-m06 | lost at guitar_ear_gate | 1276 | 0 | 317 | 785 | 174 |
| mix-m06 | lost at decoder | 3347 | 3 | 1387 | 653 | 1304 |
| mix-m06 | lost at final | 47 | 0 | 6 | 41 | 0 |
| mix-m12 | missed by basic_pitch | 3643 | 6 | 689 | 2940 | 8 |
| mix-m12 | lost at guitar_ear_gate | 1940 | 1 | 329 | 1140 | 470 |
| mix-m12 | lost at decoder | 2295 | 0 | 908 | 394 | 993 |
| mix-m12 | lost at final | 32 | 0 | 0 | 32 | 0 |

False positives (estimates with no reference match) per stage:

| Set | Stage | n_est | TP | FP | FP share of estimates |
|---|---|---|---|---|---|
| clean | basic_pitch | 35938 | 8404 | 27534 | 0.766 |
| clean | guitar_ear_gate | 21004 | 8106 | 12898 | 0.614 |
| clean | decoder | 11415 | 4937 | 6478 | 0.567 |
| clean | final | 11357 | 4937 | 6420 | 0.565 |
| mix-m06 | basic_pitch | 140211 | 6584 | 133627 | 0.953 |
| mix-m06 | guitar_ear_gate | 74938 | 5308 | 69630 | 0.929 |
| mix-m06 | decoder | 21221 | 2011 | 19210 | 0.905 |
| mix-m06 | final | 18919 | 1964 | 16955 | 0.896 |
| mix-m12 | basic_pitch | 137027 | 5072 | 131955 | 0.963 |
| mix-m12 | guitar_ear_gate | 61766 | 3132 | 58634 | 0.949 |
| mix-m12 | decoder | 15258 | 885 | 14373 | 0.942 |
| mix-m12 | final | 13317 | 853 | 12464 | 0.936 |

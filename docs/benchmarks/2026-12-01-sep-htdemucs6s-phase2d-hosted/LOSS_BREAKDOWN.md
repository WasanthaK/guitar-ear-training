# Stage diagnostics — 2026-12-01-sep-htdemucs6s-phase2d-hosted (eval-v1)

## Per-stage table (pooled)

| Set | Stage | n_ref | n_est | P | R | F1 | F1 mean | TAB acc | TAB-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | basic_pitch | 8715 | 34568 | 0.243 | 0.964 | 0.388 | 0.398 | — | — |
| clean | guitar_ear_gate | 8715 | 20126 | 0.403 | 0.932 | 0.563 | 0.589 | — | — |
| clean | decoder | 8715 | 11135 | 0.445 | 0.568 | 0.499 | 0.563 | — | — |
| clean | final | 8715 | 11097 | 0.446 | 0.568 | 0.500 | 0.564 | 0.504 | 0.252 |
| clean | solver_only | 8715 | 8715 | — | — | — | — | 0.561 | 0.561 * |
| mix-m06 | basic_pitch | 8715 | 63273 | 0.119 | 0.861 | 0.209 | 0.218 | — | — |
| mix-m06 | guitar_ear_gate | 8715 | 34121 | 0.204 | 0.799 | 0.325 | 0.341 | — | — |
| mix-m06 | decoder | 8715 | 16405 | 0.256 | 0.481 | 0.334 | 0.353 | — | — |
| mix-m06 | final | 8715 | 15226 | 0.274 | 0.478 | 0.348 | 0.364 | 0.513 | 0.179 |
| mix-m12 | basic_pitch | 8715 | 64069 | 0.101 | 0.745 | 0.178 | 0.190 | — | — |
| mix-m12 | guitar_ear_gate | 8715 | 34334 | 0.167 | 0.656 | 0.266 | 0.285 | — | — |
| mix-m12 | decoder | 8715 | 16107 | 0.213 | 0.394 | 0.276 | 0.294 | — | — |
| mix-m12 | final | 8715 | 14733 | 0.229 | 0.388 | 0.288 | 0.299 | 0.483 | 0.139 |

TAB is defined only for `final` and `solver_only` (earlier stages carry no string/fret). `*` solver_only TAB-F1 is derived here (TP = correctly placed notes), not an eval-v1 metric.

## Lowest final F1 (10 per set)

### clean

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_SS2-88-F_comp | 43.6 | 196 | 0.190 | 0.287 | 0.171 | 0.172 | 0.133 | 0.245 | 0.875 | 0.898 |
| 05_Jazz1-200-B_comp | 14.4 | 175 | 0.446 | 0.609 | 0.172 | 0.172 | 0.179 | 0.166 | 0.379 | 0.217 |
| 05_SS3-84-Bb_comp | 45.7 | 211 | 0.262 | 0.391 | 0.177 | 0.178 | 0.150 | 0.218 | 0.870 | 0.848 |
| 05_SS3-98-C_comp | 39.2 | 199 | 0.230 | 0.345 | 0.219 | 0.220 | 0.177 | 0.291 | 0.862 | 1.000 |
| 05_Rock2-142-D_comp | 27.0 | 460 | 0.645 | 0.769 | 0.242 | 0.243 | 0.345 | 0.187 | 0.256 | 0.402 |
| 05_SS2-107-Ab_comp | 35.9 | 222 | 0.360 | 0.511 | 0.260 | 0.261 | 0.239 | 0.288 | 0.734 | 0.694 |
| 05_Jazz1-130-D_comp | 22.1 | 141 | 0.412 | 0.621 | 0.269 | 0.270 | 0.264 | 0.277 | 0.410 | 0.560 |
| 05_SS1-68-E_comp | 42.3 | 143 | 0.208 | 0.330 | 0.291 | 0.298 | 0.229 | 0.427 | 0.984 | 1.000 |
| 05_BN2-131-B_comp | 29.3 | 202 | 0.383 | 0.585 | 0.311 | 0.311 | 0.288 | 0.337 | 0.353 | 0.361 |
| 05_BN2-166-Ab_comp | 23.1 | 173 | 0.383 | 0.569 | 0.319 | 0.319 | 0.281 | 0.370 | 0.672 | 0.734 |

### mix-m06

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_Jazz1-200-B_comp__m06 | 14.4 | 175 | 0.291 | 0.407 | 0.123 | 0.127 | 0.153 | 0.109 | 0.526 | 0.217 |
| 05_BN1-147-Gb_solo__m06 | 19.6 | 27 | 0.048 | 0.086 | 0.119 | 0.137 | 0.080 | 0.481 | 0.154 | 0.037 |
| 05_SS3-84-Bb_comp__m06 | 45.7 | 211 | 0.183 | 0.308 | 0.164 | 0.166 | 0.138 | 0.209 | 0.727 | 0.848 |
| 05_Rock2-142-D_comp__m06 | 27.0 | 460 | 0.454 | 0.558 | 0.170 | 0.170 | 0.273 | 0.124 | 0.263 | 0.402 |
| 05_SS2-107-Ab_comp__m06 | 35.9 | 222 | 0.184 | 0.262 | 0.176 | 0.173 | 0.156 | 0.194 | 0.605 | 0.694 |
| 05_BN3-119-G_solo__m06 | 32.3 | 62 | 0.055 | 0.084 | 0.125 | 0.206 | 0.131 | 0.484 | 0.167 | 0.081 |
| 05_SS1-68-E_comp__m06 | 42.3 | 143 | 0.142 | 0.232 | 0.202 | 0.206 | 0.138 | 0.406 | 0.793 | 1.000 |
| 05_BN2-131-B_comp__m06 | 29.3 | 202 | 0.251 | 0.381 | 0.229 | 0.226 | 0.202 | 0.257 | 0.327 | 0.361 |
| 05_BN1-129-Eb_solo__m06 | 22.3 | 44 | 0.103 | 0.177 | 0.227 | 0.227 | 0.141 | 0.591 | 0.385 | 0.273 |
| 05_Funk1-97-C_solo__m06 | 29.7 | 58 | 0.066 | 0.110 | 0.179 | 0.230 | 0.149 | 0.500 | 0.241 | 0.362 |

### mix-m12

| Clip | s | n_ref | F1 basic_pitch | F1 gate | F1 decoder | F1 final | P final | R final | TAB acc | solver TAB |
|---|---|---|---|---|---|---|---|---|---|---|
| 05_Jazz2-187-F#_comp__m12 | 20.5 | 247 | 0.098 | 0.089 | 0.106 | 0.082 | 0.183 | 0.053 | 0.538 | 0.530 |
| 05_BN1-147-Gb_solo__m12 | 19.6 | 27 | 0.032 | 0.050 | 0.084 | 0.084 | 0.048 | 0.333 | 0.000 | 0.037 |
| 05_SS2-107-Ab_comp__m12 | 35.9 | 222 | 0.163 | 0.191 | 0.125 | 0.128 | 0.136 | 0.122 | 0.593 | 0.694 |
| 05_BN3-119-G_solo__m12 | 32.3 | 62 | 0.038 | 0.059 | 0.096 | 0.129 | 0.084 | 0.274 | 0.059 | 0.081 |
| 05_Jazz1-200-B_comp__m12 | 14.4 | 175 | 0.262 | 0.319 | 0.127 | 0.130 | 0.152 | 0.114 | 0.350 | 0.217 |
| 05_Funk1-97-C_solo__m12 | 29.7 | 58 | 0.049 | 0.073 | 0.102 | 0.145 | 0.091 | 0.362 | 0.524 | 0.362 |
| 05_SS3-84-Bb_comp__m12 | 45.7 | 211 | 0.180 | 0.282 | 0.146 | 0.148 | 0.121 | 0.190 | 0.700 | 0.848 |
| 05_BN3-154-E_comp__m12 | 24.9 | 185 | 0.183 | 0.255 | 0.148 | 0.151 | 0.157 | 0.146 | 0.370 | 0.286 |
| 05_Rock2-142-D_comp__m12 | 27.0 | 460 | 0.365 | 0.430 | 0.153 | 0.153 | 0.236 | 0.113 | 0.250 | 0.402 |
| 05_SS1-68-E_solo__m12 | 42.3 | 78 | 0.051 | 0.076 | 0.119 | 0.168 | 0.106 | 0.410 | 0.062 | 0.333 |

## Where notes are lost

Reference notes, followed stage by stage (onset 50 ms, pitch 50 cents). `lost at X` = matched at the previous stage, unmatched at X; `regained` = the reverse. Percentages are of n_ref.

| Set | clips | n_ref | missed by basic_pitch | matched at basic_pitch | lost at guitar_ear_gate | lost at decoder | lost at final | regained | matched at final |
|---|---|---|---|---|---|---|---|---|---|
| clean | 60 | 8715 | 317 (3.6%) | 8398 (96.4%) | 279 (3.2%) | 3206 (36.8%) | 1 (0.0%) | 38 (0.4%) | 4950 (56.8%) |
| mix-m06 | 60 | 8715 | 1209 (13.9%) | 7506 (86.1%) | 540 (6.2%) | 2807 (32.2%) | 26 (0.3%) | 35 (0.4%) | 4168 (47.8%) |
| mix-m12 | 60 | 8715 | 2220 (25.5%) | 6495 (74.5%) | 775 (8.9%) | 2349 (27.0%) | 52 (0.6%) | 60 (0.7%) | 3379 (38.8%) |

Cause of each miss/loss: `merged` = a same-pitch estimate within 50 ms is matched to another reference note; `onset_moved` = same pitch 50–200 ms away; `pitch_changed` = another pitch within 50 ms; `removed` = nothing nearby.

| Set | Where | count | merged | onset_moved | pitch_changed | removed |
|---|---|---|---|---|---|---|
| clean | missed by basic_pitch | 317 | 9 | 163 | 139 | 6 |
| clean | lost at guitar_ear_gate | 279 | 0 | 74 | 163 | 42 |
| clean | lost at decoder | 3206 | 1 | 2087 | 674 | 444 |
| clean | lost at final | 1 | 0 | 0 | 1 | 0 |
| mix-m06 | missed by basic_pitch | 1209 | 8 | 357 | 815 | 29 |
| mix-m06 | lost at guitar_ear_gate | 540 | 0 | 171 | 311 | 58 |
| mix-m06 | lost at decoder | 2807 | 1 | 1434 | 885 | 487 |
| mix-m06 | lost at final | 26 | 0 | 2 | 11 | 13 |
| mix-m12 | missed by basic_pitch | 2220 | 5 | 552 | 1557 | 106 |
| mix-m12 | lost at guitar_ear_gate | 775 | 1 | 239 | 468 | 67 |
| mix-m12 | lost at decoder | 2349 | 1 | 1126 | 805 | 417 |
| mix-m12 | lost at final | 52 | 0 | 4 | 16 | 32 |

False positives (estimates with no reference match) per stage:

| Set | Stage | n_est | TP | FP | FP share of estimates |
|---|---|---|---|---|---|
| clean | basic_pitch | 34568 | 8398 | 26170 | 0.757 |
| clean | guitar_ear_gate | 20126 | 8119 | 12007 | 0.597 |
| clean | decoder | 11135 | 4951 | 6184 | 0.555 |
| clean | final | 11097 | 4950 | 6147 | 0.554 |
| mix-m06 | basic_pitch | 63273 | 7506 | 55767 | 0.881 |
| mix-m06 | guitar_ear_gate | 34121 | 6966 | 27155 | 0.796 |
| mix-m06 | decoder | 16405 | 4194 | 12211 | 0.744 |
| mix-m06 | final | 15226 | 4168 | 11058 | 0.726 |
| mix-m12 | basic_pitch | 64069 | 6495 | 57574 | 0.899 |
| mix-m12 | guitar_ear_gate | 34334 | 5720 | 28614 | 0.833 |
| mix-m12 | decoder | 16107 | 3431 | 12676 | 0.787 |
| mix-m12 | final | 14733 | 3379 | 11354 | 0.771 |

# Comparison with the committed baseline

Baseline results.json not available: docs/benchmarks/2026-12-01-baseline-phase2d-hosted/results.json (it lives in the baseline run artifact), so no paired bootstrap (8.4); side by side with the committed SUMMARY.md instead.

## Side by side with 2026-12-01-baseline-phase2d-hosted (committed SUMMARY.md, pooled; baseline rounded to 3 decimals)

New: 2026-12-01-sep-htdemucs6s-phase2d-hosted · valid: True · matcher: mir_eval

| Set | Stage | F1 base | F1 new | dF1 | P base | P new | dP | R base | R new | dR | TAB acc base | TAB acc new |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | basic_pitch | 0.376 | 0.388 | +0.012 | 0.234 | 0.243 | +0.009 | 0.964 | 0.964 | -0.000 | — | — |
| clean | guitar_ear_gate | 0.546 | 0.563 | +0.017 | 0.386 | 0.403 | +0.017 | 0.930 | 0.932 | +0.002 | — | — |
| clean | decoder | 0.491 | 0.499 | +0.008 | 0.433 | 0.445 | +0.012 | 0.566 | 0.568 | +0.002 | — | — |
| clean | final | 0.491 | 0.500 | +0.009 | 0.434 | 0.446 | +0.012 | 0.566 | 0.568 | +0.002 | 0.500 | 0.504 |
| clean | solver_only | — | — | — | — | — | — | — | — | — | 0.561 | 0.561 |
| mix-m06 | basic_pitch | 0.088 | 0.209 | +0.121 | 0.047 | 0.119 | +0.072 | 0.755 | 0.861 | +0.106 | — | — |
| mix-m06 | guitar_ear_gate | 0.127 | 0.325 | +0.198 | 0.071 | 0.204 | +0.133 | 0.609 | 0.799 | +0.190 | — | — |
| mix-m06 | decoder | 0.134 | 0.334 | +0.200 | 0.095 | 0.256 | +0.161 | 0.231 | 0.481 | +0.250 | — | — |
| mix-m06 | final | 0.136 | 0.348 | +0.212 | 0.101 | 0.274 | +0.173 | 0.209 | 0.478 | +0.269 | 0.490 | 0.513 |
| mix-m12 | basic_pitch | 0.070 | 0.178 | +0.108 | 0.037 | 0.101 | +0.064 | 0.582 | 0.745 | +0.163 | — | — |
| mix-m12 | guitar_ear_gate | 0.089 | 0.266 | +0.177 | 0.051 | 0.167 | +0.116 | 0.359 | 0.656 | +0.297 | — | — |
| mix-m12 | decoder | 0.074 | 0.276 | +0.202 | 0.058 | 0.213 | +0.155 | 0.102 | 0.394 | +0.292 | — | — |
| mix-m12 | final | 0.074 | 0.288 | +0.214 | 0.062 | 0.229 | +0.167 | 0.090 | 0.388 | +0.298 | 0.437 | 0.483 |

### Preconditions

- [x] valid: true (no invalid clips, 4.5)
- [x] scored with mir_eval (8.3.7)
- [x] sets clean, mix-m06, mix-m12 all present
- [ ] set_manifest_sha256 equals the baseline per set (8.3.1)
- [x] scorer_sha256 equals the baseline (8.3.2)
- [x] product_commit equals the baseline (only separation differs, 8.3.6)

### Decision rule (SEPARATION_OPTIONS.md 7 step 9, proposed; pooled final metrics)

- [x] mix-m06 final F1 0.348 >= 0.30
- [ ] mix-m06 final precision 0.274 >= 0.30
- [x] clean final F1 drop -0.009 (baseline 0.491 - new 0.500) <= 0.03

DECISION RULE: NOT DECIDABLE (a precondition above fails; the rule lines are informational only)

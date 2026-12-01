# Separation (htdemucs_6s) + EXP-01 decoder fix

Research only: the Demucs weights are not shippable (SEPARATION_OPTIONS.md §8). 180 clips, 0 invalid.

Final stage, pooled:

| Set | EXP-01 alone (F1 / P / R) | Separation alone (F1 / P / R) | **Both (F1 / P / R)** | TAB acc (both) |
|---|---|---|---|---|
| Clean | 0.664 / 0.587 / 0.766 | 0.500 / 0.446 / 0.568 | **0.671 / 0.599 / 0.763** | 0.519 |
| Mix −6 dB | 0.194 / 0.144 / 0.297 | 0.348 / 0.274 / 0.478 | **0.423 / 0.332 / 0.580** | 0.521 |
| Mix −12 dB | 0.126 / 0.107 / 0.154 | 0.288 / 0.229 / 0.388 | **0.342 / 0.272 / 0.460** | 0.486 |

Decision rule (SEPARATION_OPTIONS §7.9), applied to the combination against EXP-01 alone:
- mix −6 dB final F1 0.423 ≥ 0.30: **pass**
- mix −6 dB final precision 0.332 ≥ 0.30: **pass**
- clean F1 drop (0.664 → 0.671): **no drop, pass**

**Conclusion:** a guitar-separation front end is worth pursuing. Together with the decoder fix, band-mix F1 is about 3× the original baseline (0.136 → 0.423 at −6 dB; 0.074 → 0.342 at −12 dB). The shippable route is our own CC BY-trained separator (SEPARATION_OPTIONS §6), with this run as the upper-bound target.

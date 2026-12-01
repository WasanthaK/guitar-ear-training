# Phrase solver + EXP-01 decoder fix

180 clips, 0 invalid. Final stage, pooled.

| Set | EXP-01 alone: F1 / TAB acc / playable | **Phrase solver + EXP-01: F1 / TAB acc / playable** |
|---|---|---|
| Clean | 0.664 / 0.513 / 0.983 | **0.665 / 0.564 / 0.990** |
| Mix −6 dB | 0.194 / 0.481 / 0.882 | **0.202 / 0.496 / 0.953** |
| Mix −12 dB | 0.126 / 0.459 / 0.880 | **0.130 / 0.477 / 0.960** |
| Solver only (true notes) | 0.561 | **0.642** |

- **They combine cleanly:** note F1 keeps the EXP-01 gain, and TAB accuracy and playability add the solver's gain on top.
- **Solo-guitar TAB accuracy is up from the original baseline:** 0.500 → 0.564.

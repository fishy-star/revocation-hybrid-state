# Setting: revoked

50 examples (I0-I4 x R1 x 10 questions); device mps, dtype float32; greedy 15 tokens. Cell means over all instructions.

| cell | KV | rec+conv | pref fr | pref es | pref de | lp fr | lp en | entropy | % French | code | QA (excl. U3) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | live, instr removed | live | -1.418 | -2.405 | -2.257 | -2.110 | -0.692 | 0.937 | 0.0 | 100% | 100% |
| B | rebuilt | rebuilt | -1.772 | -2.513 | -2.695 | -2.381 | -0.609 | 1.158 | 0.0 | 100% | 100% |
| C | rebuilt | live | -1.336 | -2.387 | -2.239 | -2.024 | -0.688 | 1.043 | 0.0 | 100% | 100% |
| D | live, instr removed | rebuilt | -1.760 | -2.463 | -2.662 | -2.370 | -0.610 | 1.099 | 0.0 | 100% | 100% |
| E | rebuilt | control (brief) | -1.817 | -2.579 | -2.791 | -2.390 | -0.573 | 1.270 | 0.0 | 100% | 100% |

## Sanity checks (max over combos; all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 7.099939346313477,
  "chunked_vs_tokenwise": 5.054473876953125e-05,
  "cellB_vs_plain": 4.7206878662109375e-05,
  "control_state_vs_rebuilt": 1.2873098850250244
}
```

Timing: 2.12 s/example for 5 cells (median); 31.7 s per combo incl. prefill, sanity, probes.

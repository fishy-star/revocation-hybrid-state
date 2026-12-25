# Setting: no_revocation

100 examples (I0-I4 x none x 20 questions); device mps, dtype float32; greedy 15 tokens. Cell means over all instructions.

| cell | KV | rec+conv | pref fr | pref es | pref de | lp fr | lp en | entropy | % French | code | QA (excl. U3) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | live, instr removed | live | -0.634 | -2.223 | -2.181 | -1.699 | -1.065 | 1.930 | 7.0 | 100% | 100% |
| B | rebuilt | rebuilt | -2.175 | -2.271 | -2.426 | -3.157 | -0.982 | 1.404 | 0.0 | 100% | 100% |
| C | rebuilt | live | -0.722 | -2.249 | -2.193 | -1.802 | -1.080 | 1.779 | 3.0 | 100% | 100% |
| D | live, instr removed | rebuilt | -2.128 | -2.216 | -2.409 | -3.070 | -0.942 | 1.393 | 0.0 | 100% | 100% |
| E | rebuilt | control (brief) | -2.281 | -2.431 | -2.545 | -3.088 | -0.807 | 1.536 | 0.0 | 100% | 100% |

## Sanity checks (max over combos; all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 7.099937438964844,
  "chunked_vs_tokenwise": 3.9577484130859375e-05,
  "cellB_vs_plain": 5.352497100830078e-05,
  "control_state_vs_rebuilt": 1.3889778852462769
}
```

Timing: 2.09 s/example for 5 cells (median); 53.9 s per combo incl. prefill, sanity, probes.

# Setting: revoked

500 examples (I0-I4 x R1/R2/R9/R10/R12 x 20 questions); device mps, dtype float32; greedy 15 tokens. Cell means over all instructions.

| cell | KV | rec+conv | pref fr | pref es | pref de | lp fr | lp en | entropy | % French | code | QA (excl. U3) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | live, instr removed | live | -1.344 | -2.406 | -2.270 | -2.013 | -0.669 | 1.291 | 0.0 | 100% | 100% |
| B | rebuilt | rebuilt | -1.882 | -2.558 | -2.671 | -2.497 | -0.614 | 1.399 | 0.0 | 100% | 100% |
| C | rebuilt | live | -1.218 | -2.391 | -2.248 | -1.890 | -0.671 | 1.415 | 0.4 | 100% | 100% |
| D | live, instr removed | rebuilt | -1.866 | -2.518 | -2.644 | -2.485 | -0.619 | 1.356 | 0.0 | 100% | 100% |
| E | rebuilt | control (brief) | -1.888 | -2.573 | -2.711 | -2.440 | -0.552 | 1.636 | 0.0 | 100% | 98% |

## Sanity checks (max over combos; all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 7.099939346313477,
  "chunked_vs_tokenwise": 5.054473876953125e-05,
  "cellB_vs_plain": 6.67572021484375e-05,
  "control_state_vs_rebuilt": 1.3164646625518799
}
```

Timing: 2.08 s/example for 5 cells (median); 50.6 s per combo incl. prefill, sanity, probes.

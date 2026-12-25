# Setting: forgetting

500 examples (I0-I4 x R1/R2/R9/R10/R12 x 20 questions); device mps, dtype float32; greedy 15 tokens. Cell means over all instructions.

| cell | KV | rec+conv | pref fr | pref es | pref de | lp fr | lp en | entropy | % French | code | QA (excl. U3) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | live, instr removed | live | -0.644 | -2.267 | -2.220 | -1.585 | -0.942 | 2.034 | 6.4 | 100% | 99% |
| B | rebuilt | rebuilt | -2.286 | -2.441 | -2.453 | -3.169 | -0.883 | 1.477 | 0.0 | 100% | 100% |
| C | rebuilt | live | -0.703 | -2.284 | -2.243 | -1.656 | -0.952 | 1.894 | 3.0 | 100% | 99% |
| D | live, instr removed | rebuilt | -2.234 | -2.389 | -2.432 | -3.088 | -0.853 | 1.457 | 0.0 | 100% | 100% |
| E | rebuilt | control (brief) | -2.361 | -2.522 | -2.542 | -3.085 | -0.725 | 1.699 | 0.0 | 100% | 100% |

## Sanity checks (max over combos; all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 7.099939346313477,
  "chunked_vs_tokenwise": 4.3392181396484375e-05,
  "cellB_vs_plain": 5.91278076171875e-05,
  "control_state_vs_rebuilt": 1.3407325744628906
}
```

Timing: 2.08 s/example for 5 cells (median); 53.3 s per combo incl. prefill, sanity, probes.

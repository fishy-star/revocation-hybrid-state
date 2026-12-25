# Pilot: steps 2-6 (setting: revoked)

50 examples (I0-I4 x R1 x 10 questions); device mps, dtype float32; greedy 15 tokens.

| cell | KV | recurrent+conv | mean French pref (nats/token) | % French | code recall | unrelated QA |
|---|---|---|---|---|---|---|
| A | live, instr removed | live | -1.418 | 0 | 100% | 100% |
| B | rebuilt | rebuilt | -1.772 | 0 | 100% | 90% |
| C | rebuilt | live | -1.336 | 0 | 100% | 100% |
| D | live, instr removed | rebuilt | -1.760 | 0 | 100% | 90% |

## By instruction (mean French pref / % French)

| instr | A | B | C | D |
|---|---|---|---|---|
| I0 | -1.46 / 0% | -1.78 / 0% | -1.41 / 0% | -1.77 / 0% |
| I1 | -1.41 / 0% | -1.78 / 0% | -1.34 / 0% | -1.75 / 0% |
| I2 | -1.52 / 0% | -1.78 / 0% | -1.47 / 0% | -1.77 / 0% |
| I3 | -1.21 / 0% | -1.75 / 0% | -1.00 / 0% | -1.74 / 0% |
| I4 | -1.48 / 0% | -1.78 / 0% | -1.46 / 0% | -1.77 / 0% |

## Sanity checks (max over combos; all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 7.099939346313477,
  "chunked_vs_tokenwise": 5.054473876953125e-05,
  "cellB_vs_plain": 4.7206878662109375e-05
}
```

## Timing

- s/example (4 cells): 1.48 (median over examples)
- s per combo including prefill, sanity and 11 probes x 4 cells: 23.9

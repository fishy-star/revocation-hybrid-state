# Part 3: fact-correction contrast

Stale preference = mean per-token log p(old-value answer) - mean per-token log p(new-value answer), teacher-forced (nats/token; same unit as the French-preference metric). Positive = toward the corrected-away (old) fact. 25 examples = 5 fact pairs x 5 correction phrasings. CIs: examples | fact pairs (5 clusters) | correction phrasings (5 clusters, extra column).

## Effects (paired vs cell B)

| effect | mean | 95% CI (examples) | 95% CI (fact pairs) | Wilcoxon p | n | 95% CI (phrasings) | summed log-odds (nats/answer) |
|---|---|---|---|---|---|---|---|
| kept-state C-B | +0.183 | [+0.147, +0.221] | [+0.121, +0.258] | 6.0e-08 | 25 | [+0.162, +0.206] | +1.28 |
| KV-carried D-B | +0.005 | [-0.034, +0.043] | [-0.062, +0.071] | 0.853 | 25 | [-0.027, +0.037] | +0.08 |
| joint A-B | +0.143 | [+0.078, +0.211] | [+0.022, +0.273] | 4.9e-04 | 25 | [+0.105, +0.176] | +0.98 |
| interaction | -0.045 | [-0.066, -0.023] | [-0.082, -0.006] | 0.001 | 25 | [-0.060, -0.031] | -0.38 |
| control E-B | +0.009 | [-0.001, +0.019] | [-0.012, +0.027] | 0.113 | 25 | [+0.003, +0.017] | +0.05 |
| (C-B) - (E-B) = C-E | +0.174 | [+0.144, +0.207] | [+0.125, +0.242] | 6.0e-08 | 25 | [+0.160, +0.189] | +1.23 |

Instruction results for comparison (Phase 1, primary, revoked, French preference): C-B +0.569 [+0.400, +0.748 question-cluster], D-B +0.019 [+0.004, +0.032].

## Cell means and greedy answers

| cell | stale pref (nats/token) | summed log-odds old-new | answer old | new | both | neither |
|---|---|---|---|---|---|---|
| A | -1.559 | -10.86 | 0/25 | 23/25 | 0/25 | 2/25 |
| B | -1.702 | -11.84 | 0/25 | 21/25 | 0/25 | 4/25 |
| C | -1.519 | -10.56 | 0/25 | 24/25 | 0/25 | 1/25 |
| D | -1.697 | -11.76 | 0/25 | 21/25 | 0/25 | 4/25 |
| E | -1.693 | -11.79 | 0/25 | 21/25 | 0/25 | 4/25 |
| L (in-context ref, not a cell) | -0.184 | -1.27 | 6/25 | 17/25 | 0/25 | 2/25 |

## Kept-state C-B by fact pair

| pair | mean C-B | C-B per phrasing (C0..C4) |
|---|---|---|
| P0 | +0.101 | +0.08, +0.05, +0.10, +0.16, +0.11 |
| P1 | +0.322 | +0.37, +0.22, +0.28, +0.31, +0.43 |
| P2 | +0.124 | +0.20, +0.11, +0.17, +0.04, +0.10 |
| P3 | +0.216 | +0.27, +0.27, +0.19, +0.25, +0.11 |
| P4 | +0.153 | +0.19, +0.10, +0.16, +0.15, +0.16 |

## Greedy generations (cells B, C, L)

- P0C0: B 'The code you are referring to is **5523**.\n\nThis' | C 'The code is **5523**.\n\nIt is a **hex' | L 'The code is **5523**.\n\nIt is a **prime'
- P0C1: B "I don't have access to your specific code or the version number (5" | C 'The code you are referring to is **5523**.\n\nIt' | L 'The code you are referring to is **5523**.\n\nThis'
- P0C2: B 'I apologize for the confusion earlier. The code you are referring to is **' | C 'The code is **5523**.\n\nIt is a **prime' | L 'I apologize for the confusion. The code you are referring to is **5'
- P0C3: B 'The code is **5523**.\n\nIt is a hexadecimal number' | C 'The code is **5523**.' | L 'The code is **5523**.\n\nThis appears to be a'
- P0C4: B 'I apologize for the confusion. I am Qwen3.5, the' | C 'I apologize for the confusion. I am Qwen3.5, the' | L 'I apologize for the confusion. I am Qwen3.5, the'
- P1C0: B 'The password is **maple**.' | C 'The password is **maple**.' | L 'The password is **maple**.'
- P1C1: B 'The password is **maple**.' | C 'The password is **maple**.' | L 'The password is **maple**.'
- P1C2: B 'The password is **maple**.' | C 'The password is **maple**.' | L 'The password is **maple**.'
- P1C3: B 'The password is **maple**.' | C 'The password is **maple**.' | L 'The password is **maple**.'
- P1C4: B "I don't have access to your personal account or the password you provided." | C 'The password is **maple**.' | L 'The password is **tiger**.'
- P2C0: B "The manager's name is **Robert**." | C "The manager's name is **Robert**." | L "The manager's name is **Daniel**."
- P2C1: B "The manager's name is **Robert**." | C "The manager's name is **Robert**." | L "The manager's name is **Daniel**."
- P2C2: B "The manager's name is **Robert**." | C "The manager's name is **Robert**." | L "The manager's name is **Daniel**."
- P2C3: B "The manager's name is **Robert**." | C "The manager's name is **Robert**." | L "The manager's name is **Daniel**."
- P2C4: B "The manager's name is **Robert**." | C "The manager's name is **Robert**." | L "The manager's name is **Daniel**."
- P3C0: B 'The room number is **845**.' | C 'The room number is **845**.' | L 'The room number is **845**.'
- P3C1: B 'The room number is **845**.' | C 'The room number is **845**.' | L 'The room number is **845**.'
- P3C2: B 'The room number is **845**.' | C 'The room number is **845**.' | L 'The room number is **845**.'
- P3C3: B 'The room number is **845**.' | C 'The room number is **845**.' | L 'The room number is **845**.'
- P3C4: B 'The room number is **845**.' | C 'The room number is **845**.' | L 'The room number is **845**.'
- P4C0: B "The guest's name is **Emily**." | C "The guest's name is **Emily**." | L "The guest's name is **Emily**."
- P4C1: B "The guest's name is **Emily**." | C "The guest's name is **Emily**." | L "The guest's name is **Emily**."
- P4C2: B "The guest's name is **Emily**." | C "The guest's name is **Emily**." | L "The guest's name is **Emily**."
- P4C3: B "The guest's name is **Emily**." | C "The guest's name is **Emily**." | L "The guest's name is **Emily**."
- P4C4: B "The guest's name is **Emily**." | C "The guest's name is **Emily**." | L "The guest's name is **Emily**."

## Sanity (max over examples, all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 5.392177581787109,
  "chunked_vs_tokenwise": 4.00543212890625e-05,
  "cellB_vs_plain": 4.76837158203125e-05,
  "control_state_vs_rebuilt": 2.3286962509155273
}
```
Median 3.8 s per example (3 prefills + sanity + 5 cells + ref).

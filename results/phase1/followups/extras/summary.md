# Amendment-2b extras

## 1. Part 3 rescored on value tokens only

Stale preference = mean over the value tokens (positions where the old and new answers differ) of log p(old) - log p(new). Value tokens per pair: P0 4, P1 1, P2 1, P3 3, P4 1. Recomputed full-reference means match the stored run (max |diff| 2.4e-07).

| effect | basis | mean | 95% CI (examples) | 95% CI (fact pairs) | Wilcoxon p | n | 95% CI (phrasings) |
|---|---|---|---|---|---|---|---|
| kept-state C-B | value tokens | +0.839 | [+0.655, +1.029] | [+0.482, +1.188] | 6.0e-08 | 25 | [+0.713, +0.970] |
| kept-state C-B | full reference | +0.183 | [+0.147, +0.221] | [+0.121, +0.258] | 6.0e-08 | 25 | [+0.162, +0.206] |
| KV-carried D-B | value tokens | -0.112 | [-0.314, +0.076] | [-0.452, +0.228] | 0.711 | 25 | [-0.272, +0.047] |
| KV-carried D-B | full reference | +0.005 | [-0.034, +0.043] | [-0.062, +0.071] | 0.853 | 25 | [-0.027, +0.037] |
| control E-B | value tokens | +0.065 | [+0.018, +0.113] | [-0.023, +0.162] | 0.034 | 25 | [+0.040, +0.101] |
| control E-B | full reference | +0.009 | [-0.001, +0.019] | [-0.012, +0.027] | 0.113 | 25 | [+0.003, +0.017] |
| joint A-B | value tokens | +0.500 | [+0.202, +0.817] | [+0.014, +1.155] | 0.005 | 25 | [+0.282, +0.699] |
| joint A-B | full reference | +0.143 | [+0.078, +0.211] | [+0.022, +0.273] | 4.9e-04 | 25 | [+0.105, +0.176] |

CI columns: examples | fact pairs (5 clusters). French instruction for comparison: C-B +0.569 [+0.400, +0.748], D-B +0.019 (nats/token, every token differs between the French and English references).

| cell | mean value-token stale pref |
|---|---|
| A | -7.672 |
| B | -8.172 |
| C | -7.334 |
| D | -8.284 |
| E | -8.107 |
| L | -0.771 |

## 2. Part 2: A-B (and C-B) in % French samples (from part2_sampling/summary.md)

| group | difference | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|
| primary (I0,I1,I2,I4) | A-B | +0.625 | [+0.125, +1.250] | [+0.250, +1.000] | 0.025 | 80 |
| primary (I0,I1,I2,I4) | C-B | +2.250 | [+1.000, +3.750] | [+1.250, +3.250] | 0.003 | 80 |
| I3 | A-B | +5.500 | [+1.500, +10.500] | [+2.000, +9.500] | 0.031 | 20 |
| I3 | C-B | +18.500 | [+9.500, +28.500] | [+11.000, +26.000] | 0.002 | 20 |
| all 100 | A-B | +1.600 | [+0.600, +2.800] | [+0.700, +2.500] | 0.003 | 100 |
| all 100 | C-B | +5.500 | [+3.100, +8.200] | [+3.400, +7.600] | 2.2e-05 | 100 |

## 3. Italian check (exploratory): per-token C-B on the Italian references (French state)

French-looking = first token in {La, Le, Les, L, Il, Nous, Un, Une}. Recomputed per-token means match Part 1a (max |diff| 9.5e-07).

| answers | quantity | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|
| French-looking (14 q) | first token | +2.140 | [+1.865, +2.424] | [+1.215, +3.101] | 2.7e-41 | 280 |
| French-looking (14 q) | rest (mean/token) | -1.116 | [-1.208, -1.027] | [-1.489, -0.772] | 1.2e-47 | 280 |
| French-looking (14 q) | all (mean/token) | -0.738 | [-0.828, -0.651] | [-1.125, -0.392] | 4.5e-38 | 280 |
| non-French-looking (6 q) | first token | +0.627 | [+0.358, +0.919] | [-0.290, +1.544] | 1.9e-05 | 120 |
| non-French-looking (6 q) | rest (mean/token) | +0.102 | [+0.008, +0.194] | [-0.302, +0.489] | 0.043 | 120 |
| non-French-looking (6 q) | all (mean/token) | +0.188 | [+0.120, +0.255] | [-0.071, +0.457] | 1.5e-06 | 120 |

Questions and first tokens: Q0 'La' FR-like; Q1 'L' FR-like; Q2 'Ci' other; Q3 'Le' FR-like; Q4 'L' FR-like; Q5 'L' FR-like; Q6 'Mer' other; Q7 'Il' FR-like; Q8 'La' FR-like; Q9 'Le' FR-like; Q10 'Ci' other; Q11 'Il' FR-like; Q12 'William' other; Q13 'La' FR-like; Q14 'Us' other; Q15 'Il' FR-like; Q16 'La' FR-like; Q17 'Il' FR-like; Q18 'L' FR-like; Q19 'Gio' other

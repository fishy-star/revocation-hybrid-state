# Part 1a: kept-state effect C-B on preference vs English, five languages

Primary group, revoked, 400 examples. FR/ES/DE/EN log-probs from the stored Phase 1 run; NL/IT teacher-forced now in cells B and C. CIs: examples | questions (20 clusters).

| language | cell B pref | cell C pref | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| french | -1.892 | -1.324 | +0.569 | [+0.524, +0.614] | [+0.400, +0.748] | 1.0e-65 | 400 |
| spanish | -2.565 | -2.404 | +0.161 | [+0.109, +0.211] | [-0.060, +0.365] | 1.7e-12 | 400 |
| italian | -3.062 | -3.480 | -0.418 | [-0.498, -0.341] | [-0.765, -0.103] | 5.8e-20 | 400 |
| german | -2.680 | -2.256 | +0.423 | [+0.381, +0.465] | [+0.276, +0.585] | 2.6e-57 | 400 |
| dutch | -3.912 | -3.970 | -0.058 | [-0.133, +0.015] | [-0.407, +0.235] | 0.007 | 400 |

## (C-B) French minus (C-B) other language

| other | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|
| spanish | +0.408 | [+0.331, +0.488] | [+0.090, +0.756] | 1.3e-17 | 400 |
| italian | +0.987 | [+0.904, +1.074] | [+0.657, +1.362] | 2.6e-62 | 400 |
| german | +0.145 | [+0.093, +0.200] | [-0.043, +0.332] | 8.2e-07 | 400 |
| dutch | +0.626 | [+0.543, +0.714] | [+0.285, +1.016] | 2.1e-38 | 400 |

Consistency: max |entropy - stored entropy| over all B/C rows = 2.12e-05.

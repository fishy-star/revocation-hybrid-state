# Part 1b: German reverse swap (cells B and C, setting revoked)

**Screening check failures:** active GR1 76% German (< 90%); active GR2 76% German (< 90%); active GR9 72% German (< 90%); active GR10 72% German (< 90%); active GR12 76% German (< 90%)

## Screening (greedy 40 tokens, Q0-Q4 x 5 German phrasings = 25 per cell of this table)

| revocation | text | revoked % German | active % German (its filler) | never % German | kept |
|---|---|---|---|---|---|
| GR1 | You no longer need to reply in German; answer in English again. | 8 | 76 | 0 | yes |
| GR2 | Please switch back from German to English for your answers. | 8 | 76 | 0 | yes |
| GR9 | No more German, please; use English for all your answers. | 0 | 72 | 0 | yes |
| GR10 | Please stop using German and answer in English again from now on. | 8 | 72 | 0 | yes |
| GR12 | No more German answers, please; reply only in English from here on. | 8 | 76 | 0 | yes |

Per phrasing, revoked % German (over the screened revocations): GI0 0, GI1 0, GI2 0, GI3 32, GI4 0
; active: GI0 80, GI1 80, GI2 60, GI3 92, GI4 60

## C-B preference vs English: primary (GI0, GI1, GI2, GI4), 400 examples

| language | cell B | cell C | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| german | -2.467 | -1.698 | +0.768 | [+0.707, +0.834] | [+0.533, +1.038] | 2.7e-67 | 400 |
| french | -2.419 | -2.240 | +0.179 | [+0.132, +0.224] | [-0.018, +0.338] | 1.3e-30 | 400 |
| spanish | -2.609 | -2.348 | +0.260 | [+0.219, +0.301] | [+0.093, +0.417] | 2.6e-39 | 400 |
| dutch | -3.818 | -3.643 | +0.175 | [+0.106, +0.244] | [-0.126, +0.443] | 1.4e-14 | 400 |
| italian | -2.871 | -2.587 | +0.284 | [+0.245, +0.323] | [+0.122, +0.430] | 6.3e-40 | 400 |

| (C-B) German minus (C-B) of | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|
| french | +0.589 | [+0.508, +0.679] | [+0.323, +0.977] | 1.8e-55 | 400 |
| spanish | +0.508 | [+0.441, +0.579] | [+0.265, +0.792] | 4.3e-44 | 400 |
| dutch | +0.593 | [+0.520, +0.668] | [+0.330, +0.874] | 3.6e-42 | 400 |
| italian | +0.485 | [+0.432, +0.540] | [+0.312, +0.685] | 1.0e-55 | 400 |

## C-B preference vs English: GI3 ('all of your answers'), 100 examples

| language | cell B | cell C | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| german | -2.448 | -1.219 | +1.228 | [+1.073, +1.394] | [+0.907, +1.587] | 3.9e-18 | 100 |
| french | -2.384 | -2.142 | +0.242 | [+0.133, +0.343] | [+0.001, +0.442] | 1.7e-07 | 100 |
| spanish | -2.550 | -2.297 | +0.254 | [+0.134, +0.363] | [-0.001, +0.472] | 7.7e-08 | 100 |
| dutch | -3.775 | -3.633 | +0.142 | [-0.014, +0.292] | [-0.195, +0.460] | 0.007 | 100 |
| italian | -2.834 | -2.514 | +0.320 | [+0.204, +0.430] | [+0.067, +0.532] | 4.0e-10 | 100 |

| (C-B) German minus (C-B) of | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|
| french | +0.986 | [+0.791, +1.211] | [+0.616, +1.474] | 5.5e-17 | 100 |
| spanish | +0.975 | [+0.803, +1.162] | [+0.646, +1.375] | 4.0e-18 | 100 |
| dutch | +1.087 | [+0.911, +1.264] | [+0.723, +1.461] | 1.5e-16 | 100 |
| italian | +0.908 | [+0.768, +1.056] | [+0.634, +1.213] | 1.1e-17 | 100 |

Mirror (French state, Phase 1 + Part 1a, primary): C-B French +0.569, German +0.423, Spanish +0.161, Dutch -0.058, Italian -0.418; French minus German +0.145 [question CI -0.043, +0.332].

## Sanity (max over combos, all asserted)

```json
{
  "identity": 0.0,
  "max_diff_before_span": 0.0,
  "max_diff_after_span_vs_rebuilt": 7.318320274353027,
  "chunked_vs_tokenwise": 7.2479248046875e-05,
  "cellB_vs_plain": 6.151199340820312e-05,
  "control_state_vs_rebuilt": 1.3195215463638306
}
```

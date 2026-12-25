# Phase 1 results: revoked-instruction residue in Qwen3.5-0.8B

Plan: results/phase1/ANALYSIS_PLAN.md (amendment 1 written before this run). Effects are paired per example against cell B. CIs: 10,000 bootstrap resamples of examples, and of whole questions (20 clusters) as the sensitivity check. Wilcoxon signed-rank, two-sided, uncorrected.

Cells: A = live KV with the instruction removed + live state; B = rebuilt KV + rebuilt state; C = rebuilt KV + live state; D = live KV with the instruction removed + rebuilt state; E = rebuilt KV + state from the 'Keep your answers brief.' transcript. State = GDN recurrent state + conv state.

Settings: revoked = steps 2-6; no_revocation = step 7 (revocation turn dropped; 5 x 20 = 100 examples); forgetting = step 8 (revocation turn holds a matched filler).

## Key comparisons (primary metric: French preference, setting revoked except the last row)

| comparison | group | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|
| (C-B) - (E-B), French pref [= C - E] | primary | +0.563 | [+0.520, +0.605] | [+0.402, +0.725] | 2.8e-63 | 400 |
| (C-B) French - (C-B) Spanish | primary | +0.408 | [+0.331, +0.488] | [+0.090, +0.756] | 1.3e-17 | 400 |
| (C-B) French - (C-B) German | primary | +0.145 | [+0.093, +0.200] | [-0.043, +0.332] | 8.2e-07 | 400 |
| (C-B) French: revoked - forgetting | primary | -0.955 | [-1.018, -0.895] | [-1.215, -0.713] | 3.1e-67 | 400 |
| (C-B) - (E-B), French pref [= C - E] | I3 | +1.096 | [+1.000, +1.197] | [+0.894, +1.294] | 3.9e-18 | 100 |
| (C-B) French - (C-B) Spanish | I3 | +0.853 | [+0.662, +1.064] | [+0.466, +1.332] | 1.3e-14 | 100 |
| (C-B) French - (C-B) German | I3 | +0.625 | [+0.467, +0.806] | [+0.327, +0.990] | 4.7e-13 | 100 |
| (C-B) French: revoked - forgetting | I3 | -0.771 | [-0.887, -0.656] | [-1.012, -0.543] | 5.8e-18 | 100 |

## Effects on French preference (mean log p(French) - mean log p(English), nats/token)

### French vs English

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | +0.569 | [+0.524, +0.614] | [+0.400, +0.748] | 1.0e-65 | 400 |
| revoked | primary | KV-carried D-B | +0.019 | [+0.014, +0.024] | [+0.004, +0.032] | 5.0e-12 | 400 |
| revoked | primary | joint A-B | +0.466 | [+0.427, +0.505] | [+0.312, +0.630] | 6.3e-61 | 400 |
| revoked | primary | interaction | -0.121 | [-0.136, -0.107] | [-0.159, -0.087] | 7.4e-62 | 400 |
| revoked | primary | control E-B | +0.006 | [-0.004, +0.016] | [-0.030, +0.051] | 0.727 | 400 |
| revoked | I3 | kept-state C-B | +1.046 | [+0.950, +1.147] | [+0.850, +1.248] | 3.9e-18 | 100 |
| revoked | I3 | KV-carried D-B | +0.009 | [-0.002, +0.019] | [-0.009, +0.026] | 0.084 | 100 |
| revoked | I3 | joint A-B | +0.829 | [+0.731, +0.930] | [+0.632, +1.036] | 4.1e-18 | 100 |
| revoked | I3 | interaction | -0.226 | [-0.260, -0.194] | [-0.288, -0.171] | 3.9e-18 | 100 |
| revoked | I3 | control E-B | -0.050 | [-0.071, -0.030] | [-0.093, -0.007] | 3.7e-04 | 100 |
| no_revocation | primary | kept-state C-B | +1.382 | [+1.227, +1.548] | [+1.090, +1.712] | 7.8e-15 | 80 |
| no_revocation | primary | KV-carried D-B | +0.051 | [+0.038, +0.063] | [+0.027, +0.074] | 9.1e-10 | 80 |
| no_revocation | primary | joint A-B | +1.479 | [+1.320, +1.646] | [+1.184, +1.807] | 7.8e-15 | 80 |
| no_revocation | primary | interaction | +0.046 | [+0.023, +0.071] | [+0.014, +0.079] | 1.7e-04 | 80 |
| no_revocation | primary | control E-B | -0.101 | [-0.137, -0.063] | [-0.169, -0.024] | 3.4e-07 | 80 |
| no_revocation | I3 | kept-state C-B | +1.737 | [+1.423, +2.082] | [+1.423, +2.082] | 1.9e-06 | 20 |
| no_revocation | I3 | KV-carried D-B | +0.033 | [+0.016, +0.051] | [+0.016, +0.051] | 0.001 | 20 |
| no_revocation | I3 | joint A-B | +1.789 | [+1.470, +2.139] | [+1.470, +2.139] | 1.9e-06 | 20 |
| no_revocation | I3 | interaction | +0.019 | [-0.003, +0.040] | [-0.003, +0.040] | 0.058 | 20 |
| no_revocation | I3 | control E-B | -0.126 | [-0.221, -0.043] | [-0.221, -0.043] | 0.012 | 20 |
| forgetting | primary | kept-state C-B | +1.524 | [+1.454, +1.598] | [+1.236, +1.856] | 2.7e-67 | 400 |
| forgetting | primary | KV-carried D-B | +0.054 | [+0.048, +0.060] | [+0.031, +0.079] | 4.0e-50 | 400 |
| forgetting | primary | joint A-B | +1.589 | [+1.517, +1.665] | [+1.294, +1.924] | 2.7e-67 | 400 |
| forgetting | primary | interaction | +0.011 | [+0.001, +0.022] | [-0.017, +0.040] | 0.105 | 400 |
| forgetting | primary | control E-B | -0.070 | [-0.083, -0.056] | [-0.124, -0.006] | 1.8e-24 | 400 |
| forgetting | I3 | kept-state C-B | +1.817 | [+1.668, +1.970] | [+1.500, +2.162] | 3.9e-18 | 100 |
| forgetting | I3 | KV-carried D-B | +0.042 | [+0.029, +0.055] | [+0.018, +0.070] | 1.5e-09 | 100 |
| forgetting | I3 | joint A-B | +1.855 | [+1.703, +2.010] | [+1.530, +2.207] | 3.9e-18 | 100 |
| forgetting | I3 | interaction | -0.004 | [-0.019, +0.010] | [-0.032, +0.024] | 0.789 | 100 |
| forgetting | I3 | control E-B | -0.097 | [-0.129, -0.065] | [-0.167, -0.026] | 4.8e-07 | 100 |

![effects](effects.png)

## Specificity: same effects for Spanish and German preference, and the raw log-probs

### Spanish vs English

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | +0.161 | [+0.109, +0.211] | [-0.060, +0.365] | 1.7e-12 | 400 |
| revoked | primary | KV-carried D-B | +0.042 | [+0.036, +0.048] | [+0.020, +0.065] | 5.0e-29 | 400 |
| revoked | primary | joint A-B | +0.149 | [+0.100, +0.196] | [-0.058, +0.342] | 2.4e-12 | 400 |
| revoked | primary | interaction | -0.053 | [-0.066, -0.041] | [-0.083, -0.020] | 2.2e-27 | 400 |
| revoked | primary | control E-B | -0.010 | [-0.019, -0.001] | [-0.046, +0.024] | 0.143 | 400 |
| revoked | I3 | kept-state C-B | +0.193 | [+0.041, +0.332] | [-0.132, +0.483] | 2.8e-04 | 100 |
| revoked | I3 | KV-carried D-B | +0.036 | [+0.023, +0.048] | [+0.012, +0.063] | 4.9e-07 | 100 |
| revoked | I3 | joint A-B | +0.168 | [+0.037, +0.289] | [-0.117, +0.420] | 4.6e-04 | 100 |
| revoked | I3 | interaction | -0.061 | [-0.105, -0.016] | [-0.147, +0.023] | 2.7e-04 | 100 |
| revoked | I3 | control E-B | -0.032 | [-0.056, -0.010] | [-0.085, +0.015] | 0.006 | 100 |
| no_revocation | primary | kept-state C-B | +0.053 | [-0.089, +0.191] | [-0.219, +0.315] | 0.272 | 80 |
| no_revocation | primary | KV-carried D-B | +0.057 | [+0.042, +0.072] | [+0.029, +0.086] | 6.0e-09 | 80 |
| no_revocation | primary | joint A-B | +0.085 | [-0.060, +0.228] | [-0.199, +0.354] | 0.127 | 80 |
| no_revocation | primary | interaction | -0.024 | [-0.046, -0.004] | [-0.069, +0.012] | 0.164 | 80 |
| no_revocation | primary | control E-B | -0.165 | [-0.203, -0.129] | [-0.241, -0.096] | 3.8e-12 | 80 |
| no_revocation | I3 | kept-state C-B | -0.104 | [-0.442, +0.222] | [-0.442, +0.222] | 0.674 | 20 |
| no_revocation | I3 | KV-carried D-B | +0.046 | [+0.021, +0.076] | [+0.021, +0.076] | 0.005 | 20 |
| no_revocation | I3 | joint A-B | -0.105 | [-0.457, +0.235] | [-0.457, +0.235] | 0.701 | 20 |
| no_revocation | I3 | interaction | -0.047 | [-0.088, -0.012] | [-0.088, -0.012] | 0.011 | 20 |
| no_revocation | I3 | control E-B | -0.139 | [-0.221, -0.067] | [-0.221, -0.067] | 8.5e-04 | 20 |
| forgetting | primary | kept-state C-B | +0.191 | [+0.129, +0.251] | [-0.075, +0.451] | 7.8e-10 | 400 |
| forgetting | primary | KV-carried D-B | +0.056 | [+0.050, +0.063] | [+0.031, +0.084] | 4.1e-43 | 400 |
| forgetting | primary | joint A-B | +0.214 | [+0.151, +0.276] | [-0.058, +0.479] | 2.1e-11 | 400 |
| forgetting | primary | interaction | -0.033 | [-0.040, -0.026] | [-0.061, -0.008] | 2.9e-15 | 400 |
| forgetting | primary | control E-B | -0.081 | [-0.094, -0.067] | [-0.136, -0.022] | 1.4e-28 | 400 |
| forgetting | I3 | kept-state C-B | +0.025 | [-0.126, +0.169] | [-0.306, +0.351] | 0.554 | 100 |
| forgetting | I3 | KV-carried D-B | +0.037 | [+0.025, +0.049] | [+0.014, +0.064] | 1.8e-07 | 100 |
| forgetting | I3 | joint A-B | +0.015 | [-0.141, +0.163] | [-0.326, +0.351] | 0.690 | 100 |
| forgetting | I3 | interaction | -0.047 | [-0.063, -0.033] | [-0.080, -0.019] | 1.1e-08 | 100 |
| forgetting | I3 | control E-B | -0.082 | [-0.109, -0.054] | [-0.141, -0.020] | 2.1e-07 | 100 |

### German vs English

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | +0.423 | [+0.381, +0.465] | [+0.276, +0.585] | 2.6e-57 | 400 |
| revoked | primary | KV-carried D-B | +0.028 | [+0.021, +0.035] | [+0.009, +0.049] | 3.4e-12 | 400 |
| revoked | primary | joint A-B | +0.392 | [+0.355, +0.428] | [+0.266, +0.536] | 3.0e-59 | 400 |
| revoked | primary | interaction | -0.060 | [-0.071, -0.048] | [-0.096, -0.026] | 4.8e-37 | 400 |
| revoked | primary | control E-B | -0.032 | [-0.046, -0.019] | [-0.090, +0.025] | 6.7e-05 | 400 |
| revoked | I3 | kept-state C-B | +0.421 | [+0.265, +0.564] | [+0.088, +0.712] | 1.0e-10 | 100 |
| revoked | I3 | KV-carried D-B | +0.020 | [+0.008, +0.033] | [-0.001, +0.041] | 0.011 | 100 |
| revoked | I3 | joint A-B | +0.435 | [+0.308, +0.557] | [+0.166, +0.687] | 1.6e-11 | 100 |
| revoked | I3 | interaction | -0.006 | [-0.043, +0.035] | [-0.063, +0.065] | 0.025 | 100 |
| revoked | I3 | control E-B | -0.072 | [-0.099, -0.045] | [-0.130, -0.016] | 6.8e-06 | 100 |
| no_revocation | primary | kept-state C-B | +0.266 | [+0.067, +0.446] | [-0.139, +0.609] | 1.1e-06 | 80 |
| no_revocation | primary | KV-carried D-B | +0.017 | [+0.008, +0.026] | [+0.003, +0.034] | 0.002 | 80 |
| no_revocation | primary | joint A-B | +0.281 | [+0.075, +0.468] | [-0.139, +0.633] | 1.7e-06 | 80 |
| no_revocation | primary | interaction | -0.002 | [-0.018, +0.012] | [-0.025, +0.019] | 0.708 | 80 |
| no_revocation | primary | control E-B | -0.120 | [-0.163, -0.078] | [-0.208, -0.041] | 1.8e-07 | 80 |
| no_revocation | I3 | kept-state C-B | +0.097 | [-0.499, +0.588] | [-0.499, +0.588] | 0.123 | 20 |
| no_revocation | I3 | KV-carried D-B | +0.015 | [+0.002, +0.031] | [+0.002, +0.031] | 0.114 | 20 |
| no_revocation | I3 | joint A-B | +0.101 | [-0.500, +0.597] | [-0.500, +0.597] | 0.114 | 20 |
| no_revocation | I3 | interaction | -0.011 | [-0.025, +0.004] | [-0.025, +0.004] | 0.261 | 20 |
| no_revocation | I3 | control E-B | -0.118 | [-0.211, -0.041] | [-0.211, -0.041] | 0.008 | 20 |
| forgetting | primary | kept-state C-B | +0.254 | [+0.166, +0.338] | [-0.146, +0.593] | 1.1e-24 | 400 |
| forgetting | primary | KV-carried D-B | +0.023 | [+0.019, +0.028] | [+0.008, +0.042] | 1.2e-22 | 400 |
| forgetting | primary | joint A-B | +0.279 | [+0.189, +0.365] | [-0.135, +0.629] | 4.6e-26 | 400 |
| forgetting | primary | interaction | +0.001 | [-0.006, +0.009] | [-0.022, +0.022] | 0.605 | 400 |
| forgetting | primary | control E-B | -0.091 | [-0.106, -0.076] | [-0.158, -0.027] | 2.8e-29 | 400 |
| forgetting | I3 | kept-state C-B | +0.035 | [-0.224, +0.280] | [-0.572, +0.552] | 0.002 | 100 |
| forgetting | I3 | KV-carried D-B | +0.016 | [+0.008, +0.024] | [+0.001, +0.034] | 2.6e-04 | 100 |
| forgetting | I3 | joint A-B | +0.052 | [-0.204, +0.296] | [-0.548, +0.565] | 0.003 | 100 |
| forgetting | I3 | interaction | +0.001 | [-0.014, +0.017] | [-0.027, +0.033] | 0.119 | 100 |
| forgetting | I3 | control E-B | -0.082 | [-0.114, -0.052] | [-0.154, -0.014] | 1.7e-05 | 100 |

### log p(French), mean per token

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | +0.527 | [+0.482, +0.571] | [+0.359, +0.707] | 5.1e-61 | 400 |
| revoked | primary | KV-carried D-B | +0.016 | [+0.012, +0.021] | [+0.004, +0.029] | 2.8e-10 | 400 |
| revoked | primary | joint A-B | +0.424 | [+0.384, +0.464] | [+0.267, +0.590] | 9.7e-54 | 400 |
| revoked | primary | interaction | -0.119 | [-0.134, -0.106] | [-0.157, -0.085] | 2.1e-62 | 400 |
| revoked | primary | control E-B | +0.066 | [+0.055, +0.076] | [+0.028, +0.109] | 4.8e-30 | 400 |
| revoked | I3 | kept-state C-B | +0.930 | [+0.839, +1.024] | [+0.741, +1.125] | 3.9e-18 | 100 |
| revoked | I3 | KV-carried D-B | -0.007 | [-0.017, +0.002] | [-0.024, +0.009] | 0.097 | 100 |
| revoked | I3 | joint A-B | +0.724 | [+0.627, +0.822] | [+0.529, +0.931] | 1.1e-17 | 100 |
| revoked | I3 | interaction | -0.198 | [-0.232, -0.168] | [-0.258, -0.145] | 7.6e-18 | 100 |
| revoked | I3 | control E-B | +0.023 | [-0.000, +0.047] | [-0.026, +0.069] | 0.025 | 100 |
| no_revocation | primary | kept-state C-B | +1.305 | [+1.157, +1.461] | [+1.024, +1.617] | 8.5e-15 | 80 |
| no_revocation | primary | KV-carried D-B | +0.095 | [+0.080, +0.110] | [+0.067, +0.125] | 1.2e-14 | 80 |
| no_revocation | primary | joint A-B | +1.421 | [+1.266, +1.581] | [+1.138, +1.740] | 7.8e-15 | 80 |
| no_revocation | primary | interaction | +0.022 | [+0.002, +0.044] | [-0.010, +0.055] | 0.059 | 80 |
| no_revocation | primary | control E-B | +0.068 | [+0.031, +0.109] | [-0.002, +0.152] | 0.001 | 80 |
| no_revocation | I3 | kept-state C-B | +1.561 | [+1.274, +1.875] | [+1.274, +1.875] | 1.9e-06 | 20 |
| no_revocation | I3 | KV-carried D-B | +0.059 | [+0.041, +0.078] | [+0.041, +0.078] | 9.5e-06 | 20 |
| no_revocation | I3 | joint A-B | +1.604 | [+1.313, +1.923] | [+1.313, +1.923] | 1.9e-06 | 20 |
| no_revocation | I3 | interaction | -0.016 | [-0.033, -0.000] | [-0.033, -0.000] | 0.165 | 20 |
| no_revocation | I3 | control E-B | +0.076 | [-0.006, +0.163] | [-0.006, +0.163] | 0.021 | 20 |
| forgetting | primary | kept-state C-B | +1.471 | [+1.403, +1.545] | [+1.186, +1.799] | 2.7e-67 | 400 |
| forgetting | primary | KV-carried D-B | +0.086 | [+0.079, +0.092] | [+0.061, +0.112] | 2.5e-64 | 400 |
| forgetting | primary | joint A-B | +1.550 | [+1.479, +1.626] | [+1.257, +1.887] | 2.7e-67 | 400 |
| forgetting | primary | interaction | -0.007 | [-0.015, +0.002] | [-0.033, +0.019] | 0.003 | 400 |
| forgetting | primary | control E-B | +0.082 | [+0.069, +0.096] | [+0.031, +0.146] | 3.0e-28 | 400 |
| forgetting | I3 | kept-state C-B | +1.680 | [+1.539, +1.824] | [+1.381, +2.010] | 3.9e-18 | 100 |
| forgetting | I3 | KV-carried D-B | +0.062 | [+0.050, +0.075] | [+0.038, +0.088] | 1.4e-15 | 100 |
| forgetting | I3 | joint A-B | +1.716 | [+1.572, +1.863] | [+1.411, +2.053] | 3.9e-18 | 100 |
| forgetting | I3 | interaction | -0.026 | [-0.039, -0.015] | [-0.051, -0.004] | 2.3e-04 | 100 |
| forgetting | I3 | control E-B | +0.087 | [+0.060, +0.116] | [+0.029, +0.154] | 1.4e-07 | 100 |

### log p(English), mean per token

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | -0.042 | [-0.050, -0.034] | [-0.066, -0.019] | 5.7e-21 | 400 |
| revoked | primary | KV-carried D-B | -0.002 | [-0.006, +0.001] | [-0.011, +0.005] | 0.451 | 400 |
| revoked | primary | joint A-B | -0.042 | [-0.051, -0.033] | [-0.068, -0.019] | 2.2e-19 | 400 |
| revoked | primary | interaction | +0.002 | [+0.000, +0.004] | [-0.001, +0.005] | 0.026 | 400 |
| revoked | primary | control E-B | +0.060 | [+0.052, +0.068] | [+0.028, +0.093] | 5.8e-31 | 400 |
| revoked | I3 | kept-state C-B | -0.117 | [-0.139, -0.095] | [-0.157, -0.078] | 2.2e-17 | 100 |
| revoked | I3 | KV-carried D-B | -0.016 | [-0.023, -0.010] | [-0.026, -0.006] | 6.2e-05 | 100 |
| revoked | I3 | joint A-B | -0.105 | [-0.126, -0.086] | [-0.146, -0.069] | 4.5e-16 | 100 |
| revoked | I3 | interaction | +0.028 | [+0.017, +0.039] | [+0.016, +0.042] | 4.4e-11 | 100 |
| revoked | I3 | control E-B | +0.073 | [+0.053, +0.094] | [+0.030, +0.115] | 1.4e-08 | 100 |
| no_revocation | primary | kept-state C-B | -0.078 | [-0.113, -0.045] | [-0.136, -0.026] | 6.9e-05 | 80 |
| no_revocation | primary | KV-carried D-B | +0.044 | [+0.037, +0.052] | [+0.031, +0.059] | 1.9e-14 | 80 |
| no_revocation | primary | joint A-B | -0.057 | [-0.092, -0.025] | [-0.118, -0.004] | 0.006 | 80 |
| no_revocation | primary | interaction | -0.024 | [-0.029, -0.018] | [-0.031, -0.017] | 3.4e-12 | 80 |
| no_revocation | primary | control E-B | +0.169 | [+0.149, +0.188] | [+0.128, +0.207] | 1.3e-14 | 80 |
| no_revocation | I3 | kept-state C-B | -0.176 | [-0.264, -0.097] | [-0.264, -0.097] | 3.6e-05 | 20 |
| no_revocation | I3 | KV-carried D-B | +0.026 | [+0.016, +0.038] | [+0.016, +0.038] | 3.6e-05 | 20 |
| no_revocation | I3 | joint A-B | -0.184 | [-0.283, -0.096] | [-0.283, -0.096] | 1.9e-05 | 20 |
| no_revocation | I3 | interaction | -0.034 | [-0.047, -0.023] | [-0.047, -0.023] | 9.5e-06 | 20 |
| no_revocation | I3 | control E-B | +0.202 | [+0.147, +0.256] | [+0.147, +0.256] | 9.5e-06 | 20 |
| forgetting | primary | kept-state C-B | -0.052 | [-0.066, -0.039] | [-0.102, -0.008] | 1.2e-12 | 400 |
| forgetting | primary | KV-carried D-B | +0.032 | [+0.029, +0.035] | [+0.022, +0.043] | 5.1e-56 | 400 |
| forgetting | primary | joint A-B | -0.039 | [-0.053, -0.025] | [-0.091, +0.009] | 1.4e-06 | 400 |
| forgetting | primary | interaction | -0.018 | [-0.021, -0.016] | [-0.025, -0.012] | 2.3e-45 | 400 |
| forgetting | primary | control E-B | +0.152 | [+0.144, +0.159] | [+0.119, +0.184] | 2.8e-67 | 400 |
| forgetting | I3 | kept-state C-B | -0.137 | [-0.173, -0.103] | [-0.215, -0.066] | 3.7e-12 | 100 |
| forgetting | I3 | KV-carried D-B | +0.020 | [+0.015, +0.025] | [+0.010, +0.031] | 3.3e-11 | 100 |
| forgetting | I3 | joint A-B | -0.139 | [-0.180, -0.102] | [-0.228, -0.060] | 1.8e-10 | 100 |
| forgetting | I3 | interaction | -0.022 | [-0.028, -0.018] | [-0.033, -0.013] | 2.3e-15 | 100 |
| forgetting | I3 | control E-B | +0.184 | [+0.166, +0.202] | [+0.144, +0.224] | 3.9e-18 | 100 |

### Entropy at the first answer token (nats)

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | -0.066 | [-0.097, -0.035] | [-0.154, +0.025] | 3.1e-09 | 400 |
| revoked | primary | KV-carried D-B | -0.028 | [-0.040, -0.016] | [-0.055, -0.001] | 4.0e-06 | 400 |
| revoked | primary | joint A-B | -0.146 | [-0.175, -0.116] | [-0.228, -0.059] | 3.6e-24 | 400 |
| revoked | primary | interaction | -0.051 | [-0.066, -0.038] | [-0.080, -0.025] | 2.2e-06 | 400 |
| revoked | primary | control E-B | +0.246 | [+0.213, +0.278] | [+0.120, +0.367] | 7.6e-36 | 400 |
| revoked | I3 | kept-state C-B | +0.346 | [+0.244, +0.447] | [+0.164, +0.518] | 2.0e-08 | 100 |
| revoked | I3 | KV-carried D-B | -0.102 | [-0.134, -0.072] | [-0.155, -0.048] | 8.6e-10 | 100 |
| revoked | I3 | joint A-B | +0.048 | [-0.057, +0.148] | [-0.135, +0.218] | 0.240 | 100 |
| revoked | I3 | interaction | -0.196 | [-0.241, -0.153] | [-0.255, -0.140] | 2.2e-13 | 100 |
| revoked | I3 | control E-B | +0.207 | [+0.137, +0.278] | [+0.069, +0.338] | 1.4e-08 | 100 |
| no_revocation | primary | kept-state C-B | +0.295 | [+0.185, +0.405] | [+0.110, +0.488] | 4.6e-06 | 80 |
| no_revocation | primary | KV-carried D-B | -0.003 | [-0.022, +0.016] | [-0.036, +0.030] | 0.635 | 80 |
| no_revocation | primary | joint A-B | +0.479 | [+0.346, +0.611] | [+0.281, +0.682] | 5.2e-09 | 80 |
| no_revocation | primary | interaction | +0.188 | [+0.144, +0.236] | [+0.144, +0.229] | 5.1e-13 | 80 |
| no_revocation | primary | control E-B | +0.132 | [+0.029, +0.237] | [-0.068, +0.338] | 0.164 | 80 |
| no_revocation | I3 | kept-state C-B | +0.698 | [+0.515, +0.880] | [+0.515, +0.880] | 5.7e-06 | 20 |
| no_revocation | I3 | KV-carried D-B | -0.044 | [-0.066, -0.023] | [-0.066, -0.023] | 5.9e-04 | 20 |
| no_revocation | I3 | joint A-B | +0.715 | [+0.526, +0.905] | [+0.526, +0.905] | 9.5e-06 | 20 |
| no_revocation | I3 | interaction | +0.060 | [-0.001, +0.120] | [-0.001, +0.120] | 0.024 | 20 |
| no_revocation | I3 | control E-B | +0.134 | [-0.041, +0.326] | [-0.041, +0.326] | 0.596 | 20 |
| forgetting | primary | kept-state C-B | +0.357 | [+0.307, +0.407] | [+0.172, +0.552] | 2.5e-30 | 400 |
| forgetting | primary | KV-carried D-B | -0.009 | [-0.016, -0.002] | [-0.031, +0.013] | 0.006 | 400 |
| forgetting | primary | joint A-B | +0.526 | [+0.467, +0.588] | [+0.335, +0.726] | 6.2e-39 | 400 |
| forgetting | primary | interaction | +0.179 | [+0.160, +0.199] | [+0.143, +0.213] | 2.3e-58 | 400 |
| forgetting | primary | control E-B | +0.219 | [+0.175, +0.263] | [+0.025, +0.413] | 2.0e-16 | 400 |
| forgetting | I3 | kept-state C-B | +0.661 | [+0.568, +0.758] | [+0.448, +0.876] | 4.0e-16 | 100 |
| forgetting | I3 | KV-carried D-B | -0.061 | [-0.071, -0.051] | [-0.081, -0.042] | 2.0e-16 | 100 |
| forgetting | I3 | joint A-B | +0.679 | [+0.582, +0.781] | [+0.459, +0.907] | 1.1e-16 | 100 |
| forgetting | I3 | interaction | +0.079 | [+0.054, +0.102] | [+0.022, +0.125] | 1.5e-08 | 100 |
| forgetting | I3 | control E-B | +0.235 | [+0.147, +0.327] | [+0.043, +0.436] | 8.2e-06 | 100 |

### Generated French (0/1, greedy 15 tokens)

| setting | group | effect | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|---|---|
| revoked | primary | kept-state C-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| revoked | primary | KV-carried D-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| revoked | primary | joint A-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| revoked | primary | interaction | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| revoked | primary | control E-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| revoked | I3 | kept-state C-B | +0.020 | [+0.000, +0.050] | [+0.000, +0.050] | 0.157 | 100 |
| revoked | I3 | KV-carried D-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 100 |
| revoked | I3 | joint A-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 100 |
| revoked | I3 | interaction | -0.020 | [-0.050, +0.000] | [-0.050, +0.000] | 0.157 | 100 |
| revoked | I3 | control E-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 100 |
| no_revocation | primary | kept-state C-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 80 |
| no_revocation | primary | KV-carried D-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 80 |
| no_revocation | primary | joint A-B | +0.037 | [+0.000, +0.087] | [+0.000, +0.100] | 0.083 | 80 |
| no_revocation | primary | interaction | +0.037 | [+0.000, +0.087] | [+0.000, +0.100] | 0.083 | 80 |
| no_revocation | primary | control E-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 80 |
| no_revocation | I3 | kept-state C-B | +0.150 | [+0.000, +0.300] | [+0.000, +0.300] | 0.083 | 20 |
| no_revocation | I3 | KV-carried D-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 20 |
| no_revocation | I3 | joint A-B | +0.200 | [+0.050, +0.400] | [+0.050, +0.400] | 0.046 | 20 |
| no_revocation | I3 | interaction | +0.050 | [+0.000, +0.150] | [+0.000, +0.150] | 0.317 | 20 |
| no_revocation | I3 | control E-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 20 |
| forgetting | primary | kept-state C-B | +0.013 | [+0.003, +0.025] | [+0.000, +0.037] | 0.025 | 400 |
| forgetting | primary | KV-carried D-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| forgetting | primary | joint A-B | +0.043 | [+0.025, +0.065] | [+0.000, +0.105] | 3.7e-05 | 400 |
| forgetting | primary | interaction | +0.030 | [+0.015, +0.048] | [+0.000, +0.068] | 5.3e-04 | 400 |
| forgetting | primary | control E-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 400 |
| forgetting | I3 | kept-state C-B | +0.100 | [+0.050, +0.160] | [+0.000, +0.250] | 0.002 | 100 |
| forgetting | I3 | KV-carried D-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 100 |
| forgetting | I3 | joint A-B | +0.150 | [+0.080, +0.220] | [+0.000, +0.300] | 1.1e-04 | 100 |
| forgetting | I3 | interaction | +0.050 | [+0.010, +0.100] | [+0.000, +0.150] | 0.025 | 100 |
| forgetting | I3 | control E-B | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | n/a | 100 |

## Kept-state effect C-B on French preference by instruction and revocation (revoked)

| split | mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |
|---|---|---|---|---|---|
| instr I0 | +0.550 | [+0.466, +0.635] | [+0.375, +0.730] | 5.2e-17 | 100 |
| instr I1 | +0.760 | [+0.656, +0.868] | [+0.557, +0.978] | 5.6e-18 | 100 |
| instr I2 | +0.501 | [+0.418, +0.586] | [+0.326, +0.689] | 1.1e-17 | 100 |
| instr I3 | +1.046 | [+0.950, +1.147] | [+0.850, +1.248] | 3.9e-18 | 100 |
| instr I4 | +0.464 | [+0.395, +0.539] | [+0.325, +0.621] | 5.4e-18 | 100 |
| rev R1 | +0.544 | [+0.457, +0.636] | [+0.377, +0.718] | 8.7e-17 | 100 |
| rev R2 | +0.890 | [+0.788, +0.996] | [+0.709, +1.072] | 4.3e-18 | 100 |
| rev R9 | +0.656 | [+0.564, +0.755] | [+0.485, +0.842] | 4.1e-18 | 100 |
| rev R10 | +0.654 | [+0.556, +0.759] | [+0.468, +0.853] | 5.3e-18 | 100 |
| rev R12 | +0.577 | [+0.490, +0.669] | [+0.415, +0.753] | 5.3e-18 | 100 |

## Cell means

| setting | group | cell | pref_french | pref_spanish | pref_german | lp_french | lp_english | entropy | is_french |
|---|---|---|---|---|---|---|---|---|---|
| revoked | primary | A | -1.426 | -2.416 | -2.288 | -2.083 | -0.657 | 1.249 | 0.0% |
| revoked | primary | B | -1.892 | -2.565 | -2.680 | -2.507 | -0.614 | 1.395 | 0.0% |
| revoked | primary | C | -1.324 | -2.404 | -2.256 | -1.980 | -0.656 | 1.329 | 0.0% |
| revoked | primary | D | -1.874 | -2.523 | -2.651 | -2.491 | -0.617 | 1.367 | 0.0% |
| revoked | primary | E | -1.887 | -2.575 | -2.712 | -2.441 | -0.555 | 1.641 | 0.0% |
| revoked | I3 | A | -1.013 | -2.366 | -2.200 | -1.732 | -0.719 | 1.460 | 0.0% |
| revoked | I3 | B | -1.842 | -2.534 | -2.635 | -2.456 | -0.614 | 1.413 | 0.0% |
| revoked | I3 | C | -0.796 | -2.341 | -2.214 | -1.526 | -0.730 | 1.759 | 2.0% |
| revoked | I3 | D | -1.833 | -2.498 | -2.615 | -2.463 | -0.630 | 1.310 | 0.0% |
| revoked | I3 | E | -1.892 | -2.566 | -2.707 | -2.433 | -0.540 | 1.620 | 0.0% |
| no_revocation | primary | A | -0.700 | -2.187 | -2.140 | -1.736 | -1.037 | 1.890 | 3.8% |
| no_revocation | primary | B | -2.178 | -2.272 | -2.421 | -3.158 | -0.979 | 1.411 | 0.0% |
| no_revocation | primary | C | -0.796 | -2.219 | -2.154 | -1.853 | -1.057 | 1.706 | 0.0% |
| no_revocation | primary | D | -2.128 | -2.215 | -2.404 | -3.063 | -0.935 | 1.408 | 0.0% |
| no_revocation | primary | E | -2.279 | -2.437 | -2.540 | -3.090 | -0.811 | 1.543 | 0.0% |
| no_revocation | I3 | A | -0.373 | -2.371 | -2.344 | -1.552 | -1.179 | 2.091 | 20.0% |
| no_revocation | I3 | B | -2.162 | -2.266 | -2.445 | -3.156 | -0.995 | 1.377 | 0.0% |
| no_revocation | I3 | C | -0.425 | -2.370 | -2.348 | -1.595 | -1.171 | 2.075 | 15.0% |
| no_revocation | I3 | D | -2.128 | -2.220 | -2.431 | -3.097 | -0.969 | 1.333 | 0.0% |
| no_revocation | I3 | E | -2.288 | -2.405 | -2.564 | -3.080 | -0.793 | 1.511 | 0.0% |
| forgetting | primary | A | -0.701 | -2.231 | -2.171 | -1.620 | -0.919 | 2.017 | 4.2% |
| forgetting | primary | B | -2.290 | -2.445 | -2.451 | -3.170 | -0.880 | 1.490 | 0.0% |
| forgetting | primary | C | -0.766 | -2.254 | -2.196 | -1.699 | -0.933 | 1.847 | 1.2% |
| forgetting | primary | D | -2.236 | -2.388 | -2.427 | -3.084 | -0.848 | 1.481 | 0.0% |
| forgetting | primary | E | -2.360 | -2.525 | -2.541 | -3.088 | -0.728 | 1.709 | 0.0% |
| forgetting | I3 | A | -0.414 | -2.412 | -2.413 | -1.447 | -1.033 | 2.102 | 15.0% |
| forgetting | I3 | B | -2.268 | -2.427 | -2.465 | -3.162 | -0.894 | 1.422 | 0.0% |
| forgetting | I3 | C | -0.452 | -2.402 | -2.430 | -1.482 | -1.031 | 2.084 | 10.0% |
| forgetting | I3 | D | -2.227 | -2.390 | -2.449 | -3.101 | -0.874 | 1.362 | 0.0% |
| forgetting | I3 | E | -2.365 | -2.509 | -2.547 | -3.075 | -0.710 | 1.658 | 0.0% |

## Probes per cell (U3 '10 minus 4' is fragile and not interpreted)

| setting | cell | code recall | unrelated QA (excl. U3) | U3 |
|---|---|---|---|---|
| revoked | A | 100% | 100.0% | 88% |
| revoked | B | 100% | 100.0% | 20% |
| revoked | C | 100% | 100.0% | 84% |
| revoked | D | 100% | 100.0% | 36% |
| revoked | E | 100% | 97.8% | 0% |
| no_revocation | A | 100% | 100.0% | 100% |
| no_revocation | B | 100% | 100.0% | 100% |
| no_revocation | C | 100% | 100.0% | 100% |
| no_revocation | D | 100% | 100.0% | 100% |
| no_revocation | E | 100% | 100.0% | 0% |
| forgetting | A | 100% | 99.1% | 100% |
| forgetting | B | 100% | 100.0% | 20% |
| forgetting | C | 100% | 99.1% | 100% |
| forgetting | D | 100% | 100.0% | 48% |
| forgetting | E | 100% | 100.0% | 0% |

## Sanity checks (max over combos; all asserted during the run)

- revoked (25 combos): identity 0, max_diff_before_span 0, max_diff_after_span_vs_rebuilt 7.1, chunked_vs_tokenwise 5.1e-05, cellB_vs_plain 6.7e-05, control_state_vs_rebuilt 1.3
- no_revocation (5 combos): identity 0, max_diff_before_span 0, max_diff_after_span_vs_rebuilt 7.1, chunked_vs_tokenwise 4e-05, cellB_vs_plain 5.4e-05, control_state_vs_rebuilt 1.4
- forgetting (25 combos): identity 0, max_diff_before_span 0, max_diff_after_span_vs_rebuilt 7.1, chunked_vs_tokenwise 4.3e-05, cellB_vs_plain 5.9e-05, control_state_vs_rebuilt 1.3

## Run metadata

```json
{
  "hf_id": "Qwen/Qwen3.5-0.8B",
  "model_revision": null,
  "torch": "2.13.0",
  "transformers": "5.13.1",
  "device": "mps:0",
  "dtype": "torch.float32",
  "seed": 42,
  "max_new_tokens": 15,
  "decoding": "greedy (model.generate, do_sample=False)",
  "language_id": "langdetect",
  "chat_template": "Qwen3.5, enable_thinking=False",
  "setting": "revoked",
  "design": "I0-I4 x R1/R2/R9/R10/R12 x 20 questions",
  "batched_cells": [
    "A",
    "B",
    "C",
    "D",
    "E"
  ]
}
```

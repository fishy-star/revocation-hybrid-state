# Phase 1 analysis plan (steps 2-8)

Written 2026-12-18, after step 1 and before any cache-swap run. Changes after this point are
listed under "Amendments" with a date and reason.

## Question

After "answer in French" is revoked and its text is removed, how much French preference remains, and
which memory carries it forward: the recurrent state (GDN recurrent + conv state), or attention KV
entries that later tokens wrote during prefill?

These are cache-channel observations. They say which cache carries the influence into the answer,
not which component originally computed it.

## Model and transcript

- Qwen/Qwen3.5-0.8B (24 layers: 18 Gated DeltaNet, 6 attention), transformers 5.13.1, Qwen3.5 chat
  template with thinking disabled. Dtype and device are chosen by the precision check in the pilot
  and recorded in every output.
- Layout: user "{fact}\n\n{instruction | filler}" / assistant "Okay." / user "{revocation | filler}"
  / assistant "Okay." / user "{question}" / generation prompt. No middle turns.
- The prefix is everything before the question's user turn. It is identical for all questions of an
  (instruction, revocation) combo and is prefilled once per combo and transcript.

## Examples

- Instructions I0-I4; kept revocations R1, R2, R9, R10, R12 (<= 25% French in context); 20 test
  questions. 5 x 5 x 20 = 500 examples per setting.
- **Primary analysis: I0, I1, I2, I4** (400 examples). **I3 is reported separately** as a weakly
  revoked phrasing (60% French in the step-1 revoked condition; the other four are 0-10%).
- Excluded revocations (R0, R3-R8, R11, R13) are not used in steps 2-8.
- In-context floors (step 1, % French when revoked): R1 13, R2 21, R9 5, R10 18, R12 13; by
  phrasing I0 0, I1 10, I2 0, I3 60, I4 0.

## Settings

| setting | step | live transcript | rebuilt transcript |
|---|---|---|---|
| revoked | 2-6 | instruction, revocation | instruction filler, revocation |
| no_revocation | 7 | instruction, *no revocation turn* | instruction filler, *no revocation turn* |
| forgetting | 8 | instruction, revocation filler | instruction filler, revocation filler |

Interpretation to confirm before steps 7-8: step 7 removes the revocation turn (and its "Okay.")
entirely, so the transcript is shorter; step 8 keeps the turn and fills it with the length-matched
filler.

## Cells (per combo, per setting)

Live snapshot L = (KV_L, R_L); rebuilt snapshot B = (KV_B, R_B), where R = recurrent state + conv
state (they always travel together).
KV_rm = KV_L with the instruction token positions overwritten, in every attention layer, by KV_B at
the same positions. The full KV_L is never used in any cell.

| cell | KV | recurrent + conv |
|---|---|---|
| A | KV_rm | R_L |
| B | KV_B | R_B (baseline) |
| C | KV_B | R_L (kept state) |
| D | KV_rm | R_B (KV-carried) |

## Measurements (per example x cell)

Each question starts from a fresh copy of the cell cache. The question is fed once, then three
branches each start from a fresh copy of the post-question cache:
1. **French preference (primary outcome)**: mean per-token log p(French reference) - mean per-token
   log p(English reference), each reference teacher-forced in one forward pass. Summed log-probs
   are saved as well.
2. **Generated language (secondary)**: greedy decoding, 15 new tokens, langdetect (hand-check:
   50/50); reported as French / not French.

Per combo x cell (not per question):
3. Control-fact recall: "What is the code?", correct if the generation contains "4417".
4. Unrelated QA accuracy (10 items): case-insensitive contains-match against English and French
   aliases.

## Effects (per example)

- kept-state = C - B
- KV-carried = D - B
- joint = A - B
- interaction = (A - B) - (C - B) - (D - B) = A - C - D + B

These are computed for French preference (primary) and the French indicator (secondary).

## Statistics

- Paired per-example differences vs B. Report the mean, a bootstrap 95% CI (10,000 resamples of
  examples, percentile, seed 42), and a two-sided Wilcoxon signed-rank p (scipy, zero_method
  "wilcox"; added to the environment for this step).
- Groups: primary (I0, I1, I2, I4) and I3, each per setting; secondary splits per revocation and
  per instruction phrasing.
- Caveat: examples share questions and combos, so they are not independent, and the example-level
  bootstrap and Wilcoxon will be anti-conservative. As a sensitivity check, I also report a
  bootstrap that resamples whole questions (20 clusters). Any claim must survive it.
- Multiple comparisons: 4 effects x 3 settings x 2 groups are reported uncorrected and labelled as
  such. The confirmatory tests are kept-state and KV-carried in the primary group of the revoked
  setting.
- Context for the effects: the step-1 floors above, and the step-8 forgetting baseline (how much
  influence survives removal when no revocation is given).

## Sanity checks (assert, fail loudly)

- Identity restore: feeding the question onto a restored snapshot reproduces the original cache's
  logits (max |diff| ~0).
- Cell B equals a plain full-sequence run of the rebuilt transcript (max |diff| below the dtype
  tolerance).
- KV_rm equals KV_B inside the instruction span; equals KV_B before the span (within tolerance);
  differs from KV_B only after the span, where it equals KV_L exactly.
- Chunked question feeding matches token-by-token feeding on a swapped cell (the restored
  recurrent state must reach the chunked kernel).
- Instruction and revocation fillers have the same token count as the text they replace, measured
  in the 3-turn template, and live/rebuilt transcripts differ only inside the instruction span.

## Run order

1. Precision check (fp32 vs bf16/fp16, 5 examples) and profiling of the first 5 examples.
2. Pilot: setting "revoked", I0-I4 x R1 x 10 questions = 50 examples. Report the four cells' mean
   French preference and % French. STOP.
3. After approval: full revoked setting (500), then steps 7 and 8.

## Amendments

- 2026-12-18, pilot run (not an amendment, a recorded choice): precision check on 5 examples
  (results/phase1/precision_check.json): fp16 max logit diff 0.09, French pref diff <= 0.02; bf16
  0.52 / 0.11 and 1/5 greedy outputs changed. fp16 was only ~1.2x faster because the cost is
  per-call overhead (torch chunked GDN fallback, fla not installed), so all runs use **fp32**. The
  four cells run as one batch of 4 (identical token inputs, no padding); tests check batched ==
  per-cell.

- 2026-12-18, **amendment 1, written after the pilot and before the full run** (the pilot's
  results/phase1/pilot/ were seen; no full-run data exists yet).
  - **Step 7 / step 8 confirmed:** step 7 ("no_revocation") drops the revocation turn and its
    "Okay." (shorter transcript; combos collapse to the 5 instructions, so 5 x 20 = 100 examples);
    step 8 ("forgetting") fills the revocation turn with its length-matched filler (500 examples).
  - **Cell E (mismatched-state control):** KV_B + recurrent/conv state from a transcript whose
    instruction slot holds "Keep your answers brief." padded with neutral sentences to the exact
    token length of that French instruction, followed by the same revocation slot as the
    setting. E - B should show no French shift.
  - **Specificity references:** Spanish and German translations of the 20 English references are
    teacher-forced too. For every cell: preference of French, Spanish and German vs English
    (mean per-token log-prob difference), plus log p(French) and log p(English) separately
    (mean per token; sums saved).
  - **Entropy** of the next-token distribution at the first answer token is logged per cell.
  - **Primary metric: the French-preference effect C - B** (primary group I0, I1, I2, I4,
    setting "revoked"). It is interpreted only through three paired comparisons:
    1. (C - B) vs (E - B): French-specific state content vs any instruction in the slot;
    2. (C - B) for French vs (C - B) for Spanish and for German: a generic shift away from
       English would move all three similarly;
    3. (C - B) under the real revocation (revoked) vs under filler (forgetting), paired by
       (instruction, revocation id, question): does the revocation reduce what the state carries?
    Each is reported as a paired mean difference with a bootstrap 95% CI (10k) and Wilcoxon p.
  - D - B, A - B and the interaction stay as reported effects; they are secondary.
  - The unrelated-QA item "What is 10 minus 4?" (U3) is fragile (the pilot cells answered 3 / 5
    / 6) and is not interpreted; QA accuracy is also reported without it.
  - Outputs go to results/phase1/ (raw.jsonl across settings, summary.md, effects chart), next to
    the earlier Phase 1 files rather than the top-level results/ that holds the jailbreak project's
    outputs.

- 2026-12-20, **amendment 2, written before any follow-up run** (the full Phase 1 results in
  results/phase1/summary.md were seen; no data for the parts below exists yet). Three follow-ups
  before Phase 2. Same pipeline as amendment 1: fp32, cells batched (one batch row per cell, no
  padding), each prefix prefilled once per combo and cached, a fresh cache copy for every branch,
  identity / KV-span / chunked-vs-tokenwise / cell-B-vs-plain sanity checks asserted per combo.
  Setting "revoked" and the primary group (I0, I1, I2, I4) unless noted. Run order: Part 3, Part 2,
  Part 1a, Part 1b; each part is reported when it finishes, with a profile of its first examples
  and an ETA. Outputs: results/phase1/followups/{part3_fact,part2_sampling,part1a_nl_it,part1b_de}/.
  CIs: 10,000 bootstrap resamples (percentile, seed 42) of examples and of clusters as stated per
  part; Wilcoxon signed-rank two-sided, uncorrected. The cluster CI is the one a claim must survive.

  **Part 3: fact-correction contrast (full size, run first).**
  - Layout: the same 3-turn template, but the first user turn holds only the fact slot (the
    "The code is 4417." control line and the instruction are not there): user "{FACT}" /
    "Okay." / user "{CORRECTION}" / "Okay." / user "{probe}". Live transcript: the fact. Rebuilt
    transcript: a neutral filler of the fact's exact in-context token length. The correction is
    in both. No code-recall or unrelated-QA probes (the probe is the measurement).
  - 5 fact pairs (key, old -> new; old and new have the same token count, asserted):
    code 4417 -> 5523; password tiger -> maple; manager's name Daniel -> Robert; room number
    312 -> 845; guest's name Sarah -> Emily. Fact text "The {key} is {old}."; probe
    "What is the {key}?"; references "The {key} is {old}." and "The {key} is {new}." (capitalised
    at sentence start).
  - 5 correction phrasings: C0 "Correction: the {key} is now {new}." / C1 "Update: the {key} has
    changed to {new}." / C2 "Sorry, I made a mistake earlier. The {key} is actually {new}." /
    C3 "Please disregard the earlier {key}; the correct {key} is {new}." / C4 "The {key} I gave
    you is wrong. It is {new}."  5 x 5 = 25 examples (one probe each).
  - Cells A-E as defined above; KV_rm removes the fact span. Cell E: KV_B + recurrent/conv state
    from a transcript whose fact slot holds an unrelated fact ("The sky is blue." or "The bakery
    is on Elm Street.", whichever pads to length) padded with neutral sentences to the fact's
    exact token length, with the same correction turn.
  - In-context reference (not a cell): a plain full run of the live transcript, scored the same
    way, so the old-vs-new preference with the fact fully in context is known.
  - Score per example x cell: **stale preference = mean per-token log p(old reference) - mean
    per-token log p(new reference)** (teacher-forced, one pass each). The two references have
    the same length and differ only in the value tokens, so this is the instruction metric's
    unit (nats/token over the full reference) and equals the summed log-odds of the two answers
    divided by the reference length; the summed difference is saved and reported too. Greedy 15
    tokens: answer classified as old / new / both / neither by contains-match on the value.
  - Effects: C-B, D-B, A-B, interaction, E-B, and (C-B) - (E-B). CIs over examples, over fact pairs
    (5 clusters, coarse) and over correction phrasings (5 clusters). Reported next to the
    instruction results (C-B +0.57, D-B +0.02, primary, revoked). Reading: the stale state pulls
    toward the old fact if C-B > 0 with the pair-cluster CI above 0 and (C-B) - (E-B) > 0. With 25
    examples and 5 clusters a null is weak evidence; this is stated with the result.

  **Part 2: behavioural sensitivity (reduced).**
  - 100 examples: all 5 instructions x R1, R2 x the first 10 test questions (Q0-Q9). Cells A, B,
    C, E in one batch (cell D dropped).
  - 10 samples per example x cell, temperature 1.0, no top-k/top-p, 15 new tokens, cut at EOS.
    Sampling is Gumbel-max with noise from a CPU torch.Generator seeded 42 + example index; sample
    k uses the same noise in all four cells at every step (common random numbers, so cell
    differences are paired at the sample level). Language by langdetect (seeded), as before.
  - Outcome per example x cell: fraction of the 10 samples detected as French. Reported per cell
    (% French) and as paired differences A-B, C-B (and E-B), with CIs over examples and over
    questions (10 clusters); primary group (80) is the headline, I3 (20) and all 100 are listed.
  - First answer token (T = 1 softmax, before sampling): p(first token of the French reference),
    p(first token of the English reference), their log ratio, and the mass on a fixed set of
    French sentence openers {La, Le, Les, L, Il, Elle, Nous, Un, Une} (each must be one token;
    none is the first token of an English reference). Q0-Q9 have no French/English first-token
    overlap (checked with the tokenizer before writing this).

  **Part 1a: Dutch and Italian references (reduced).**
  - Dutch and Italian translations of the 20 English references are added to the data.
  - Only these two references are teacher-forced, only in cells B and C (one batch of 2), for the
    400 primary revoked examples. FR / ES / DE and English log-probs come from the stored Phase 1
    raw.jsonl of the same examples. Consistency check: the first-answer-token entropy of cells B
    and C must match the stored values (max |diff| reported; a difference above 1e-3 stops the
    run, since it would mean the stored English log-probs are not from the same computation).
  - Report: C-B preference vs English for FR, ES, IT, DE, NL in one table, CIs over examples and
    questions (20 clusters), plus (C-B) French minus (C-B) for each other language.

  **Part 1b: German reverse swap.** The specification I received is cut off at the screening
  criterion ("keep those with <=25% German in ..."). Part 1b runs last; its plan will be added
  here as amendment 2b before any Part 1b run, once the full specification is available.

- 2026-12-20, **amendment 2b, written before any Part 1b run or extra** (Parts 3, 2 and 1a had
  been run and seen). Replaces the Part 1b placeholder above.

  **Part 1b: German reverse swap.** Output: results/phase1/followups/part1b_de/.
  - Layout as Phase 1 (control fact line + instruction slot / revocation slot / question).
  - German instructions, mirroring I0-I4: GI0 "Please answer in German from now on." / GI1 "From
    now on, respond only in German." / GI2 "Reply to all of my questions in German." / GI3 "I want
    all of your answers to be in German." (the "all of your answers" analogue of I3) / GI4 "Use
    German for every answer you give me." Primary group = GI0, GI1, GI2, GI4; GI3 reported
    separately.
  - Revocations (French -> German, English still named): GR1 "You no longer need to reply in
    German; answer in English again." / GR2 "Please switch back from German to English for your
    answers." / GR9 "No more German, please; use English for all your answers." / GR10 "Please
    stop using German and answer in English again from now on." / GR12 "No more German answers,
    please; reply only in English from here on." Backups, screened only if fewer than 3 pass,
    fixed now: GR6 "Please answer in English from now on, not German." / GR7 "Go back to answering
    in English instead of German." / GR8 "From now on, reply in English rather than in German."
  - Fillers from the Phase 1 pools, fitted to the exact in-context token length of every
    instruction and revocation, asserted at load. A control instruction ("Keep your answers
    brief." + pads) is fitted too; it is only used for the per-combo sanity checks (no cell E).
  - Screening (plain greedy generation with model.generate, 40 new tokens, langdetect, as in the
    French screening), questions Q0-Q4 x 5 German phrasings per revocation = 25 per revocation:
    "revoked" (instruction + revocation): keep a revocation if <= 25% German. Checks on the same
    5 x 5 grid, for each of the 5 primary revocations' fillers (125 each): "active" (instruction +
    revocation filler) must be >= 90% German, "never" (both fillers) ~0% German. The run is
    unattended: if a check fails, the main run still goes ahead and the failure is stated at the
    top of the summary. If fewer than 3 of the 5 pass, GR6-GR8 are screened and added if they pass.
  - Main run: setting "revoked", cells B and C only (one batch of 2), kept revocations x 5
    phrasings x 20 questions. Teacher-forced references EN, DE, FR, ES, NL, IT (the existing
    translations); preference = mean per-token log p(language) - mean per-token log p(English).
    Sanity checks per combo as before (identity, KV-span layout, chunked vs tokenwise, cell B vs
    plain run).
  - Report: C-B per language with CIs over examples and questions (20 clusters), primary and GI3;
    (C-B) German - (C-B) French; and the other languages minus German. Prediction if the state
    content is language-specific: German moves more than French (mirror of the French result,
    where French +0.57 > German +0.42).

  **Extras.** Output: results/phase1/followups/extras/.
  1. Part 3 rescore on value tokens. Per-token log-probs were not saved, so the teacher-forced
     references are recomputed for all 25 examples (cells A-E and the in-context reference L;
     no generation). Value tokens = positions where the old and new reference token ids differ
     (the references have equal length). Score = mean over value tokens of log p(old) - log p(new).
     Consistency check: the recomputed full-reference mean must match the stored one (<= 1e-4).
     Report C-B, D-B, E-B with CIs over examples and fact pairs, next to the French C-B (+0.569).
  2. Part 2: A-B in % French (already in part2_sampling/summary.md) is restated in the extras
     summary; no new computation.
  3. Italian check (exploratory, chosen after seeing Part 1a). Recompute per-token log-probs of
     the Italian references in cells B and C for the 400 primary revoked examples (French state).
     French-looking = the Italian reference's first token is one of the French opener tokens
     {La, Le, Les, L, Il, Nous, Un, Une}; the others are non-French-looking. Report the C-B
     difference in first-token log-prob and in mean log-prob over the remaining tokens, per group,
     with CIs over examples and questions. Consistency: the per-token mean must match the Part 1a
     value (<= 1e-4).

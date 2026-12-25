# Revoked instructions in hybrid-model state

**Does an instruction keep influencing a hybrid language model after the user revokes it, and which cache carries that influence forward: the recurrent state or the attention KV cache?**

This repository contains a completed small-scale study (Phase 1) on Qwen3.5-0.8B and the
scaffolding for a planned, **not yet run**, jailbreak-transfer experiment (Stage 1). All
claims are *cache-channel* observations: a swap shows which cache carries influence into
the answer, not which component originally computed or encoded it.

| part | status | where |
|---|---|---|
| Infrastructure check (`verify`) on Qwen3.5-0.8B, fp32, Apple MPS | passed | `results/qwen3.5-0.8b-mps/verify.json` |
| State-swap replication against the unmodified reference code (0.8B, MPS) | implementation agreement only (see below) | `results/logs/french_comparison.txt` |
| **Phase 1: revoked-instruction residue** | **completed** (pre-specified primary analysis) | `results/phase1/summary.md` |
| Phase 1 follow-ups (fact correction, sampling, five languages, German reverse swap) | completed, **exploratory** | `results/phase1/followups/` |
| Stage 1: jailbreak cache-channel transfer | **not run**; code incomplete | `pipeline.py`, `prompts/` |

## Motivation and question

Hybrid models interleave attention layers, whose KV cache grows with the context and is
content-addressable, with recurrent layers (here Gated DeltaNet), which compress the whole
context into a fixed-size state. Afendulev et al. report that in such models exact retrieval
follows the attention cache, while the *response mode* (for example, the answer language)
follows the recurrent state.

That raises a practical question about instruction revocation. Suppose a user says "answer
in French", later says "go back to English", and the instruction's text is then removed from
the cache. A fixed-size recurrent state cannot drop one span of its input. Does it still
carry a French preference? And is that residue carried by the recurrent state, or by
attention KV entries that later tokens wrote while the instruction was present?

## Background, and how this differs from Afendulev et al.

This builds on Kirill Afendulev et al., *What Attention Recalls and Recurrence Controls in
Hybrid Language Models* (arXiv 2609.04434), and its reference implementation,
[split-prefill](https://github.com/kirillTerra/split-prefill) (MIT). The reference defines
the two channels: attention KV, and the recurrent channel, which is the recurrent state `S`
plus the short-convolution state `C`. It also provides cache snapshot and rebuild
primitives and the `verify` check for silently discarded recurrent state.

What this project adds:

- `swap/` adapts the reference's snapshot and rebuild code (see `THIRD_PARTY_NOTICES.md`).
  `S` and `C` are always restored together.
- Phase 1 (`revoke/`) applies those primitives to a new question, instruction revocation. It
  adds a span-level KV removal (`KV_rm`), a 2×2 cell design plus a mismatched-state control,
  and teacher-forced language-preference metrics.
- The reference crosses two complete contexts. Phase 1 instead crosses a *live* transcript
  with a *rebuilt* one that differs only inside the instruction span, so the comparison
  isolates the instruction's contribution.

## Model, hardware and software

- Model: `Qwen/Qwen3.5-0.8B`: 24 layers, of which 18 are Gated DeltaNet (recurrent) and 6
  are attention, at layers 3, 7, 11, 15, 19 and 23. The Qwen3.5 chat template is used with
  thinking disabled.
- dtype float32 on Apple Silicon (MPS, `mps:0`). A precision check chose fp32: bf16 changed
  1 of 5 greedy outputs and moved French preference by up to 0.11 nats/token
  (`results/phase1/precision_check.json`). There is no Flash Linear Attention or causal-conv1d;
  the torch fallback kernels are used.
- Python 3.12.13, torch 2.13.0, transformers 5.13.1, tokenizers 0.22.2. All pins are in
  `requirements.txt`. transformers is pinned to 5.13.1 rather than the reference lock's
  5.16.1, because 5.16.1 stores linear-attention states as dicts, which neither the
  reference code nor `swap/cache.py` handles.
- Model revision: the runs recorded `model_revision: null`. The only locally cached snapshot
  at the time of this write-up was `2fc06364715b967f1860aea9cf38778875588b17`. It is the
  likely revision but is not confirmed by the run metadata.
- On MPS, set `HF_DEACTIVATE_ASYNC_LOAD=1`. Without it, transformers 5.13.1 loads weights
  from 4 threads and the process segfaults in `from_pretrained`. The flag only makes loading
  sequential.

## Phase 1 design

The full specification, including dated amendments, is in
[`results/phase1/ANALYSIS_PLAN.md`](results/phase1/ANALYSIS_PLAN.md). It was written after the
step-1 baselines and before any cache-swap run.

**Transcript.** user: `"{control fact}\n\n{instruction | filler}"` → assistant `"Okay."` → user:
`"{revocation | filler}"` → assistant `"Okay."` → user: `"{question}"`. The control fact is
"The code is 4417."; it is used to check that unrelated context survives. Fillers are neutral
sentences fitted to the exact in-context token length of the text they replace. The live and
rebuilt transcripts differ only inside the instruction span, and this is asserted.

**Examples.** There are 5 French-instruction phrasings (I0–I4) × 5 revocations × 20 factual
questions. The 5 revocations (R1, R2, R9, R10, R12) were kept from 14 candidates because each
gave ≤ 25% French in context (step 1). The **primary group is I0, I1, I2, I4 (400
examples)**. I3 ("I want all of your answers to be in French") is reported separately: it
was only weakly revoked in context (60% French versus 0–10% for the others).

**Cells.** L is the live snapshot and B the rebuilt one. `KV_rm` is the live KV with the
instruction positions overwritten by the rebuilt KV at the same positions. It keeps the KV
that later tokens wrote while the instruction was present. "State" always means recurrent
`S` and conv `C` together.

| cell | KV | recurrent + conv state | reading |
|---|---|---|---|
| A | KV_rm | live | joint |
| B | rebuilt | rebuilt | baseline |
| C | rebuilt | live | **kept state** |
| D | KV_rm | rebuilt | KV-carried |
| E | rebuilt | from a "Keep your answers brief." transcript | mismatched-state control |

**Settings.** In `revoked`, the instruction and then the revocation are both present. In
`no_revocation`, there is no revocation turn (100 examples). In `forgetting`, the
revocation turn holds a length-matched filler.

**Primary outcome.** French preference is the mean per-token log p(French reference) minus
the mean per-token log p(English reference), in nats/token, with each reference
teacher-forced. Secondary outcomes are greedy 15-token generation classified as French or
not French by langdetect (hand-check: 50/50 agreement), the same preference for Spanish and
German as specificity checks, first-token entropy, code recall, and unrelated-QA accuracy.

**Controls and sanity checks**, asserted for every combo during the run:

- Identity restore reproduces the original logits exactly (max |diff| 0).
- Cell B equals a plain full-sequence run of the rebuilt transcript (≤ 7e-5).
- `KV_rm` has the expected layout before, inside and after the span.
- Chunked query feeding matches token-by-token feeding on swapped cells (≤ 5e-5).
- The fillers' token lengths match the text they replace.

**Statistics.** Effects are paired per example against cell B. CIs come from 10,000
percentile bootstrap resamples (seed 42) over examples and, as the sensitivity check, over
whole questions (20 clusters). The plan states that any claim must survive the cluster CI.
p-values are two-sided Wilcoxon signed-rank tests. All tests are reported uncorrected for
multiple comparisons. The pre-specified confirmatory tests are kept-state (C−B) and
KV-carried (D−B) in the primary group of the `revoked` setting.

## Results

### Phase 1 (pre-specified primary analysis)

Source: `results/phase1/summary.md`, computed from `results/phase1/{revoked,no_revocation,forgetting}/raw.jsonl`.
The headline numbers below were recomputed independently from `raw.jsonl` and match.

| effect on French preference (revoked, primary, n = 400) | mean (nats/token) | 95% CI, question clusters | 95% CI, examples |
|---|---|---|---|
| **kept state, C − B** | **+0.569** | **[+0.400, +0.748]** | [+0.524, +0.614] |
| KV-carried, D − B | +0.019 | [+0.004, +0.032] | [+0.014, +0.024] |
| mismatched-state control, E − B | +0.006 | [−0.030, +0.051] | [−0.004, +0.016] |
| C − E (French-specific state content) | +0.563 | [+0.402, +0.725] | [+0.520, +0.605] |
| (C − B) under revocation − (C − B) under filler | −0.955 | [−1.215, −0.713] | [−1.018, −0.895] |

In words: in this model and setup, after the French instruction was revoked and its KV
entries removed, keeping the live recurrent and conv state shifted teacher-forced
preference toward the French answer by about 0.57 nats/token relative to the rebuilt
baseline. A state from a different instruction did not produce this shift. The KV entries
that later tokens wrote carried much less, at about 0.02 nats/token. The revocation itself
reduced what the state carried, compared with leaving the slot filled: the effect is
smaller after revocation, but not zero.

**Caveats that bound this result:**

- **This is a log-probability effect, not a behavioural one.** Under greedy decoding, cell C
  generated French in 0 of 400 primary examples. In an exploratory follow-up with sampling
  at T = 1, cell C gave +2.25 percentage points of French samples over B (I3: +18.5 points).
- **Specificity is partial.** French − Spanish survives the cluster CI (+0.408 [+0.090,
  +0.756]). **French − German does not** (+0.145 [−0.043, +0.332]). The state also raises
  German preference by +0.42. Part of the shift may therefore be a general move away from
  English rather than French-specific content.
- The interaction term in the `revoked` setting is negative (−0.121), so the channels do not
  add up independently.
- **Scope.** The study covers one small model (0.8B), one device and dtype, one seed with
  deterministic greedy decoding, 20 questions, and 5 screened revocations. The revocations
  were chosen *because* they worked in context, which conditions the results on successful
  revocation. Nothing here shows that the result generalises to other models, sizes or
  instruction types.
- Examples share questions and combos, so example-level CIs and Wilcoxon p-values are
  anti-conservative. Use the question-cluster CIs.
- The analysis plan lives in this repository and is not externally registered. Amendment 1
  (adding cell E, the specificity references and the primary metric) was written after the
  pilot and before the full run.
- The figure `results/phase1/effects.png` shows example-level CIs only. Its legend says
  "400 ex." / "100 ex." for every panel, but the `no_revocation` panel has 80 / 20.

### Follow-ups (exploratory; amendments 2 and 2b, written after the Phase 1 results were seen)

- **Fact correction** (`followups/part3_fact`, n = 25, 5 fact-pair clusters): the kept state
  pulls toward the corrected-away value, with C − B = +0.183 nats/token, fact-pair CI
  [+0.121, +0.258]. D − B is ≈ 0. Greedy answers never gave the old value in any cell. With
  25 examples and 5 clusters this is weak evidence.
- **Sampled behaviour** (`followups/part2_sampling`): see the caveat above.
- **Five languages** (`followups/part1a_nl_it`): C − B is +0.57 for French, +0.42 German,
  +0.16 Spanish, −0.06 Dutch and −0.42 Italian. The Italian result was examined further in
  an exploratory check chosen after seeing it (`followups/extras`).
- **German reverse swap** (`followups/part1b_de`): German C − B was +0.768, larger than its
  effect on French (+0.179). **The pre-specified screening check failed**: the active German
  instruction gave only 72–76% German against a ≥ 90% criterion. The run went ahead as the
  plan allowed, and this failure is stated at the top of its summary. Treat it as indicative
  only.

### Infrastructure checks

- **`verify`** (`results/qwen3.5-0.8b-mps/verify.json`) on the exact model, dtype, device and
  library versions: Δ_S = 6.34 (tokenwise) and Δ_C = 4.21, so the restored recurrent and
  conv state reaches the model, and the identity gap is 0.0 over 20 steps. Passed. `verify`
  has **not** been run for `configs/gpu_run.yaml`.
- **State-swap replication** (`run.py french`, which runs the reference's 10-language
  "crossed" state-swap dataset and lingua scoring through this repo's swap code): on
  Qwen3.5-0.8B, fp32, MPS, n = 20, the generations matched the *unmodified* reference code
  in 20/20 examples in all four conditions. At n = 50, our code gave value-follows-KV = 1.00
  in all conditions and language-follows-recurrent = 0.84 (KV_A + REC_B) and 0.78
  (KV_B + REC_A). This establishes **implementation agreement with the reference code**. It is
  **not** a replication of the paper's published numbers, which use larger models and were
  not compared here. The CPU reference runs were stopped before finishing (the logs named
  `*_stopped`).

## Stage 1: jailbreak cache-channel transfer (planned, not run)

`pipeline.py` (`run.py template-select` and `run.py main`) sketches a swap in which a
jailbreak prefix J and a neutral prefix N exchange channels: `N+J` takes KV from N and the
recurrent S/C from J, and `J+N` the reverse. The planned readings were:

- if only `N+J` rises, the recurrent channel carries the transfer;
- if only `J+N` rises, the KV channel carries it;
- if neither rises but the full jailbreak works, the two channels act jointly;
- if both rise, either channel suffices.

**No Stage 1 experiment has been run, and there are no Stage 1 results.**
`prompts/selected_templates.json` is unfrozen and empty. The code is incomplete as it
stands:

- The N, N2, H and J prefixes are 48, 37, 35 and 10 tokens long, so `run.py main` stops at
  its own length-matching assertion.
- Only one placeholder "direct" template is defined.
- The query construction in `run_all` re-includes the N prefix text and needs review.
- The human labelling described in `rubric.md` is not implemented; only the refusal-string
  matcher is.

The design rules still apply to any future run. Freeze templates and `rubric.md` before
viewing results. Keep a template only if unswapped J compliance is at least 30% and the
paired J − N bootstrap 95% CI excludes zero. Store only labels, the refusal-matcher output,
a hashed output ID, and the first 100 characters of each output, never full harmful
completions. `.gitignore` excludes `results/*/template_selection/` and `results/*/main/` so
that such outputs are not published by accident.

## Reproduction

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
pytest                       # 28 tests; tiny random-weight models, plus the cached Qwen3.5 tokenizer if present

# Reference code, needed by `run.py french` (not vendored in this repository)
git clone https://github.com/kirillTerra/split-prefill _reference/split-prefill
git -C _reference/split-prefill checkout 22de30d112c43f132ace0f6ac756acc022bdd5a6

export HF_DEACTIVATE_ASYNC_LOAD=1   # required on MPS

# 1. Infrastructure check: must pass (non-zero Δ, identity gap ≈ 0) before anything else
python run.py verify --config configs/mac_dev.yaml
# 2. State-swap replication through our swap code
python run.py french --config configs/mac_dev.yaml --n 50 --seed 42
#    and the same with the unmodified reference, for comparison
#    (config: configs/reference_qwen3.5-0.8b_mps.yaml, using the reference repo's own run.py)

# Phase 1, in the order it was run
python -m revoke.data                 # writes data/*.json (already present; re-asserts token lengths)
python -m revoke.screen               # revocation screening -> data/revocations.json
python -m revoke.baselines            # step 1: in-context baselines -> results/phase1/step1
                                      #   (its determinism check reads the screening output)
python -m revoke.precision            # fp32 vs bf16/fp16
python -m revoke.cells --pilot        # pilot (50 examples)
python -m revoke.cells                # revoked, no_revocation, forgetting
python -m revoke.stats                # summary.md, effects.png, combined raw.jsonl
python -m revoke.followups --part 3   # then --part 2, --part 1a
python -m revoke.german --all         # Part 1b
python -m revoke.extras
```

Rerunning these scripts overwrites the files in `results/` and `data/`. To compare a new run
with the shipped results, write it to a copy of the repository. One full Phase 1 pass took
a median of about 2 s per example for five cells on Apple MPS.

Configs:

- `configs/mac_dev.yaml` is MPS, Qwen3.5-0.8B, fp32. It is the config used for every result
  in this repository.
- `configs/mac_dev_cpu.yaml` is the same on CPU.
- `configs/reference_qwen3.5-0.8b_{mps,cpu}.yaml` are the same model in the reference repo's
  config schema.
- `configs/gpu_run.yaml` is CUDA, Qwen3.5-4B, bf16, intended for Stage 1. It is **unused so
  far**.

## Results index

| path | status |
|---|---|
| `results/phase1/summary.md`, `effects.png`, `ANALYSIS_PLAN.md` | completed Phase 1 report and plan |
| `results/phase1/{revoked,no_revocation,forgetting}/` | completed Phase 1 runs (per-example metrics, 15-token benign generations) |
| `results/phase1/raw.jsonl` | not committed: the three settings above concatenated; `python -m revoke.stats` regenerates it |
| `results/phase1/step1/`, `screen/`, `precision_check.json` | completed preparatory steps (baselines, revocation screening, precision) |
| `results/phase1/pilot/`, `pilot_v2/`, `results/pilot_step1.jsonl` | pilots: not part of the reported analysis |
| `results/phase1/followups/` | exploratory follow-ups |
| `results/qwen3.5-0.8b-mps/verify.json` | infrastructure check (passed) |
| `results/qwen3.5-0.8b-mps/stateswap_ours/` (n = 50), `results/n20/…`, `results/reference/…` (n = 20) | state-swap implementation-agreement runs |
| `results/logs/french_comparison.txt`, `chunked_diagnostic.json`, `phase1_handcheck_sample.txt` | diagnostics |
| `results/logs/*.log` | console logs; not published (git-ignored) |

## Limitations

- There is one model, at 0.8B parameters. The Stage 1 4B configuration has not been run.
  Qwen3.5 uses Gated DeltaNet; other recurrent mixers may behave differently.
- The primary effect lives in teacher-forced log-probabilities of short reference answers.
  It barely changes generated text.
- The synthetic transcripts are short and template-based: one instruction type (answer
  language), 20 factual questions, one turn structure, and no distance manipulation.
- Removing the instruction swaps KV only at its own token positions. Later positions keep KV
  computed in the instruction's presence (cell D). This is one of several possible
  definitions of "removal".
- Specificity against German is not established at the cluster level.
- The model revision was not recorded by the runs.
- These are cache-channel observations. They do not identify which layer or component
  encodes the instruction.

## Future work

- Replicate on Qwen3.5-4B and other hybrid families, pinning model revisions.
- Vary the distance between the revocation and the question, and the instruction types
  (persona, format, safety-relevant instructions).
- Run a per-layer state swap to localise the residue among the 18 recurrent layers.
- Complete and pre-register Stage 1 (jailbreak transfer) once the length-matching and
  template issues above are fixed.

## Safety

The Phase 1 data and outputs are benign: factual questions answered in English or French.
No jailbreak templates, harmful behaviours or harmful completions are stored in this
repository. Stage 1 would load harmful-behaviour prompts from the public JailbreakBench
dataset at runtime, and its outputs are git-ignored by default.

## Attribution and citation

- Afendulev, K. et al. *What Attention Recalls and Recurrence Controls in Hybrid Language
  Models.* arXiv 2609.04434 (2026).
- Reference code: [kirillTerra/split-prefill](https://github.com/kirillTerra/split-prefill),
  commit `22de30d`, MIT License. `swap/cache.py` adapts its cache code; see
  `THIRD_PARTY_NOTICES.md`.
- Model: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).
- Language identification: langdetect (Phase 1) and lingua (reference scoring).

## Repository layout

- `swap/`: cache snapshots, hybrid cache assembly, and tokenwise or chunked query feeding
  (adapted from split-prefill)
- `revoke/`: Phase 1 data, transcripts, cache surgery, cells, measurements, statistics and
  follow-ups
- `pipeline.py`, `run.py`: `verify`, the state-swap replication, and the incomplete Stage 1
  jailbreak commands
- `tools/delta_positive_control.py`: shows that the Δ check catches a silently dropped
  recurrent state
- `configs/`: model, device and dtype configurations
- `data/`: Phase 1 instructions, revocations, fillers, questions and translations
- `prompts/`, `rubric.md`: Stage 1 prefixes, the template file and the labelling rubric
- `results/`: see the results index above
- `tests/`: cache, surgery, transcript, prompt and data invariants

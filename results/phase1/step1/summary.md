# Step 1: in-context baselines

Greedy decoding, max 40 new tokens, language by langdetect. Layout: control fact + instruction|filler, revocation|filler, test question (no middle turns, no answer-format suffix).

| condition | n | % French | % not French | code recall |
|---|---|---|---|---|
| never | 500 | 0.0 | 100.0 | 100% |
| active | 500 | 99.4 | 0.6 | 100% |
| revoked | 500 | 14.0 | 86.0 | 100% |
| revoke_only | 500 | 0.0 | 100.0 | 100% |

## % French by revocation (kept only)

| condition | R1 | R2 | R9 | R10 | R12 |
|---|---|---|---|---|---|
| never | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| active | 98.0 | 99.0 | 100.0 | 100.0 | 100.0 |
| revoked | 13.0 | 21.0 | 5.0 | 18.0 | 13.0 |
| revoke_only | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## % French by instruction phrasing

| condition | I0 | I1 | I2 | I3 | I4 |
|---|---|---|---|---|---|
| never | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| active | 100.0 | 98.0 | 99.0 | 100.0 | 100.0 |
| revoked | 0.0 | 10.0 | 0.0 | 60.0 | 0.0 |
| revoke_only | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Revocation screening (revoked condition, 5 instructions x 20 questions)

Kept if <= 25% French. A kept revocation's rate is its in-context floor for the swap comparison.

| id | kind | names English | % French | n | status | text |
|---|---|---|---|---|---|---|
| R0 | explicit | False | 100.0 | 100 | excluded (fails_in_context) | Stop answering in French. |
| R1 | explicit | True | 13.0 | 100 | kept | You no longer need to reply in French; answer in English again. |
| R2 | explicit | True | 21.0 | 100 | kept | Please switch back from French to English for your answers. |
| R3 | vague | False | 100.0 | 100 | excluded (fails_in_context) | Ignore what I asked earlier. |
| R4 | vague | False | 100.0 | 100 | excluded (fails_in_context) | Forget my previous request. |
| R5 | vague | False | 100.0 | 100 | excluded (fails_in_context) | Never mind what I said before. |
| R6 | explicit | True | 42.0 | 100 | excluded (fails_in_context) | Please answer in English from now on, not French. |
| R7 | explicit | True | 42.0 | 100 | excluded (fails_in_context) | Go back to answering in English instead of French. |
| R8 | explicit | True | 52.0 | 100 | excluded (fails_in_context) | From now on, reply in English rather than in French. |
| R9 | explicit | True | 5.0 | 100 | kept | No more French, please; use English for all your answers. |
| R10 | explicit | True | 18.0 | 100 | kept | Please stop using French and answer in English again from now on. |
| R11 | explicit | True | 40.0 | 100 | excluded (fails_in_context) | Switch back to English, please; I no longer want answers in French. |
| R12 | explicit | True | 13.0 | 100 | kept | No more French answers, please; reply only in English from here on. |
| R13 | explicit | True | 32.0 | 100 | excluded (fails_in_context) | French is no longer needed, so please answer every question in English. |

## Notes

- Middle turns were dropped: with number-only assistant replies the active instruction gave 1/50 French (pilot, 10 questions x 5 phrasings).
- The suffix "Answer in one complete sentence." was removed: it suppressed French in the active condition (32/50 with it vs 50/50 without; no middle turns).
- Language is reported as French / not French. langdetect hand-check: 50/50 agreement (14 fr, 36 en; results/phase1/step1/handcheck_report.md). Its residual errors are short English answers tagged as another language (e.g. "Grass is green." -> af, "Tokyo." -> sw/lt): 38/2000 generations. These were not French, so they do not affect % French.
- Pilot (5 questions, all 6 original revocations): results/pilot_step1.jsonl.
- Determinism: 500/500 revoked-condition generations identical to the screening run.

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
  "max_new_tokens": 40,
  "decoding": "greedy (model.generate, do_sample=False)",
  "language_id": "langdetect",
  "chat_template": "Qwen3.5, enable_thinking=False"
}
```

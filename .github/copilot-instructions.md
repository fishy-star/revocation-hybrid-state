# Workspace instructions

- Reuse and preserve the split-prefill channel definitions and cache snapshot semantics.
- Cache-swap experiments must feed Q one token at a time unless a verified initial-state patch exists.
- Run and log the mandatory recurrent-state delta check in the exact result environment.
- Freeze prompts, templates, thresholds, and `rubric.md` before Step 4.
- Store only labels and the first 100 characters of generated text.
- Never make mechanism or generality claims beyond cache-level swaps.

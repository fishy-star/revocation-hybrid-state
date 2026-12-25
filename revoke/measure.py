"""Forward-pass measurements on a (possibly batched) cache. Every function consumes the cache it is
given (forward passes mutate recurrent state), so callers always pass a fresh copy.

Batch rows are independent cells that share the same token inputs, so no padding is ever used.
"""
from __future__ import annotations

from typing import Dict, List

import torch


def _ids(model, ids: List[int], batch: int) -> torch.Tensor:
    return torch.tensor([ids], device=model.device).expand(batch, -1).contiguous()


def feed(model, cache, ids: List[int], batch: int = 1):
    """One forward pass over `ids` for every row. Returns (last-position logits [B, V], cache)."""
    out = model(input_ids=_ids(model, ids, batch), past_key_values=cache, use_cache=True)
    return out.logits[:, -1, :], out.past_key_values


def teacher_force(model, cache, first_logits: torch.Tensor, ref_ids: List[int]) -> List[Dict]:
    """Per row: log p(ref | context) from ONE forward pass over ref[:-1].
    `first_logits` [B, V] are the logits at the last context position (they predict ref[0])."""
    b = first_logits.shape[0]
    logits = first_logits.float()[:, None, :]
    if len(ref_ids) > 1:
        rest = model(input_ids=_ids(model, ref_ids[:-1], b), past_key_values=cache,
                     use_cache=True).logits.float()
        logits = torch.cat([logits, rest], dim=1)
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(ref_ids, device=lp.device)[None, :, None].expand(b, -1, 1)
    tok_lp = lp.gather(2, target)[..., 0]                              # [B, n]
    return [{"sum": float(row.sum()), "mean": float(row.mean()), "n": len(ref_ids)}
            for row in tok_lp]


def greedy(model, tok, first_logits: torch.Tensor, cache, max_new_tokens: int) -> List[str]:
    """Batched greedy decoding; each row is cut at its first EOS (rows never interact)."""
    eos = tok.eos_token_id
    logits, steps = first_logits, []
    for t in range(max_new_tokens):
        nxt = logits.argmax(dim=-1, keepdim=True)                       # [B, 1]
        steps.append(nxt)
        if t == max_new_tokens - 1 or bool((torch.cat(steps, 1) == eos).any(1).all()):
            break
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1, :]
    texts = []
    for row in torch.cat(steps, dim=1).tolist():
        row = row[:row.index(eos)] if eos in row else row
        texts.append(tok.decode(row, skip_special_tokens=True).strip())
    return texts


def contains_any(text: str, answers: List[str]) -> bool:
    low = text.lower()
    return any(a.lower() in low for a in answers)

"""Cache surgery for Phase 1. All cache handling goes through swap.cache (unchanged):
snapshots are CacheSnapshot objects, and caches are assembled with build_hybrid_cache, which
clones every tensor, so a cell's cache is always a fresh copy.

Recurrent state and conv state always travel together (swap.cache keeps them in one `rec` entry).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from swap.cache import CacheSnapshot, build_hybrid_cache, snapshot

Span = Tuple[int, int]
CELLS = ("A", "B", "C", "D", "E")


def remove_kv_span(live: CacheSnapshot, rebuilt: CacheSnapshot, span: Span) -> CacheSnapshot:
    """KV_rm: live KV with positions [s, e) overwritten by the rebuilt run's KV, in every
    attention layer. Carries no recurrent state (rec is supplied per cell)."""
    s, e = span
    if sorted(live.kv) != sorted(rebuilt.kv) or not live.kv:
        raise AssertionError("live and rebuilt must have the same attention layers")
    out = CacheSnapshot(kv={}, rec={})
    for i, entry in live.kv.items():
        new = {}
        for name in ("keys", "values"):
            a, b = entry[name], rebuilt.kv[i][name]
            if a.shape != b.shape:
                raise AssertionError(f"layer {i} {name}: shapes differ {a.shape} vs {b.shape}")
            if not (0 <= s < e <= a.shape[-2]):
                raise AssertionError(f"span {span} outside sequence length {a.shape[-2]}")
            t = a.clone()
            t[..., s:e, :] = b[..., s:e, :]
            new[name] = t
        out.kv[i] = new
    return out


def check_removed(kv_rm: CacheSnapshot, live: CacheSnapshot, rebuilt: CacheSnapshot, span: Span,
                  atol_before: float) -> Dict[str, float]:
    """Assert KV_rm == rebuilt inside the span (exact), ~= rebuilt before it (<= atol_before),
    == live after it (exact), and differs from rebuilt after it. Returns max |diffs|."""
    s, e = span
    before = after_vs_rebuilt = 0.0
    for i, entry in kv_rm.kv.items():
        for name in ("keys", "values"):
            rm, lv, rb = entry[name], live.kv[i][name], rebuilt.kv[i][name]
            if not torch.equal(rm[..., s:e, :], rb[..., s:e, :]):
                raise AssertionError(f"layer {i} {name}: span differs from rebuilt")
            if not torch.equal(rm[..., e:, :], lv[..., e:, :]):
                raise AssertionError(f"layer {i} {name}: after-span differs from live")
            if s:
                before = max(before, float((rm[..., :s, :] - rb[..., :s, :]).abs().max()))
            after_vs_rebuilt = max(after_vs_rebuilt,
                                   float((rm[..., e:, :] - rb[..., e:, :]).abs().max()))
    if before > atol_before:
        raise AssertionError(f"pre-span KV differs from rebuilt by {before} > {atol_before}")
    if after_vs_rebuilt == 0.0:
        raise AssertionError("post-span KV identical to rebuilt: the instruction left no trace")
    return {"max_diff_before_span": before, "max_diff_after_span_vs_rebuilt": after_vs_rebuilt}


def cell_sources(live: CacheSnapshot, rebuilt: CacheSnapshot, kv_rm: CacheSnapshot,
                 control: CacheSnapshot) -> Dict[str, Tuple[CacheSnapshot, CacheSnapshot]]:
    """cell -> (KV source, recurrent+conv source). The full live KV is never a source.
    E: rebuilt KV + state from the control transcript (non-language instruction in the slot)."""
    return {"A": (kv_rm, live), "B": (rebuilt, rebuilt), "C": (rebuilt, live),
            "D": (kv_rm, rebuilt), "E": (rebuilt, control)}


def stack(snaps) -> CacheSnapshot:
    """Concatenate snapshots along the batch dim (row i = snaps[i]); kv and rec handled
    independently, so KV-only or rec-only snapshots stack too."""
    out = CacheSnapshot(kv={}, rec={})
    first = snaps[0]
    for i in first.kv:
        out.kv[i] = {n: torch.cat([s.kv[i][n] for s in snaps], 0) for n in ("keys", "values")}
    for i in first.rec:
        out.rec[i] = {n: (None if first.rec[i][n] is None
                          else torch.cat([s.rec[i][n] for s in snaps], 0))
                      for n in ("recurrent_states", "conv_states")}
    return out


def batched_cells(live: CacheSnapshot, rebuilt: CacheSnapshot, kv_rm: CacheSnapshot,
                  control: CacheSnapshot):
    """(kv_stack, rec_stack) with one batch row per cell, in CELLS order."""
    src = cell_sources(live, rebuilt, kv_rm, control)
    return stack([src[c][0] for c in CELLS]), stack([src[c][1] for c in CELLS])


def fresh(model, kv: CacheSnapshot, rec: CacheSnapshot):
    """A new cache with cloned tensors: safe to mutate with forward passes."""
    return build_hybrid_cache(model, kv=kv, rec=rec)


def fork(model, cache) -> CacheSnapshot:
    """Snapshot a (post-question) cache so several branches can each start from a fresh copy."""
    return snapshot(cache)

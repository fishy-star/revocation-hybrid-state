"""Cache-level channel swap implementation adapted from split-prefill.

split-prefill (https://github.com/kirillTerra/split-prefill) is MIT-licensed; its copyright
and permission notice is reproduced in THIRD_PARTY_NOTICES.md.

The recurrent channel is (recurrent_states, conv_states) on every recurrent
cache layer.  Attention and recurrent entries are always identified separately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
from transformers.cache_utils import DynamicCache


@dataclass
class CacheSnapshot:
    """Detached KV and recurrent channels captured after prefill(P)."""

    kv: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    rec: Dict[int, Dict[str, Any]] = field(default_factory=dict)

    @property
    def context_len(self) -> int:
        for entry in self.kv.values():
            if entry["keys"].numel():
                return int(entry["keys"].shape[-2])
        return 0


def is_attention_layer(layer: Any) -> bool:
    return hasattr(layer, "keys")


def is_recurrent_layer(layer: Any) -> bool:
    return hasattr(layer, "recurrent_states")


def _clone(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if value is None else value.detach().clone()


def new_cache(model) -> DynamicCache:
    cfg = model.config
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return DynamicCache(config=cfg)


def snapshot(cache: DynamicCache) -> CacheSnapshot:
    snap = CacheSnapshot()
    for i, layer in enumerate(cache.layers):
        if is_attention_layer(layer) and getattr(layer, "keys", None) is not None:
            if layer.keys.numel():
                snap.kv[i] = {"keys": _clone(layer.keys), "values": _clone(layer.values)}
        if is_recurrent_layer(layer):
            snap.rec[i] = {
                "recurrent_states": _clone(getattr(layer, "recurrent_states", None)),
                "conv_states": _clone(getattr(layer, "conv_states", None)),
            }
    return snap


def prefill_snapshot(model, input_ids: torch.Tensor) -> CacheSnapshot:
    """Prefill a prefix exactly once and detach both cache channels."""
    out = model(input_ids=input_ids, past_key_values=new_cache(model), use_cache=True)
    return snapshot(out.past_key_values)


def build_hybrid_cache(model, kv: Optional[CacheSnapshot] = None,
                       rec: Optional[CacheSnapshot] = None) -> DynamicCache:
    """Assemble cache with KV from kv and recurrent state S+C from rec."""
    cache = new_cache(model)
    for i, layer in enumerate(cache.layers):
        if kv is not None and i in kv.kv and is_attention_layer(layer):
            entry = kv.kv[i]
            layer.keys = entry["keys"].clone()
            layer.values = entry["values"].clone()
            layer.dtype = layer.keys.dtype
            layer.device = layer.keys.device
            if hasattr(layer, "is_initialized"):
                layer.is_initialized = True
        if rec is not None and i in rec.rec and is_recurrent_layer(layer):
            entry = rec.rec[i]
            recurrent = entry["recurrent_states"]
            conv = entry["conv_states"]
            if recurrent is not None:
                layer.recurrent_states = recurrent.clone()
                if hasattr(layer, "is_recurrent_states_initialized"):
                    layer.is_recurrent_states_initialized = True
            if conv is not None:
                layer.conv_states = conv.clone()
                layer.dtype = conv.dtype
                layer.device = conv.device
                layer.max_batch_size = conv.shape[0]
                layer.conv_kernel_size = conv.shape[-1]
                if hasattr(layer, "is_conv_states_initialized"):
                    layer.is_conv_states_initialized = True
            if hasattr(layer, "has_previous_state"):
                layer.has_previous_state = True
    return cache


def build_hybrid_cache_alias(model, kv=None, rec=None):
    """Backward-compatible short name used by early scripts."""
    return build_hybrid_cache(model, kv=kv, rec=rec)


def assert_restored(cache: DynamicCache, kv: Optional[CacheSnapshot] = None,
                    rec: Optional[CacheSnapshot] = None) -> Dict[str, int]:
    """Assert every restored tensor in `cache` is tensor-equal to its snapshot source.

    Checks KV (keys, values) from `kv` and R = (S, C) from `rec`. Raises AssertionError on
    the first mismatch; returns counts of tensors compared.
    """
    counts = {"keys": 0, "values": 0, "recurrent_states": 0, "conv_states": 0}
    for i, layer in enumerate(cache.layers):
        if kv is not None and i in kv.kv:
            for name in ("keys", "values"):
                got, want = getattr(layer, name, None), kv.kv[i][name]
                if got is None or not torch.equal(got, want):
                    raise AssertionError(f"layer {i}: restored {name} differs from snapshot")
                counts[name] += 1
        if rec is not None and i in rec.rec:
            for name in ("recurrent_states", "conv_states"):
                want = rec.rec[i][name]
                if want is None:
                    continue
                got = getattr(layer, name, None)
                if got is None or not torch.equal(got, want):
                    raise AssertionError(f"layer {i}: restored {name} differs from snapshot")
                counts[name] += 1
    if rec is not None and rec.rec and (counts["recurrent_states"] == 0 or counts["conv_states"] == 0):
        raise AssertionError(f"recurrent channel not restored: {counts}")
    return counts


def zero_conv(snap: CacheSnapshot) -> CacheSnapshot:
    """Zero C while retaining S, used for the Δ_C check."""
    out = CacheSnapshot(kv=snap.kv, rec={})
    for i, entry in snap.rec.items():
        conv = entry["conv_states"]
        out.rec[i] = {
            "recurrent_states": entry["recurrent_states"],
            "conv_states": None if conv is None else torch.zeros_like(conv),
        }
    return out


def zero_recurrent(snap: CacheSnapshot) -> CacheSnapshot:
    """Zero S while retaining C, used for the mandatory Δ check."""
    out = CacheSnapshot(kv=snap.kv, rec={})
    for i, entry in snap.rec.items():
        recurrent = entry["recurrent_states"]
        out.rec[i] = {
            "recurrent_states": None if recurrent is None else torch.zeros_like(recurrent),
            "conv_states": entry["conv_states"],
        }
    return out

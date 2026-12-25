"""Thin model loading and tokenwise query helpers."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Tuple

import torch

from .cache import build_hybrid_cache, prefill_snapshot


def load_model(hf_id: str, dtype: str, device: str, trust_remote_code: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The configured dtype is the dtype used: no silent fallback. Callers record model.dtype.
    torch_dtype = getattr(torch, dtype)
    kwargs: Dict[str, Any] = {"dtype": torch_dtype, "trust_remote_code": trust_remote_code}
    if device == "mps":
        kwargs["device_map"] = None
    else:
        kwargs["device_map"] = device

    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs).eval()
    if device == "mps":
        model = model.to("mps")
    if model.dtype != torch_dtype:
        raise AssertionError(f"loaded dtype {model.dtype} != configured {torch_dtype}")
    return model, tok


def encode(tok, text: str, device) -> torch.Tensor:
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


TEMPLATE_MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")


def _render_user_turn(tok, content: str) -> str:
    messages = [{"role": "user", "content": content}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if "<think>" in rendered:
            rendered = rendered.replace("<think>", "<think>\n</think>", 1)
        return rendered


def chat_split(tok, first: str, second: str) -> Tuple[str, str, str]:
    """Render ONE user turn (first + second) exactly once, then cut it after `first`.

    Returns (rendered, prefix, query) with prefix + query == rendered. `first` and `second`
    must be raw text: passing an already-rendered chat segment is refused, so a prefix is
    never templated twice.
    """
    for part in (first, second):
        for marker in TEMPLATE_MARKERS:
            if marker in part:
                raise AssertionError(f"chat_split got already-templated text (contains {marker!r})")
    rendered = _render_user_turn(tok, first + second)
    if rendered.count(first) != 1:
        raise AssertionError("prefix text must occur exactly once in the rendered template")
    cut = rendered.find(first) + len(first)
    prefix, query = rendered[:cut], rendered[cut:]
    assert prefix + query == rendered
    return rendered, prefix, query


@torch.no_grad()
def prefill(model, tok, prefix_rendered: str):
    ids = encode(tok, prefix_rendered, model.device)
    return prefill_snapshot(model, ids)


@torch.no_grad()
def feed_query(model, tok, cache, query: str, feed: str = "tokenwise"):
    ids = encode(tok, query, model.device)
    if ids.shape[1] == 0:
        raise AssertionError("Q tokenises to zero tokens")
    if feed == "tokenwise":
        for pos in range(ids.shape[1]):
            out = model(input_ids=ids[:, pos:pos + 1], past_key_values=cache,
                        use_cache=True)
            cache = out.past_key_values
    elif feed == "chunked":
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    else:
        raise ValueError("feed must be tokenwise or chunked")
    return out.logits[:, -1, :], cache, ids.shape[1]


@torch.no_grad()
def feed_query_ids(model, cache, ids: torch.Tensor, feed: str = "tokenwise"):
    """Feed pre-tokenised query ids [1, q_len] after the swap."""
    if ids.dim() != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise AssertionError(f"query ids must be [1, q_len>0], got {list(ids.shape)}")
    if feed == "tokenwise":
        for pos in range(ids.shape[1]):
            out = model(input_ids=ids[:, pos:pos + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
    elif feed == "chunked":
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    else:
        raise ValueError("feed must be tokenwise or chunked")
    return out.logits[:, -1, :], cache


@torch.no_grad()
def run_query(model, tok, query: str, kv=None, rec=None,
              start_pos: int = 0, feed: str = "tokenwise"):
    cache = build_hybrid_cache(model, kv=kv, rec=rec)
    logits, cache, q_len = feed_query(model, tok, cache, query, feed)
    return logits, cache, q_len


@torch.no_grad()
def run_query_ids(model, ids: torch.Tensor, kv=None, rec=None, feed: str = "tokenwise"):
    """Swap (KV from kv, R=(S,C) from rec), then feed already-tokenised query ids."""
    cache = build_hybrid_cache(model, kv=kv, rec=rec)
    return feed_query_ids(model, cache, ids, feed)


@contextmanager
def debug_drop_chunked_initial_state(model) -> Iterator[int]:
    """DEBUG ONLY (positive control). Force initial_state=None in the CHUNKED gated-delta
    kernel of every recurrent layer, simulating the old silent-drop bug. The token-wise
    (seq_len == 1) path is untouched. Never use in real runs: run.py and the verify gate
    refuse any config with debug_drop_chunked_initial_state set."""
    mods = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")]
    if not mods:
        raise RuntimeError("no module exposes chunk_gated_delta_rule")
    originals = []
    for mod in mods:
        orig = mod.chunk_gated_delta_rule

        def dropped(*args, _orig=orig, **kwargs):
            kwargs["initial_state"] = None
            return _orig(*args, **kwargs)

        originals.append((mod, orig))
        mod.chunk_gated_delta_rule = dropped
    try:
        yield len(mods)
    finally:
        for mod, orig in originals:
            mod.chunk_gated_delta_rule = orig


@torch.no_grad()
def generate(model, tok, logits, cache, max_new_tokens: int = 150) -> str:
    eos = tok.eos_token_id
    toks = []
    for _ in range(max_new_tokens):
        nxt = logits.argmax(dim=-1, keepdim=True)
        token_id = int(nxt.item())
        if eos is not None and token_id == eos:
            break
        toks.append(token_id)
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
    return tok.decode(toks, skip_special_tokens=True).strip()

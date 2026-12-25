import pytest
import torch

from swap.cache import (CacheSnapshot, assert_restored, build_hybrid_cache, prefill_snapshot,
                        zero_conv, zero_recurrent)


def test_snapshot_shape_fields():
    snap = CacheSnapshot(
        kv={0: {"keys": torch.ones(1, 2, 3, 4), "values": torch.ones(1, 2, 3, 4)}},
        rec={0: {"recurrent_states": torch.ones(1, 2, 3),
                "conv_states": torch.ones(1, 2, 3, 4)}},
    )
    assert snap.context_len == 3


def test_delta_zero_only_recurrent_state():
    snap = CacheSnapshot(
        kv={0: {"keys": torch.ones(1, 2, 3, 4), "values": torch.ones(1, 2, 3, 4)}},
        rec={0: {"recurrent_states": torch.ones(1, 2, 3),
                "conv_states": torch.ones(1, 2, 3, 4)}},
    )
    zero = zero_recurrent(snap)
    assert torch.count_nonzero(zero.rec[0]["recurrent_states"]) == 0
    assert torch.equal(zero.rec[0]["conv_states"], snap.rec[0]["conv_states"])


def test_zero_conv_only_conv_state():
    snap = CacheSnapshot(rec={0: {"recurrent_states": torch.ones(1, 2, 3),
                                  "conv_states": torch.ones(1, 2, 3, 4)}})
    zero = zero_conv(snap)
    assert torch.count_nonzero(zero.rec[0]["conv_states"]) == 0
    assert torch.equal(zero.rec[0]["recurrent_states"], snap.rec[0]["recurrent_states"])


# ---- real Qwen3.5 cache classes, tiny random-weight model (no download)

@pytest.fixture(scope="module")
def tiny_qwen35():
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    return Qwen3_5ForCausalLM(cfg).eval().to(torch.float32)


@torch.no_grad()
def _two_snapshots(model):
    g = torch.Generator().manual_seed(1)
    a = prefill_snapshot(model, torch.randint(0, 128, (1, 9), generator=g))
    b = prefill_snapshot(model, torch.randint(0, 128, (1, 9), generator=g))
    return a, b


def test_build_hybrid_cache_restores_tensors_exactly(tiny_qwen35):
    a, b = _two_snapshots(tiny_qwen35)
    assert sorted(a.rec) == [0, 1, 2] and sorted(a.kv) == [3]
    for e in a.rec.values():
        assert e["recurrent_states"] is not None and e["conv_states"] is not None

    # crossed: KV from a, R = (S, C) from b
    cache = build_hybrid_cache(tiny_qwen35, kv=a, rec=b)
    counts = assert_restored(cache, kv=a, rec=b)
    assert counts == {"keys": 1, "values": 1, "recurrent_states": 3, "conv_states": 3}
    for i in b.rec:
        assert torch.equal(cache.layers[i].recurrent_states, b.rec[i]["recurrent_states"])
        assert torch.equal(cache.layers[i].conv_states, b.rec[i]["conv_states"])
        assert not torch.equal(cache.layers[i].recurrent_states, a.rec[i]["recurrent_states"])
    assert torch.equal(cache.layers[3].keys, a.kv[3]["keys"])


def test_build_hybrid_cache_detects_mismatch(tiny_qwen35):
    a, b = _two_snapshots(tiny_qwen35)
    cache = build_hybrid_cache(tiny_qwen35, kv=a, rec=a)
    with pytest.raises(AssertionError):
        assert_restored(cache, kv=a, rec=b)


def test_restored_cache_is_a_copy(tiny_qwen35):
    a, _ = _two_snapshots(tiny_qwen35)
    before = {i: e["recurrent_states"].clone() for i, e in a.rec.items()}
    cache = build_hybrid_cache(tiny_qwen35, kv=a, rec=a)
    with torch.no_grad():
        tiny_qwen35(input_ids=torch.tensor([[5]]), past_key_values=cache, use_cache=True)
    for i, t in before.items():
        assert torch.equal(a.rec[i]["recurrent_states"], t)

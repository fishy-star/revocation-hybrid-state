import pytest
import torch

from swap.cache import assert_restored, prefill_snapshot
from revoke.surgery import (cell_sources, check_removed, fork, fresh, remove_kv_span)


@pytest.fixture(scope="module")
def tiny():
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


SPAN = (3, 6)


@pytest.fixture(scope="module")
def triple(tiny):
    g = torch.Generator().manual_seed(1)
    live_ids = torch.randint(0, 128, (1, 12), generator=g)
    rebuilt_ids, control_ids = live_ids.clone(), live_ids.clone()
    rebuilt_ids[0, SPAN[0]:SPAN[1]] = torch.randint(0, 128, (SPAN[1] - SPAN[0],), generator=g)
    control_ids[0, SPAN[0]:SPAN[1]] = torch.randint(0, 128, (SPAN[1] - SPAN[0],), generator=g)
    with torch.inference_mode():
        return (prefill_snapshot(tiny, live_ids), prefill_snapshot(tiny, rebuilt_ids),
                prefill_snapshot(tiny, control_ids))


@pytest.fixture(scope="module")
def pair(triple):
    return triple[:2]


def test_remove_span_layout(pair):
    live, rebuilt = pair
    rm = remove_kv_span(live, rebuilt, SPAN)
    diffs = check_removed(rm, live, rebuilt, SPAN, atol_before=1e-5)
    assert diffs["max_diff_after_span_vs_rebuilt"] > 0
    assert rm.rec == {}
    # inputs untouched
    assert not torch.equal(live.kv[3]["keys"][..., 3:6, :], rebuilt.kv[3]["keys"][..., 3:6, :])


def test_check_removed_catches_unremoved_span(pair):
    live, rebuilt = pair
    with pytest.raises(AssertionError):
        check_removed(remove_kv_span(live, live, SPAN), live, rebuilt, SPAN, atol_before=1e-5)


def test_remove_span_rejects_bad_span(pair):
    live, rebuilt = pair
    with pytest.raises(AssertionError):
        remove_kv_span(live, rebuilt, (5, 99))


def test_cells_use_the_right_sources(tiny, triple):
    live, rebuilt, control = triple
    rm = remove_kv_span(live, rebuilt, SPAN)
    src = cell_sources(live, rebuilt, rm, control)
    assert set(src) == {"A", "B", "C", "D", "E"}
    assert src["E"][0] is rebuilt and src["E"][1] is control
    assert all(kv is not live for kv, _ in src.values())          # never the full live KV
    for cell, (kv, rec) in src.items():
        counts = assert_restored(fresh(tiny, kv, rec), kv=kv, rec=rec)
        assert counts["recurrent_states"] == 3 and counts["conv_states"] == 3, cell


def test_fork_branches_do_not_share_state(tiny, pair):
    live, rebuilt = pair
    with torch.inference_mode():
        cache = fresh(tiny, live, live)
        tiny(input_ids=torch.tensor([[7, 8]]), past_key_values=cache, use_cache=True)
        post = fork(tiny, cache)
        a, b = fresh(tiny, post, post), fresh(tiny, post, post)
        la = tiny(input_ids=torch.tensor([[9]]), past_key_values=a, use_cache=True).logits
        tiny(input_ids=torch.tensor([[1, 2, 3]]), past_key_values=b, use_cache=True)
        c = fresh(tiny, post, post)
        lc = tiny(input_ids=torch.tensor([[9]]), past_key_values=c, use_cache=True).logits
    assert torch.equal(la, lc)


def test_batched_cells_match_individual_cells(tiny, triple):
    from revoke.surgery import CELLS, batched_cells
    live, rebuilt, control = triple
    rm = remove_kv_span(live, rebuilt, SPAN)
    kv_s, rec_s = batched_cells(live, rebuilt, rm, control)
    q = torch.tensor([[11, 12, 13]])
    with torch.inference_mode():
        batched = tiny(input_ids=q.expand(len(CELLS), -1), past_key_values=fresh(tiny, kv_s, rec_s),
                       use_cache=True).logits[:, -1]
        src = cell_sources(live, rebuilt, rm, control)
        for row, cell in enumerate(CELLS):
            single = tiny(input_ids=q, past_key_values=fresh(tiny, *src[cell]),
                          use_cache=True).logits[0, -1]
            assert torch.allclose(batched[row], single, atol=1e-5), cell
    assert not torch.allclose(batched[0], batched[1])

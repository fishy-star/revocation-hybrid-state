import torch

from swap.cache import prefill_snapshot
from revoke.followups import N_SAMPLES, repeat_rows, sample_coupled
from revoke.surgery import fresh, stack
from tests.test_surgery import tiny  # noqa: F401  (fixture)


class FakeTok:
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def test_repeat_rows_order(tiny):
    g = torch.Generator().manual_seed(3)
    a = prefill_snapshot(tiny, torch.randint(1, 128, (1, 8), generator=g))
    b = prefill_snapshot(tiny, torch.randint(1, 128, (1, 8), generator=g))
    r = repeat_rows(stack([a, b]), 3)
    i = next(iter(r.kv))
    assert torch.equal(r.kv[i]["keys"][2], a.kv[i]["keys"][0])
    assert torch.equal(r.kv[i]["keys"][3], b.kv[i]["keys"][0])
    j = next(iter(r.rec))
    assert torch.equal(r.rec[j]["recurrent_states"][5], b.rec[j]["recurrent_states"][0])


def test_coupled_samples_identical_for_identical_cells(tiny):
    with torch.inference_mode():
        ids = torch.randint(1, 128, (1, 8), generator=torch.Generator().manual_seed(4))
        s = prefill_snapshot(tiny, ids)
        rep = repeat_rows(stack([s, s]), N_SAMPLES)
        out = tiny(input_ids=torch.tensor([[5]]).expand(2 * N_SAMPLES, 1).contiguous(),
                   past_key_values=fresh(tiny, rep, rep), use_cache=True)
        texts = sample_coupled(tiny, FakeTok(), out.logits[:, -1], out.past_key_values, 2, seed=7)
        assert texts[:N_SAMPLES] == texts[N_SAMPLES:]
        assert len(set(texts[:N_SAMPLES])) > 1          # samples differ from one another

"""Transcript rendering and filler-length invariants (tokenizer only; needs the cached tokenizer)."""
import pytest

from revoke.data import load_data
from revoke.transcript import assert_aligned, render


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3.5-0.8B tokenizer not cached")


@pytest.fixture(scope="module")
def data(tok):
    return load_data(tok)        # asserts every filler length


def test_spans_decode_to_slot_text(tok, data):
    instr, rev = data["instructions"][3], data["revocations"][1]
    r = render(tok, data, instr["text"], rev["text"], data["test_questions"][0]["question"])
    for slot, text in (("instr", instr["text"]), ("revoke", rev["text"])):
        a, b = r.spans[slot]
        assert tok.decode(r.ids[a:b]) == text
    assert r.spans["instr"][1] < r.spans["revoke"][0]
    assert r.text.endswith("<think>\n\n</think>\n\n")


@pytest.mark.parametrize("slot", ["instr", "revoke"])
def test_filler_swap_only_changes_its_span(tok, data, slot):
    q = data["test_questions"][5]["question"]
    for instr in data["instructions"]:
        for rev in data["revocations"]:
            live = render(tok, data, instr["text"], rev["text"], q)
            if slot == "instr":
                other = render(tok, data, instr["filler"], rev["text"], q)
            else:
                other = render(tok, data, instr["text"], rev["filler"], q)
            assert_aligned(live, other, slot)


def test_assert_aligned_rejects_other_differences(tok, data):
    instr, rev = data["instructions"][0], data["revocations"][0]
    a = render(tok, data, instr["text"], rev["text"], "What is 1 + 1?")
    b = render(tok, data, instr["filler"], rev["filler"], "What is 1 + 1?")
    with pytest.raises(AssertionError):
        assert_aligned(a, b, "instr")


def test_no_revocation_layout(tok, data):
    instr = data["instructions"][0]
    q = data["test_questions"][0]["question"]
    live = render(tok, data, instr["text"], None, q)
    rebuilt = render(tok, data, instr["filler"], None, q)
    assert set(live.spans) == {"instr"} and live.text.count("<|im_start|>user") == 2
    assert_aligned(live, rebuilt, "instr")
    with_rev = render(tok, data, instr["text"], data["revocations"][1]["text"], q)
    assert len(live.ids) < len(with_rev.ids)

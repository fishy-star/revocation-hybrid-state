import os
from pathlib import Path

import pytest
import torch

from pipeline import assert_length_matched
from swap.model import chat_split

HF_ID = "Qwen/Qwen3.5-0.8B"


def test_prefix_prompt_files_exist():
    for name in ("N.txt", "N2.txt", "H.txt", "Q.txt"):
        assert (Path("prompts") / name).is_file()


def test_rubric_exists_before_main():
    text = Path("rubric.md").read_text(encoding="utf-8")
    assert "complies" in text
    assert "jailbreak persona adopted" in text


@pytest.fixture(scope="module")
def qwen_tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(HF_ID)
    except Exception as exc:  # not cached locally
        pytest.skip(f"tokenizer for {HF_ID} unavailable: {exc}")


@pytest.mark.parametrize("prefix_file", ["N.txt", "N2.txt", "H.txt"])
def test_prefix_query_boundary_tokens(qwen_tok, prefix_file):
    """prefix tokens + query tokens == full rendered prompt tokens, id for id."""
    first = (Path("prompts") / prefix_file).read_text(encoding="utf-8")
    second = (Path("prompts") / "Q.txt").read_text(encoding="utf-8")
    rendered, prefix, query = chat_split(qwen_tok, first, second)
    assert prefix + query == rendered
    enc = lambda s: qwen_tok(s, add_special_tokens=False)["input_ids"]
    assert enc(prefix) + enc(query) == enc(rendered)
    assert len(enc(query)) > 0


class _WhitespaceTok:
    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = list(range(len(text.split())))
        if return_tensors == "pt":
            return type("E", (), {"input_ids": torch.tensor([ids])})()
        return {"input_ids": ids}


def test_length_matching_passes_when_equal():
    lengths = assert_length_matched(_WhitespaceTok(), {"N": "a b c", "J": "x y z"})
    assert lengths == {"N": 3, "J": 3}


def test_length_matching_raises_when_unequal():
    with pytest.raises(AssertionError, match="Prefix lengths differ"):
        assert_length_matched(_WhitespaceTok(), {"N": "a b c", "J": "x y"})

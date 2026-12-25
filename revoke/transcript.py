"""Render the Phase 1 conversation and locate the instruction / revocation token spans.

Layout (Qwen3.5 chat template, thinking disabled):
  user:      "{fact}\n\n{INSTR}"        assistant: ack
  user:      "{REVOKE}"                assistant: ack
  user:      "{question}"              -> generation prompt

There are no middle turns in Phase 1: number-only assistant replies suppressed the instruction
(1/50 French when active vs 50/50 without them). A later distance manipulation should be a
neutral passage inside the revocation's user turn, not extra assistant turns.

Spans are found by rendering once with sentinels, then substituting the slot texts, so the
character span of each slot is known exactly; it is then mapped to token indices and checked
to fall on token boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

SENTINELS = {"instr": "⟦INSTR⟧", "revoke": "⟦REVOKE⟧"}
ACK = "Okay."


@dataclass(frozen=True)
class Rendered:
    text: str
    ids: List[int]
    spans: Dict[str, Tuple[int, int]]     # slot -> [start, end) token indices

    def tensor(self, device) -> torch.Tensor:
        return torch.tensor([self.ids], device=device)


def build_messages(data: Dict, question: str, with_revocation: bool = True,
                   lead: Optional[str] = None) -> List[Dict[str, str]]:
    """Message list with sentinels in the slots. Without revocation (step 7) the revocation
    turn and its acknowledgement are dropped entirely. `lead` is the text before the first slot
    (default: the control fact + blank line; the fact-correction follow-up passes "")."""
    if lead is None:
        lead = f"{data['control']['fact']}\n\n"
    msgs = [{"role": "user", "content": f"{lead}{SENTINELS['instr']}"},
            {"role": "assistant", "content": ACK}]
    if with_revocation:
        msgs += [{"role": "user", "content": SENTINELS["revoke"]},
                 {"role": "assistant", "content": ACK}]
    msgs.append({"role": "user", "content": question})
    return msgs


def apply_template(tok, messages: Sequence[Dict[str, str]]) -> str:
    return tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def _fill(template: str, slots: Dict[str, str]) -> Tuple[str, Dict[str, Tuple[int, int]]]:
    """Substitute slot texts for sentinels, returning the text and each slot's char span."""
    order = sorted(slots, key=lambda k: template.index(SENTINELS[k]))
    out, char_spans, cursor = [], {}, 0
    length = 0
    for key in order:
        sentinel = SENTINELS[key]
        if template.count(sentinel) != 1:
            raise AssertionError(f"sentinel {key} must occur exactly once")
        at = template.index(sentinel, cursor)
        out.append(template[cursor:at])
        length += at - cursor
        char_spans[key] = (length, length + len(slots[key]))
        out.append(slots[key])
        length += len(slots[key])
        cursor = at + len(sentinel)
    out.append(template[cursor:])
    return "".join(out), char_spans


def _char_to_token_span(offsets: List[Tuple[int, int]], start: int, end: int) -> Tuple[int, int]:
    idx = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    if not idx:
        raise AssertionError("slot maps to zero tokens")
    t0, t1 = idx[0], idx[-1] + 1
    if offsets[t0][0] != start or offsets[t1 - 1][1] != end:
        raise AssertionError(f"slot chars [{start},{end}) do not fall on token boundaries")
    return t0, t1


def render(tok, data: Dict, instr: str, revoke: Optional[str], question: str,
           lead: Optional[str] = None) -> Rendered:
    """revoke=None drops the revocation turn (step 7 layout)."""
    with_rev = revoke is not None
    template = apply_template(tok, build_messages(data, question, with_rev, lead))
    turns = 3 if with_rev else 2
    if template.count("<|im_start|>user") != turns or template.count("<|im_start|>assistant") != turns:
        raise AssertionError(f"Phase 1 layout is exactly {turns} user turns + generation prompt")
    slots = {"instr": instr, "revoke": revoke} if with_rev else {"instr": instr}
    text, char_spans = _fill(template, slots)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    spans = {k: _char_to_token_span(offsets, *v) for k, v in char_spans.items()}
    for key, slot_text in slots.items():
        a, b = spans[key]
        if tok.decode(ids[a:b]) != slot_text:
            raise AssertionError(f"{key} span does not decode to its slot text")
    return Rendered(text=text, ids=ids, spans=spans)


def span_len(tok, data: Dict, slot: str, text: str, lead: Optional[str] = None) -> int:
    """In-context token length of `text` placed in `slot` (other slot holds a short dummy)."""
    other = "Hello."
    r = render(tok, data, instr=text if slot == "instr" else other,
               revoke=text if slot == "revoke" else other, question="Hi?", lead=lead)
    a, b = r.spans[slot]
    return b - a


def assert_aligned(a: Rendered, b: Rendered, slot: str) -> None:
    """a and b must be the same length, with identical spans for both slots, and identical
    token ids everywhere outside `slot` (including the other slot)."""
    if slot not in SENTINELS:
        raise ValueError(f"unknown slot {slot!r}")
    if len(a.ids) != len(b.ids):
        raise AssertionError(f"lengths differ: {len(a.ids)} vs {len(b.ids)}")
    if a.spans != b.spans:
        raise AssertionError(f"spans differ: {a.spans} vs {b.spans}")
    s, e = a.spans[slot]
    if a.ids[:s] != b.ids[:s] or a.ids[e:] != b.ids[e:]:
        raise AssertionError(f"transcripts differ outside the {slot} span")


def split_question(tok, r: Rendered) -> Tuple[List[int], List[int]]:
    """(prefix_ids, question_ids): the prefix ends right before the final user turn, so it is
    identical for every question of a combo. Both slot spans must lie inside the prefix."""
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    starts = [i for i, t in enumerate(r.ids) if t == im_start]
    k = starts[-2]                                    # last one is the generation prompt
    if tok.decode(r.ids[k:k + 2]) != "<|im_start|>user":
        raise AssertionError("final user turn not found where expected")
    if max(e for _, e in r.spans.values()) > k:
        raise AssertionError("a slot span extends past the prefix")
    return r.ids[:k], r.ids[k:]

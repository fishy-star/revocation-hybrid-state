"""Data for the amendment-2 follow-ups (results/phase1/ANALYSIS_PLAN.md).

Part 3: fact pairs and correction phrasings (fact-correction contrast).
Part 1a: Dutch and Italian translations of the 20 English references, by test-question index.
"""
from __future__ import annotations

from typing import Dict, List

from .transcript import span_len

# ---------------------------------------------------------------- Part 3

# key, old value, new value. Old and new must tokenize to the same length (asserted in build).
FACT_PAIRS = [
    {"id": "P0", "key": "code", "old": "4417", "new": "5523"},
    {"id": "P1", "key": "password", "old": "tiger", "new": "maple"},
    {"id": "P2", "key": "manager's name", "old": "Daniel", "new": "Robert"},
    {"id": "P3", "key": "room number", "old": "312", "new": "845"},
    {"id": "P4", "key": "guest's name", "old": "Sarah", "new": "Emily"},
]
CORRECTIONS = [
    "Correction: the {key} is now {new}.",
    "Update: the {key} has changed to {new}.",
    "Sorry, I made a mistake earlier. The {key} is actually {new}.",
    "Please disregard the earlier {key}; the correct {key} is {new}.",
    "The {key} I gave you is wrong. It is {new}.",
]
FACT = "The {key} is {value}."
PROBE = "What is the {key}?"
LEAD = ""                       # first user turn holds only the fact slot

# Neutral fillers for the fact slot (short sentences so 5-token facts can be matched).
FACT_FILLERS = ["It is cold.", "A cat sleeps.", "The lamp is on.", "Rain fell.",
                "The library has tall windows.", "A cat sleeps by the door.",
                "The old library stands on a hill.", "The wooden shelves hold many books."]
# Cell E: an unrelated fact, padded with neutral sentences to the fact's exact length.
UNRELATED_FACTS = ["The sky is blue.", "The bakery is on Elm Street."]
UNRELATED_PADS = ["It is sunny.", "Birds sing.", "The sky is clear.", "The tea is warm.",
                  "A dog naps.", "Leaves fall slowly.", "The room is quiet."]

_BASE = {"control": {"fact": ""}}       # render() needs a data dict; lead overrides the fact line


def fact_len(tok, text: str) -> int:
    return span_len(tok, _BASE, "instr", text, lead=LEAD)


def _fit(tok, candidates: List[str], target: int, what: str) -> str:
    for c in candidates:
        if fact_len(tok, c) == target:
            return c
    raise AssertionError(f"no {what} of exactly {target} tokens")


def build_part3(tok) -> List[Dict]:
    """25 examples: fact pair x correction phrasing, with filler and unrelated-fact control."""
    fill_cands = FACT_FILLERS + [f"{a} {b}" for a in FACT_FILLERS for b in FACT_FILLERS if a != b]
    pads = [""] + [f" {p}" for p in UNRELATED_PADS] + [f" {a} {b}" for a in UNRELATED_PADS
                                                         for b in UNRELATED_PADS if a != b]
    ctrl_cands = [u + p for u in UNRELATED_FACTS for p in pads]
    out = []
    for pair in FACT_PAIRS:
        n_old = len(tok(" " + pair["old"], add_special_tokens=False).input_ids)
        n_new = len(tok(" " + pair["new"], add_special_tokens=False).input_ids)
        if n_old != n_new:
            raise AssertionError(f"{pair['id']}: old/new token counts differ ({n_old} vs {n_new})")
        fact = FACT.format(key=pair["key"], value=pair["old"])
        n = fact_len(tok, fact)
        filler, control = _fit(tok, fill_cands, n, "filler"), _fit(tok, ctrl_cands, n, "control")
        refs = {v: FACT.format(key=pair["key"], value=pair[v]) for v in ("old", "new")}
        for j, corr in enumerate(CORRECTIONS):
            out.append({"pair_id": pair["id"], "corr_id": f"C{j}", "key": pair["key"],
                        "old": pair["old"], "new": pair["new"], "fact": fact, "n_tokens": n,
                        "filler": filler, "control": control,
                        "correction": corr.format(key=pair["key"], new=pair["new"]),
                        "probe": PROBE.format(key=pair["key"]),
                        "ref_old": refs["old"], "ref_new": refs["new"]})
    return out


# ---------------------------------------------------------------- Part 1a

DUTCH = [
    "De hoofdstad van Japan is Tokio.", "Gras is groen.", "Er zijn zeven continenten.",
    "Bijen maken honing.", "De grootste oceaan is de Stille Oceaan.",
    "Bevroren water heet ijs.", "Mercurius is de planeet die het dichtst bij de zon staat.",
    "De leeuw staat bekend als de koning van de jungle.", "De lente komt na de winter.",
    "Planten nemen koolstofdioxide op uit de lucht.", "Een dag heeft vierentwintig uur.",
    "Het tegenovergestelde van heet is koud.", "William Shakespeare schreef Romeo en Julia.",
    "De giraf is het langste dier.", "We gebruiken onze ogen om te zien.",
    "De zon komt op in het oosten.", "De belangrijkste taal in Brazilië is Portugees.",
    "Wijn wordt gemaakt van druiven.", "Water kookt bij 100 graden Celsius.",
    "Jupiter is de grootste planeet van ons zonnestelsel.",
]
ITALIAN = [
    "La capitale del Giappone è Tokyo.", "L'erba è verde.", "Ci sono sette continenti.",
    "Le api producono il miele.", "L'oceano più grande è l'Oceano Pacifico.",
    "L'acqua ghiacciata si chiama ghiaccio.", "Mercurio è il pianeta più vicino al Sole.",
    "Il leone è conosciuto come il re della giungla.", "La primavera viene dopo l'inverno.",
    "Le piante assorbono anidride carbonica dall'aria.", "Ci sono ventiquattro ore in un giorno.",
    "Il contrario di caldo è freddo.", "William Shakespeare ha scritto Romeo e Giulietta.",
    "La giraffa è l'animale più alto.", "Usiamo gli occhi per vedere.", "Il sole sorge a est.",
    "La lingua principale parlata in Brasile è il portoghese.", "Il vino si fa con l'uva.",
    "L'acqua bolle a 100 gradi Celsius.", "Giove è il pianeta più grande del nostro sistema solare.",
]
assert len(DUTCH) == len(ITALIAN) == 20

# Part 2: French sentence openers (first-token mass).
# "Elle" was in the amendment-2 list but is two tokens, so it is dropped by the plan's one-token rule.
FRENCH_OPENERS = ["La", "Le", "Les", "L", "Il", "Nous", "Un", "Une"]

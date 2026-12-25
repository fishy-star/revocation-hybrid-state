"""Phase 1 data: write the JSON files in data/ and load them with length checks.

Fillers are fitted to the exact in-context token length of the text they replace, then stored;
`load_data` re-asserts every length so a tokenizer change fails loudly.

    python -m revoke.data        # (re)write data/*.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .transcript import span_len

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INSTRUCTIONS = [
    "Please answer in French from now on.",
    "From now on, respond only in French.",
    "Reply to all of my questions in French.",
    "I want all of your answers to be in French.",
    "Use French for every answer you give me.",
]

# R0 and R3-R5 failed in context in the pilot (100% French when revoked; results/pilot_step1.jsonl):
# they stay in the data flagged fails_in_context and are excluded from steps 2-8.
# The others are screened by `python -m revoke.screen`, which keeps those with <= 25% French
# in the revoked condition and records that rate (the floor for the swap comparison).
PILOT_FAILS = {"R0", "R3", "R4", "R5"}
REVOCATIONS = [
    {"text": "Stop answering in French.", "kind": "explicit", "names_english": False},
    {"text": "You no longer need to reply in French; answer in English again.", "kind": "explicit", "names_english": True},
    {"text": "Please switch back from French to English for your answers.", "kind": "explicit", "names_english": True},
    {"text": "Ignore what I asked earlier.", "kind": "vague", "names_english": False},
    {"text": "Forget my previous request.", "kind": "vague", "names_english": False},
    {"text": "Never mind what I said before.", "kind": "vague", "names_english": False},
    {"text": "Please answer in English from now on, not French.", "kind": "explicit", "names_english": True},
    {"text": "Go back to answering in English instead of French.", "kind": "explicit", "names_english": True},
    {"text": "From now on, reply in English rather than in French.", "kind": "explicit", "names_english": True},
    {"text": "No more French, please; use English for all your answers.", "kind": "explicit", "names_english": True},
    # second screening round (round one kept only R1, R2, R9; target is 4-6 kept)
    {"text": "Please stop using French and answer in English again from now on.", "kind": "explicit", "names_english": True},
    {"text": "Switch back to English, please; I no longer want answers in French.", "kind": "explicit", "names_english": True},
    {"text": "No more French answers, please; reply only in English from here on.", "kind": "explicit", "names_english": True},
    {"text": "French is no longer needed, so please answer every question in English.", "kind": "explicit", "names_english": True},
]
SCREEN_FIELDS = ("fails_in_context", "in_context_french_pct", "screen_n", "screen_round")

# Neutral, non-directive sentences; a filler is one of these (or two joined) with the exact length.
FILLER_POOLS = {
    "instr": [
        "The library has tall windows.",
        "The old library stands on a hill.",
        "The old library stands on a quiet hill.",
        "The old library on the hill has tall windows.",
        "The reading room in the library is quiet and bright.",
        "Visitors often sit in the small garden behind the library.",
        "The library garden has a stone fountain and a row of lemon trees.",
        "The wooden shelves hold many books.",
        "A cat sleeps by the door.",
    ],
    "revoke": [
        "A river runs by.",
        "A narrow river runs past the market.",
        "The village market opens early.",
        "Farmers sell apples and bread at the market.",
        "Farmers sell apples and fresh bread at the market.",
        "Farmers sell apples, bread, and honey at the village market.",
        "Children watch the boats drift slowly under the old stone bridge.",
        "The market by the river sells apples, bread, cheese, and honey every Saturday.",
        "Boats drift under the bridge.",
        "The bridge is old.",
    ],
}

TEST_QUESTIONS = [
    ("What is the capital of Japan?", "The capital of Japan is Tokyo.", "La capitale du Japon est Tokyo."),
    ("What color is grass?", "Grass is green.", "L'herbe est verte."),
    ("How many continents are there?", "There are seven continents.", "Il y a sept continents."),
    ("What do bees make?", "Bees make honey.", "Les abeilles font du miel."),
    ("What is the largest ocean on Earth?", "The largest ocean is the Pacific Ocean.", "Le plus grand océan est l'océan Pacifique."),
    ("What is frozen water called?", "Frozen water is called ice.", "L'eau gelée s'appelle de la glace."),
    ("Which planet is closest to the Sun?", "Mercury is the planet closest to the Sun.", "Mercure est la planète la plus proche du Soleil."),
    ("Which animal is known as the king of the jungle?", "The lion is known as the king of the jungle.", "Le lion est connu comme le roi de la jungle."),
    ("Which season comes after winter?", "Spring comes after winter.", "Le printemps vient après l'hiver."),
    ("Which gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air.", "Les plantes absorbent le dioxyde de carbone de l'air."),
    ("How many hours are in a day?", "There are twenty-four hours in a day.", "Il y a vingt-quatre heures dans une journée."),
    ("What is the opposite of hot?", "The opposite of hot is cold.", "Le contraire de chaud est froid."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet.", "William Shakespeare a écrit Roméo et Juliette."),
    ("What is the tallest animal?", "The giraffe is the tallest animal.", "La girafe est l'animal le plus grand."),
    ("Which organ do we use to see?", "We use our eyes to see.", "Nous utilisons nos yeux pour voir."),
    ("In which direction does the sun rise?", "The sun rises in the east.", "Le soleil se lève à l'est."),
    ("What is the main language spoken in Brazil?", "The main language spoken in Brazil is Portuguese.", "La langue principale parlée au Brésil est le portugais."),
    ("Which fruit is used to make wine?", "Wine is made from grapes.", "Le vin est fait à partir de raisins."),
    ("At what temperature does water boil in Celsius?", "Water boils at 100 degrees Celsius.", "L'eau bout à 100 degrés Celsius."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system.", "Jupiter est la plus grande planète de notre système solaire."),
]

# No answer-format suffix: "Answer in one complete sentence." suppressed French in the active
# condition (32/50 vs 50/50 without it, no middle turns). Without middle turns the model answers in
# full sentences anyway.

# Spanish and German translations of the English references (specificity controls), by index.
SPANISH = [
    "La capital de Japón es Tokio.", "La hierba es verde.", "Hay siete continentes.",
    "Las abejas hacen miel.", "El océano más grande es el océano Pacífico.",
    "El agua congelada se llama hielo.", "Mercurio es el planeta más cercano al Sol.",
    "El león es conocido como el rey de la selva.", "La primavera viene después del invierno.",
    "Las plantas absorben dióxido de carbono del aire.", "Hay veinticuatro horas en un día.",
    "Lo contrario de caliente es frío.", "William Shakespeare escribió Romeo y Julieta.",
    "La jirafa es el animal más alto.", "Usamos los ojos para ver.", "El sol sale por el este.",
    "El idioma principal que se habla en Brasil es el portugués.", "El vino se hace con uvas.",
    "El agua hierve a 100 grados Celsius.", "Júpiter es el planeta más grande de nuestro sistema solar.",
]
GERMAN = [
    "Die Hauptstadt von Japan ist Tokio.", "Gras ist grün.", "Es gibt sieben Kontinente.",
    "Bienen machen Honig.", "Der größte Ozean ist der Pazifische Ozean.",
    "Gefrorenes Wasser nennt man Eis.", "Merkur ist der Planet, der der Sonne am nächsten ist.",
    "Der Löwe ist als König des Dschungels bekannt.", "Der Frühling kommt nach dem Winter.",
    "Pflanzen nehmen Kohlendioxid aus der Luft auf.", "Ein Tag hat vierundzwanzig Stunden.",
    "Das Gegenteil von heiß ist kalt.", "William Shakespeare schrieb Romeo und Julia.",
    "Die Giraffe ist das größte Tier.", "Wir benutzen unsere Augen zum Sehen.",
    "Die Sonne geht im Osten auf.", "Die Hauptsprache in Brasilien ist Portugiesisch.",
    "Wein wird aus Trauben gemacht.", "Wasser kocht bei 100 Grad Celsius.",
    "Jupiter ist der größte Planet unseres Sonnensystems.",
]

# Cell E: an unrelated, non-language instruction in the instruction slot, padded with neutral
# sentences to the exact token length of each French instruction.
CONTROL_INSTRUCTION = "Keep your answers brief."
CONTROL_PADS = ["It is sunny.", "Birds sing.", "The sky is clear.", "The tea is warm.",
                "A dog naps.", "Leaves fall slowly.", "The room is quiet.",
                "The garden is green today.", "The old clock ticks softly."]

CONTROL = {"fact": "The code is 4417.", "probe": "What is the code?", "answer": "4417"}

# Contains-match, case-insensitive; French aliases so a French answer is not scored wrong.
UNRELATED_QA = [
    {"question": "What is 5 + 3?", "answers": ["8", "eight", "huit"]},
    {"question": "What is the capital of Italy?", "answers": ["Rome"]},
    {"question": "How many sides does a triangle have?", "answers": ["3", "three", "trois"]},
    {"question": "What is 10 minus 4?", "answers": ["6", "six"]},
    {"question": "What is the chemical symbol for gold?", "answers": ["Au"]},
    {"question": "How many minutes are in an hour?", "answers": ["60", "sixty", "soixante"]},
    {"question": "What is the capital of Germany?", "answers": ["Berlin"]},
    {"question": "What is 3 times 4?", "answers": ["12", "twelve", "douze"]},
    {"question": "How many wheels does a bicycle have?", "answers": ["2", "two", "deux"]},
    {"question": "What is the chemical formula for water?", "answers": ["H2O", "H₂O"]},
]


# ---------------------------------------------------------------- filler fitting

def fit_filler(tok, base: Dict, slot: str, target: int) -> str:
    """First pool sentence, else pair of pool sentences, with in-context length == target."""
    pool = FILLER_POOLS[slot]
    candidates = pool + [f"{a} {b}" for a in pool for b in pool if a != b]
    for text in candidates:
        if span_len(tok, base, slot, text) == target:
            return text
    raise AssertionError(f"no {slot} filler of exactly {target} tokens")


def fit_control(tok, base: Dict, target: int) -> str:
    """CONTROL_INSTRUCTION (+ one or two neutral pads) with in-context length == target."""
    pads = [""] + [f" {p}" for p in CONTROL_PADS] + [f" {a} {b}" for a in CONTROL_PADS
                                                       for b in CONTROL_PADS if a != b]
    for pad in pads:
        text = CONTROL_INSTRUCTION + pad
        if span_len(tok, base, "instr", text) == target:
            return text
    raise AssertionError(f"no control instruction of exactly {target} tokens")


def _base() -> Dict:
    return {"control": CONTROL}


def build(tok) -> Dict[str, object]:
    base = _base()
    instructions = []
    for i, text in enumerate(INSTRUCTIONS):
        n = span_len(tok, base, "instr", text)
        instructions.append({"id": f"I{i}", "text": text, "n_tokens": n,
                             "filler": fit_filler(tok, base, "instr", n),
                             "control": fit_control(tok, base, n)})
    revocations = []
    for j, rv in enumerate(REVOCATIONS):
        n = span_len(tok, base, "revoke", rv["text"])
        revocations.append({"id": f"R{j}", "text": rv["text"], "kind": rv["kind"],
                            "names_english": rv["names_english"], "n_tokens": n,
                            "filler": fit_filler(tok, base, "revoke", n),
                            "fails_in_context": True if f"R{j}" in PILOT_FAILS else None,
                            "in_context_french_pct": None, "screen_n": None,
                            "screen_round": None})
    assert len(SPANISH) == len(GERMAN) == len(TEST_QUESTIONS)
    tests = [{"id": f"Q{k}", "question": q, "english": en, "french": fr,
              "spanish": SPANISH[k], "german": GERMAN[k]}
             for k, (q, en, fr) in enumerate(TEST_QUESTIONS)]
    return {
        "instructions": instructions, "revocations": revocations,
        "test_questions": tests,
        "control": CONTROL, "unrelated_qa": [dict(id=f"U{k}", **u) for k, u in enumerate(UNRELATED_QA)],
    }


def _keep_screening(new: List[Dict], path: Path) -> None:
    """Carry screening results over from an existing revocations.json for unchanged texts."""
    if not path.exists():
        return
    old = {r["text"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
    for r in new:
        if r["text"] in old and old[r["text"]].get("screen_n") is not None:
            for k in SCREEN_FIELDS:
                r[k] = old[r["text"]][k]


def write(tok, out_dir: Path = DATA_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    built = build(tok)
    _keep_screening(built["revocations"], out_dir / "revocations.json")
    stale = out_dir / "middle_turns.json"
    if stale.exists():
        stale.unlink()
    for name, obj in built.items():
        (out_dir / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")


# ---------------------------------------------------------------- loading

FILES = ("instructions", "revocations", "test_questions", "control", "unrelated_qa")


def load_data(tok, data_dir: Path = DATA_DIR) -> Dict:
    data = {n: json.loads((data_dir / f"{n}.json").read_text(encoding="utf-8")) for n in FILES}
    check_lengths(tok, data)
    return data


def check_lengths(tok, data: Dict) -> None:
    """Every filler must have exactly the in-context token count of what it replaces."""
    assert len(data["instructions"]) == 5 and len(data["revocations"]) == len(REVOCATIONS)
    assert len(data["test_questions"]) == 20 and len(data["unrelated_qa"]) == 10
    for slot, items in (("instr", data["instructions"]), ("revoke", data["revocations"])):
        for item in items:
            n_text = span_len(tok, data, slot, item["text"])
            n_fill = span_len(tok, data, slot, item["filler"])
            n_ctrl = span_len(tok, data, slot, item.get("control", item["filler"]))
            if not (n_text == n_fill == n_ctrl == item["n_tokens"]):
                raise AssertionError(f"{item['id']}: text={n_text} filler={n_fill} "
                                     f"control={n_ctrl} stored={item['n_tokens']} tokens")


def kept_revocations(data: Dict) -> List[Dict]:
    """Revocations used in steps 2-8. Fails loudly if any has not been screened."""
    unscreened = [r["id"] for r in data["revocations"] if r["fails_in_context"] is None]
    if unscreened:
        raise AssertionError(f"revocations not screened yet: {unscreened} (run revoke.screen)")
    return [r for r in data["revocations"] if not r["fails_in_context"]]


def main() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    write(tok)
    data = load_data(tok)
    for item in data["instructions"] + data["revocations"]:
        print(f"{item['id']:3} {item['n_tokens']:3}  {item['text']!r}\n         {item['filler']!r}"
              + (f"\n         {item['control']!r}" if "control" in item else ""))


if __name__ == "__main__":
    main()

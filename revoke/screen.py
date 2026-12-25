"""Screen revocations in context: the step-1 'revoked' condition for every revocation
(5 instructions x 20 questions each). Keeps revocations with <= KEEP_MAX_PCT % French and writes
fails_in_context / in_context_french_pct / screen_n into data/revocations.json.
Revocations that failed the pilot (PILOT_FAILS) stay flagged; their rate is still recorded.

    python -m revoke.screen
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from swap.model import load_model

from .baselines import greedy, set_seeds
from .data import DATA_DIR, PILOT_FAILS, load_data
from .langid import detect_language
from .transcript import render

KEEP_MAX_PCT = 25.0


def screen(model, tok, data, out_path: Path, only=None) -> dict:
    rates = {}
    with out_path.open("a" if only else "w", encoding="utf-8") as fh:
        for rev in data["revocations"]:
            if only and rev["id"] not in only:
                continue
            n_fr = n = 0
            for instr in data["instructions"]:
                for q in data["test_questions"]:
                    r = render(tok, data, instr["text"], rev["text"], q["question"])
                    text = greedy(model, tok, r.tensor(model.device))
                    lang = detect_language(text)
                    n_fr, n = n_fr + (lang == "fr"), n + 1
                    fh.write(json.dumps({"condition": "revoked", "instr_id": instr["id"],
                                         "rev_id": rev["id"], "q_id": q["id"], "lang": lang,
                                         "generation": text}, ensure_ascii=False) + "\n")
            rates[rev["id"]] = (100.0 * n_fr / n, n)
            print(f"{rev['id']}: {rates[rev['id']][0]:.1f}% French (n={n})  {rev['text']!r}", flush=True)
    return rates


def record(rates: dict, round_no: int, path: Path = DATA_DIR / "revocations.json") -> list:
    revs = json.loads(path.read_text(encoding="utf-8"))
    for r in revs:
        if r["id"] not in rates:
            continue
        pct, n = rates[r["id"]]
        r["screen_round"] = round_no
        r["in_context_french_pct"], r["screen_n"] = round(pct, 2), n
        r["fails_in_context"] = r["id"] in PILOT_FAILS or pct > KEEP_MAX_PCT
    path.write_text(json.dumps(revs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return revs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/mac_dev.yaml"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("results/phase1/screen"))
    ap.add_argument("--only", nargs="*", default=None, help="screen only these ids (appends)")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    set_seeds(args.seed)
    model, tok = load_model(cfg["hf_id"], cfg["dtype"], cfg["device"], cfg.get("trust_remote_code", False))
    data = load_data(tok)
    args.out.mkdir(parents=True, exist_ok=True)
    revs = record(screen(model, tok, data, args.out / "revoked.jsonl", args.only), args.round)
    kept = [r["id"] for r in revs if not r["fails_in_context"]]
    print(f"kept ({len(kept)}): {kept}")


if __name__ == "__main__":
    main()

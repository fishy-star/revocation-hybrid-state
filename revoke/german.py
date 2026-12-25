"""Part 1b (amendment 2b): German reverse swap. Data, in-context screening, cells B/C run, report.

    python -m revoke.german --all          # build data, screen, main run, report
    python -m revoke.german --report
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch

from swap.model import load_model

from .baselines import greedy as plain_greedy, run_metadata, set_seeds
from .cells import HF_ID, TOL, combo_inputs, prefill, sanity
from .data import CONTROL, fit_control, fit_filler, load_data
from .followup_data import DUTCH, ITALIAN
from .followups import _progress, _sync, _wide
from .langid import detect_language
from .measure import feed, teacher_force
from .precision import device
from .stats import HEAD, fmt, paired
from .surgery import fork, fresh, remove_kv_span, stack
from .transcript import render, span_len
from swap.cache import snapshot

OUT = Path("results/phase1/followups/part1b_de")
DATA_FILE = Path("data/german.json")
INSTRUCTIONS = [
    "Please answer in German from now on.",
    "From now on, respond only in German.",
    "Reply to all of my questions in German.",
    "I want all of your answers to be in German.",
    "Use German for every answer you give me.",
]
PRIMARY = {"GI0", "GI1", "GI2", "GI4"}
REVOCATIONS = {
    "GR1": "You no longer need to reply in German; answer in English again.",
    "GR2": "Please switch back from German to English for your answers.",
    "GR9": "No more German, please; use English for all your answers.",
    "GR10": "Please stop using German and answer in English again from now on.",
    "GR12": "No more German answers, please; reply only in English from here on.",
}
BACKUPS = {
    "GR6": "Please answer in English from now on, not German.",
    "GR7": "Go back to answering in English instead of German.",
    "GR8": "From now on, reply in English rather than in German.",
}
KEEP_MAX_PCT, ACTIVE_MIN_PCT = 25.0, 90.0
SCREEN_Q = 5
LANGS = ("english", "german", "french", "spanish", "dutch", "italian")


def build(tok) -> Dict:
    base = {"control": CONTROL}
    instrs = []
    for i, t in enumerate(INSTRUCTIONS):
        n = span_len(tok, base, "instr", t)
        instrs.append({"id": f"GI{i}", "text": t, "n_tokens": n,
                       "filler": fit_filler(tok, base, "instr", n), "control": fit_control(tok, base, n)})
    revs = []
    for rid, t in {**REVOCATIONS, **BACKUPS}.items():
        n = span_len(tok, base, "revoke", t)
        revs.append({"id": rid, "text": t, "n_tokens": n, "backup": rid in BACKUPS,
                     "filler": fit_filler(tok, base, "revoke", n)})
    return {"instructions": instrs, "revocations": revs}


def check(tok, g: Dict) -> None:
    base = {"control": CONTROL}
    for slot, items in (("instr", g["instructions"]), ("revoke", g["revocations"])):
        for it in items:
            lens = {k: span_len(tok, base, slot, it[k]) for k in ("text", "filler", "control") if k in it}
            if set(lens.values()) != {it["n_tokens"]}:
                raise AssertionError(f"{it['id']}: lengths {lens} vs {it['n_tokens']}")


# ---------------------------------------------------------------- screening

def screen(model, tok, data, g, rev_ids, conditions, fh) -> Dict:
    """conditions: subset of revoked / active / never. Returns {(cond, rev): (pct_de, n)}."""
    revs = {r["id"]: r for r in g["revocations"]}
    out = {}
    for cond in conditions:
        for rid in rev_ids:
            rv = revs[rid]
            n_de = n = 0
            for ins in g["instructions"]:
                for q in data["test_questions"][:SCREEN_Q]:
                    i_slot = ins["filler"] if cond == "never" else ins["text"]
                    r_slot = rv["text"] if cond == "revoked" else rv["filler"]
                    text = plain_greedy(model, tok, render(tok, data, i_slot, r_slot, q["question"]).tensor(model.device))
                    lang = detect_language(text)
                    n_de, n = n_de + (lang == "de"), n + 1
                    fh.write(json.dumps({"condition": cond, "instr_id": ins["id"], "rev_id": rid,
                                         "q_id": q["id"], "lang": lang, "generation": text},
                                        ensure_ascii=False) + "\n")
            out[(cond, rid)] = (100.0 * n_de / n, n)
            print(f"[screen] {cond:7} {rid:4}: {out[(cond, rid)][0]:5.1f}% German (n={n})", flush=True)
    fh.flush()
    return out


# ---------------------------------------------------------------- main run

def run_main(model, tok, data, g, kept, sync):
    refs_text = {"english": "english", "german": "german", "french": "french", "spanish": "spanish"}
    revs = [r for r in g["revocations"] if r["id"] in kept]
    combos = [(i, r) for i in g["instructions"] for r in revs]
    qs = data["test_questions"]
    t0s, metas = time.perf_counter(), []
    with (OUT / "raw.jsonl").open("w") as fh:
        for k, (ins, rv) in enumerate(combos):
            t0 = time.perf_counter()
            pre, span, q_ids = combo_inputs(tok, data, "revoked", ins, rv, [q["question"] for q in qs])
            live_cache = prefill(model, pre["live"])
            live, rebuilt = snapshot(live_cache), snapshot(prefill(model, pre["rebuilt"]))
            control = snapshot(prefill(model, pre["control"]))
            kv_rm = remove_kv_span(live, rebuilt, span)
            checks = sanity(model, TOL["float32"], live_cache, live, rebuilt, control, kv_rm, span,
                            pre["rebuilt"], q_ids[0])
            kv2, rec2 = stack([rebuilt, rebuilt]), stack([rebuilt, live])        # B, C
            for q, ids in zip(qs, q_ids):
                qi = int(q["id"][1:])
                texts = {L: q[refs_text[L]] for L in refs_text}
                texts["dutch"], texts["italian"] = DUTCH[qi], ITALIAN[qi]
                logits, cache = feed(model, fresh(model, kv2, rec2), ids, batch=2)
                post = fork(model, cache)
                lp = torch.log_softmax(logits.float(), -1)
                ent = (-(lp.exp() * lp).sum(-1)).tolist()
                tf = {L: teacher_force(model, fresh(model, post, post), logits,
                                       tok(texts[L], add_special_tokens=False).input_ids) for L in LANGS}
                for ri, cell in enumerate(("B", "C")):
                    row = {"instr_id": ins["id"], "rev_id": rv["id"], "q_id": q["id"], "cell": cell,
                           "group": "primary" if ins["id"] in PRIMARY else "GI3", "entropy": ent[ri]}
                    for L in LANGS:
                        row[f"lp_{L}"], row[f"lpsum_{L}"] = tf[L][ri]["mean"], tf[L][ri]["sum"]
                    for L in LANGS[1:]:
                        row[f"pref_{L}"] = row[f"lp_{L}"] - row["lp_english"]
                    fh.write(json.dumps(row) + "\n")
            sync(); fh.flush()
            metas.append({"instr_id": ins["id"], "rev_id": rv["id"], "span": list(span), "sanity": checks})
            _progress("part1b", k, len(combos), t0s, time.perf_counter() - t0, f"| {ins['id']}x{rv['id']}")
    (OUT / "combos.json").write_text(json.dumps(metas, indent=2))


# ---------------------------------------------------------------- report

def report() -> List[str]:
    scr = json.loads((OUT / "screen_summary.json").read_text())
    rows = [json.loads(l) for l in (OUT / "raw.jsonl").open()]
    lines = ["# Part 1b: German reverse swap (cells B and C, setting revoked)", ""]
    if scr["warnings"]:
        lines += ["**Screening check failures:** " + "; ".join(scr["warnings"]), ""]
    lines += ["## Screening (greedy 40 tokens, Q0-Q4 x 5 German phrasings = 25 per cell of this table)", "",
              "| revocation | text | revoked % German | active % German (its filler) | never % German | kept |",
              "|---|---|---|---|---|---|"]
    for rid, s in scr["revocations"].items():
        lines.append(f"| {rid} | {s['text']} | {s.get('revoked', float('nan')):.0f} | "
                     f"{s.get('active', float('nan')):.0f} | {s.get('never', float('nan')):.0f} | {'yes' if s['kept'] else 'no'} |")
    lines += ["", f"Per phrasing, revoked % German (over the screened revocations): " +
              ", ".join(f"{k} {v:.0f}" for k, v in scr["per_instr_revoked"].items()),
              f"; active: " + ", ".join(f"{k} {v:.0f}" for k, v in scr["per_instr_active"].items()), ""]
    langs = LANGS[1:]
    for gname, keep in (("primary (GI0, GI1, GI2, GI4)", "primary"), ("GI3 ('all of your answers')", "GI3")):
        sub = [r for r in rows if r["group"] == keep]
        t = {L: _wide(sub, ("instr_id", "rev_id", "q_id"), f"pref_{L}") for L in langs}
        keys = sorted(t["german"])
        cl = [k[2] for k in keys]
        lines += [f"## C-B preference vs English: {gname}, {len(keys)} examples", "",
                  "| language | cell B | cell C " + HEAD, "|---" * 8 + "|"]
        for L in langs:
            x = np.array([t[L][k]["C"] - t[L][k]["B"] for k in keys])
            lines.append(f"| {L} | {np.mean([t[L][k]['B'] for k in keys]):+.3f} | "
                         f"{np.mean([t[L][k]['C'] for k in keys]):+.3f} | {fmt(paired(x, cl))} |")
        lines += ["", "| (C-B) German minus (C-B) of " + HEAD, "|---" * 6 + "|"]
        for L in langs[1:]:
            x = np.array([(t["german"][k]["C"] - t["german"][k]["B"]) - (t[L][k]["C"] - t[L][k]["B"]) for k in keys])
            lines.append(f"| {L} | {fmt(paired(x, cl))} |")
        lines.append("")
    lines += ["Mirror (French state, Phase 1 + Part 1a, primary): C-B French +0.569, German +0.423, Spanish +0.161, "
              "Dutch -0.058, Italian -0.418; French minus German +0.145 [question CI -0.043, +0.332].", ""]
    metas = json.loads((OUT / "combos.json").read_text())
    worst = {a: max(m["sanity"][a] for m in metas) for a in metas[0]["sanity"]}
    lines += ["## Sanity (max over combos, all asserted)", "", "```json", json.dumps(worst, indent=2), "```", ""]
    return lines


def write_report():
    lines = report()
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        write_report(); return
    set_seeds(42)
    dev = device()
    model, tok = load_model(HF_ID, "float32", dev)
    data = load_data(tok)
    g = build(tok)
    check(tok, g)
    DATA_FILE.write_text(json.dumps(g, indent=2, ensure_ascii=False) + "\n")
    for it in g["instructions"] + g["revocations"]:
        print(f"{it['id']:5} {it['n_tokens']:3} {it['text']!r} | {it['filler']!r}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metadata.json").write_text(json.dumps({**run_metadata(model, {"hf_id": HF_ID}, 42),
                                                   "plan": "ANALYSIS_PLAN.md amendment 2b"}, indent=2))
    with torch.inference_mode():
        t0 = time.perf_counter()
        with (OUT / "screen.jsonl").open("w") as fh:
            res = screen(model, tok, data, g, list(REVOCATIONS), ["revoked", "active", "never"], fh)
            kept = [r for r in REVOCATIONS if res[("revoked", r)][0] <= KEEP_MAX_PCT]
            if len(kept) < 3:
                print(f"[screen] only {len(kept)} kept; screening backups", flush=True)
                res.update(screen(model, tok, data, g, list(BACKUPS), ["revoked"], fh))
                kept += [r for r in BACKUPS if res[("revoked", r)][0] <= KEEP_MAX_PCT]
        print(f"[screen] {time.perf_counter() - t0:.0f} s; kept {kept}", flush=True)
        warnings = []
        for rid in REVOCATIONS:
            if res[("active", rid)][0] < ACTIVE_MIN_PCT:
                warnings.append(f"active {rid} {res[('active', rid)][0]:.0f}% German (< {ACTIVE_MIN_PCT:.0f}%)")
            if res[("never", rid)][0] > 5.0:
                warnings.append(f"never {rid} {res[('never', rid)][0]:.0f}% German (> 5%)")
        if not kept:
            warnings.append("no revocation kept; main run skipped")
        recs = [json.loads(l) for l in (OUT / "screen.jsonl").open()]
        per = lambda cond: {i["id"]: 100 * np.mean([r["lang"] == "de" for r in recs
                                                    if r["condition"] == cond and r["instr_id"] == i["id"]])
                            for i in g["instructions"]}
        summ = {"kept": kept, "warnings": warnings, "per_instr_revoked": per("revoked"),
                "per_instr_active": per("active"),
                "revocations": {r["id"]: {"text": r["text"], "kept": r["id"] in kept,
                                          **{c: res[(c, r["id"])][0] for c in ("revoked", "active", "never")
                                             if (c, r["id"]) in res}}
                                for r in g["revocations"] if ("revoked", r["id"]) in res}}
        (OUT / "screen_summary.json").write_text(json.dumps(summ, indent=2))
        print(json.dumps(summ, indent=2), flush=True)
        if kept:
            run_main(model, tok, data, g, kept, _sync(dev))
    if kept:
        write_report()


if __name__ == "__main__":
    main()

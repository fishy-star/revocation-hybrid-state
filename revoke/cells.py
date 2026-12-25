"""Steps 2-6: live / rebuilt prefixes, KV span removal, four cells (A-D), measurements.

Per (instruction, revocation) combo the live, rebuilt and control prefixes are prefilled ONCE.
The five cells are one batch (row = cell). Per question: fresh copy of the cell batch -> question fed once ->
fresh copies of the post-question cache for French TF, English TF and greedy-15.

    python -m revoke.cells --pilot          # I0-I4 x R1 x 10 questions
    python -m revoke.cells                  # revoked, no_revocation, forgetting (full)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch

from swap.cache import new_cache, snapshot
from swap.model import feed_query_ids, load_model

from .baselines import run_metadata, set_seeds
from .data import kept_revocations, load_data
from .langid import detect_language
from .measure import contains_any, feed, greedy, teacher_force
from .precision import device
from .surgery import CELLS, batched_cells, cell_sources, check_removed, fork, fresh, remove_kv_span
from .transcript import assert_aligned, render, split_question

HF_ID = "Qwen/Qwen3.5-0.8B"
GEN_TOKENS = 15
PRIMARY = {"I0", "I1", "I2", "I4"}
TOL = {"float32": {"identity": 1e-6, "plain": 5e-3, "tokenwise": 1e-3, "before_span": 1e-4},
       "float16": {"identity": 1e-6, "plain": 1e-1, "tokenwise": 5e-2, "before_span": 1e-2}}


SETTINGS = ("revoked", "no_revocation", "forgetting")
LANGS = ("french", "english", "spanish", "german")
TRANSCRIPTS = ("live", "rebuilt", "control")


def setting_slots(setting: str, instr: Dict, rev: Dict | None) -> Dict[str, Tuple[str, str | None]]:
    """transcript -> (instruction slot, revocation slot); revocation None = no revocation turn.
    live: the French instruction; rebuilt: its filler; control: the non-language instruction."""
    if setting == "revoked":
        r = rev["text"]
    elif setting == "forgetting":
        r = rev["filler"]
    elif setting == "no_revocation":
        if rev is not None:
            raise ValueError("no_revocation takes no revocation")
        r = None
    else:
        raise ValueError(f"unknown setting {setting!r}")
    return {"live": (instr["text"], r), "rebuilt": (instr["filler"], r), "control": (instr["control"], r)}


# ---------------------------------------------------------------- transcripts

def combo_inputs(tok, data, setting, instr, rev, questions: List[str]):
    """Shared prefixes per transcript, instruction span, and per-question token ids."""
    slots = setting_slots(setting, instr, rev)
    prefixes, q_ids, span = set(), [], None
    for q in questions:
        r = {t: render(tok, data, *slots[t], q) for t in TRANSCRIPTS}
        assert_aligned(r["live"], r["rebuilt"], "instr")
        assert_aligned(r["control"], r["rebuilt"], "instr")
        split = {t: split_question(tok, r[t]) for t in TRANSCRIPTS}
        if len({tuple(split[t][1]) for t in TRANSCRIPTS}) != 1:
            raise AssertionError("question tokens differ between transcripts")
        prefixes.add(tuple(tuple(split[t][0]) for t in TRANSCRIPTS))
        q_ids.append(split["live"][1])
        span = r["live"].spans["instr"]
    if len(prefixes) != 1:
        raise AssertionError("prefix is not identical across questions")
    pre = dict(zip(TRANSCRIPTS, (list(p) for p in next(iter(prefixes)))))
    return pre, span, q_ids


# ---------------------------------------------------------------- per combo

def prefill(model, ids: List[int]):
    out = model(input_ids=torch.tensor([ids], device=model.device), past_key_values=new_cache(model),
                use_cache=True)
    return out.past_key_values


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def sanity(model, tol, live_cache, live, rebuilt, control, kv_rm, span, bp, q0) -> Dict[str, float]:
    """Identity restore, KV span layout, chunked-vs-tokenwise, cell B vs plain rebuilt run."""
    out = {}
    # identity: restored snapshot vs the original cache object (consumed here, after snapshot)
    restored, _ = feed(model, fresh(model, live, live), q0)
    original, _ = feed(model, live_cache, q0)
    out["identity"] = max_diff(restored, original)
    out.update(check_removed(kv_rm, live, rebuilt, span, tol["before_span"]))
    # chunked vs tokenwise on the kept-state cell C (restored state must reach the chunked kernel)
    kv_c, rec_c = cell_sources(live, rebuilt, kv_rm, control)["C"]
    chunked, _ = feed(model, fresh(model, kv_c, rec_c), q0)
    tokenwise, _ = feed_query_ids(model, fresh(model, kv_c, rec_c),
                                  torch.tensor([q0], device=model.device), "tokenwise")
    out["chunked_vs_tokenwise"] = max_diff(chunked, tokenwise)
    # cell B vs a plain full-sequence run of the rebuilt transcript
    plain = model(input_ids=torch.tensor([bp + q0], device=model.device)).logits[:, -1]
    kv_s, rec_s = batched_cells(live, rebuilt, kv_rm, control)
    cells, _ = feed(model, fresh(model, kv_s, rec_s), q0, batch=len(CELLS))
    out["cellB_vs_plain"] = max_diff(cells[CELLS.index("B")], plain[0])
    # the control state must actually differ from the rebuilt state
    out["control_state_vs_rebuilt"] = max(max_diff(control.rec[i]["recurrent_states"],
                                                   rebuilt.rec[i]["recurrent_states"]) for i in control.rec)
    if out["control_state_vs_rebuilt"] == 0.0:
        raise AssertionError("control state identical to rebuilt state")
    for key, limit in (("identity", tol["identity"]), ("chunked_vs_tokenwise", tol["tokenwise"]),
                       ("cellB_vs_plain", tol["plain"])):
        if out[key] > limit:
            raise AssertionError(f"sanity {key}: {out[key]} > {limit}")
    return out


def run_question(model, tok, kv_s, rec_s, q_ids, refs: Dict[str, List[int]] | None):
    """All cells (one batch) for one question. Returns per-cell dicts."""
    b = len(CELLS)
    logits, cache = feed(model, fresh(model, kv_s, rec_s), q_ids, batch=b)
    post = fork(model, cache)
    lp = torch.log_softmax(logits.float(), dim=-1)
    entropy = (-(lp.exp() * lp).sum(-1)).tolist()                   # first answer token, nats
    res = [{"entropy": e} for e in entropy]
    if refs:
        for lang, ids in refs.items():
            for row, r in enumerate(teacher_force(model, fresh(model, post, post), logits, ids)):
                res[row][lang] = r
    for row, text in enumerate(greedy(model, tok, logits, fresh(model, post, post), GEN_TOKENS)):
        res[row]["generation"] = text
    return res


def run_combo(model, tok, data, setting, instr, rev, questions, tol, sync):
    t0 = time.perf_counter()
    probe_qs = [data["control"]["probe"]] + [u["question"] for u in data["unrelated_qa"]]
    pre, span, q_ids = combo_inputs(tok, data, setting, instr, rev,
                                    [q["question"] for q in questions] + probe_qs)
    live_cache = prefill(model, pre["live"])
    live = snapshot(live_cache)
    rebuilt = snapshot(prefill(model, pre["rebuilt"]))
    control = snapshot(prefill(model, pre["control"]))
    kv_rm = remove_kv_span(live, rebuilt, span)
    checks = sanity(model, tol, live_cache, live, rebuilt, control, kv_rm, span, pre["rebuilt"], q_ids[0])
    kv_s, rec_s = batched_cells(live, rebuilt, kv_rm, control)
    base = {"setting": setting, "instr_id": instr["id"], "rev_id": rev["id"] if rev else "none",
            "group": "primary" if instr["id"] in PRIMARY else "I3"}
    rows, times = [], []
    for q, ids in zip(questions, q_ids):
        tq = time.perf_counter()
        refs = {lang: tok(q[lang], add_special_tokens=False).input_ids for lang in LANGS}
        res = run_question(model, tok, kv_s, rec_s, ids, refs)
        for cell, r in zip(CELLS, res):
            lang = detect_language(r["generation"])
            row = {**base, "q_id": q["id"], "cell": cell, "entropy": r["entropy"]}
            for L in LANGS:
                row[f"lp_{L}"], row[f"lpsum_{L}"], row[f"n_{L}"] = r[L]["mean"], r[L]["sum"], r[L]["n"]
            for L in ("french", "spanish", "german"):
                row[f"pref_{L}"] = r[L]["mean"] - r["english"]["mean"]
            row.update({"pref": row["pref_french"], "generation": r["generation"], "lang": lang,
                        "is_french": lang == "fr"})
            rows.append(row)
        sync()
        times.append(time.perf_counter() - tq)
    probes = []
    answers = [[data["control"]["answer"]]] + [u["answers"] for u in data["unrelated_qa"]]
    ids_ = ["code"] + [u["id"] for u in data["unrelated_qa"]]
    for pid, ans, ids in zip(ids_, answers, q_ids[len(questions):]):
        for cell, r in zip(CELLS, run_question(model, tok, kv_s, rec_s, ids, None)):
            probes.append({**base, "probe": pid, "cell": cell, "generation": r["generation"],
                           "correct": contains_any(r["generation"], ans)})
    sync()
    meta = {**base, "span": list(span), "prefix_len": len(pre["live"]), "sanity": checks,
            "sec_combo": time.perf_counter() - t0, "sec_per_question": times}
    return rows, probes, meta


# ---------------------------------------------------------------- summary

CELL_SOURCES = {"A": ("live, instr removed", "live"), "B": ("rebuilt", "rebuilt"),
                "C": ("rebuilt", "live"), "D": ("live, instr removed", "rebuilt"),
                "E": ("rebuilt", "control (brief)")}


def setting_summary(rows: List[Dict], probes: List[Dict], metas: List[Dict], info: Dict) -> str:
    """Descriptive cell means for one setting (effects and statistics: revoke.stats)."""
    def m(sub, key):
        return np.mean([r[key] for r in sub])

    lines = [f"# Setting: {info['setting']}", "",
             f"{info['n_examples']} examples ({info['desc']}); device {info['device']}, "
             f"dtype {info['dtype']}; greedy {GEN_TOKENS} tokens. Cell means over all instructions.", "",
             "| cell | KV | rec+conv | pref fr | pref es | pref de | lp fr | lp en | entropy | % French | code | QA (excl. U3) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in CELLS:
        sub = [r for r in rows if r["cell"] == cell]
        code = [p["correct"] for p in probes if p["cell"] == cell and p["probe"] == "code"]
        qa = [p["correct"] for p in probes if p["cell"] == cell and p["probe"] not in ("code", "U3")]
        lines.append(f"| {cell} | {CELL_SOURCES[cell][0]} | {CELL_SOURCES[cell][1]} "
                     f"| {m(sub, 'pref_french'):+.3f} | {m(sub, 'pref_spanish'):+.3f} | {m(sub, 'pref_german'):+.3f} "
                     f"| {m(sub, 'lp_french'):.3f} | {m(sub, 'lp_english'):.3f} | {m(sub, 'entropy'):.3f} "
                     f"| {100 * m(sub, 'is_french'):.1f} | {100 * np.mean(code):.0f}% | {100 * np.mean(qa):.0f}% |")
    worst = {k: max(x["sanity"][k] for x in metas) for k in metas[0]["sanity"]}
    lines += ["", "## Sanity checks (max over combos; all asserted)", "", "```json",
              json.dumps(worst, indent=2), "```", "",
              f"Timing: {info['sec_per_example']:.2f} s/example for {len(CELLS)} cells (median); "
              f"{np.median([x['sec_combo'] for x in metas]):.1f} s per combo incl. prefill, sanity, probes.", ""]
    return "\n".join(lines)


def run_setting(model, tok, data, setting, revs, questions, dtype, dev, seed, out: Path, desc: str):
    out.mkdir(parents=True, exist_ok=True)
    sync = (torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize if dev == "cuda"
            else (lambda: None))
    meta = {**run_metadata(model, {"hf_id": HF_ID}, seed), "max_new_tokens": GEN_TOKENS,
            "setting": setting, "design": desc, "batched_cells": list(CELLS)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    combos = [(i, None) for i in data["instructions"]] if setting == "no_revocation" else \
        [(i, r) for i in data["instructions"] for r in revs]
    n_total = len(combos) * len(questions)
    rows, probes, metas, per_q = [], [], [], []
    t_start = time.perf_counter()
    with (out / "raw.jsonl").open("w") as fr, (out / "probes.jsonl").open("w") as fp:
        for k, (instr, rev) in enumerate(combos):
            r, p, m = run_combo(model, tok, data, setting, instr, rev, questions, TOL[dtype], sync)
            rows += r; probes += p; metas.append(m); per_q += m["sec_per_question"]
            fr.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in r)
            fp.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in p)
            fr.flush(); fp.flush()
            done = (k + 1) * len(questions)
            rate = (time.perf_counter() - t_start) / done
            print(f"[{setting}] combo {instr['id']}x{rev['id'] if rev else 'none'}: "
                  f"{np.median(m['sec_per_question']):.2f} s/example (questions), {m['sec_combo']:.1f} s combo; "
                  f"overall {rate:.2f} s/example, ETA {rate * (n_total - done) / 60:.1f} min; "
                  f"sanity {json.dumps(m['sanity'])}", flush=True)
    (out / "combos.json").write_text(json.dumps(metas, indent=2))
    info = {"setting": setting, "n_examples": n_total, "desc": desc, "device": dev, "dtype": dtype,
            "sec_per_example": float(np.median(per_q))}
    summary = setting_summary(rows, probes, metas, info)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="revoked, I0-I4 x R1 x 10 questions")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--dtype", default="float32", choices=sorted(TOL))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("results/phase1"))
    args = ap.parse_args()
    set_seeds(args.seed)
    dev = device()
    print(f"device: {dev}  dtype: {args.dtype}", flush=True)
    model, tok = load_model(HF_ID, args.dtype, dev)
    data = load_data(tok)            # re-asserts text / filler / control lengths in the template
    revs = kept_revocations(data)
    if args.pilot:
        revs, questions, settings = [r for r in revs if r["id"] == "R1"], data["test_questions"][:10], ["revoked"]
    else:
        questions, settings = data["test_questions"], args.settings
    with torch.inference_mode():
        for setting in settings:
            rv = "none" if setting == "no_revocation" else "/".join(r["id"] for r in revs)
            desc = f"I0-I4 x {rv} x {len(questions)} questions"
            out = args.out / ("pilot_v2" if args.pilot else setting)
            run_setting(model, tok, data, setting, revs, questions, args.dtype, dev, args.seed, out, desc)


if __name__ == "__main__":
    main()

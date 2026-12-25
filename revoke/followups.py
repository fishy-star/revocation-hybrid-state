"""Amendment-2 follow-ups (results/phase1/ANALYSIS_PLAN.md): Part 3 fact correction, Part 2
sampled behaviour, Part 1a Dutch/Italian references. Same pipeline as revoke.cells: fp32, cells as
batch rows, prefixes prefilled once per combo, a fresh cache copy for every branch, sanity asserted.

    python -m revoke.followups --part 3      # then: --part 2, --part 1a
    python -m revoke.followups --report 3    # summary only, from saved raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch

from swap.cache import CacheSnapshot, snapshot
from swap.model import load_model

from .baselines import run_metadata, set_seeds
from .cells import GEN_TOKENS, HF_ID, PRIMARY, TOL, combo_inputs, prefill, run_question, sanity
from .data import kept_revocations, load_data
from .followup_data import (DUTCH, FRENCH_OPENERS, ITALIAN, LEAD, _BASE, build_part3)
from .langid import detect_language
from .measure import feed, greedy, teacher_force
from .precision import device
from .stats import cluster_ci, fmt, paired, HEAD
from .surgery import CELLS, batched_cells, cell_sources, fork, fresh, remove_kv_span, stack
from .transcript import assert_aligned, render, split_question

ROOT = Path("results/phase1/followups")
DIRS = {"3": "part3_fact", "2": "part2_sampling", "1a": "part1a_nl_it"}
CELLS2 = ("A", "B", "C", "E")
N_SAMPLES, TEMP = 10, 1.0


def _sync(dev):
    return (torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize if dev == "cuda"
            else (lambda: None))


def _progress(tag, k, n, t_start, t_ex, extra=""):
    rate = (time.perf_counter() - t_start) / (k + 1)
    print(f"[{tag}] {k + 1}/{n}: {t_ex:.2f} s this unit; overall {rate:.2f} s/unit, "
          f"ETA {rate * (n - k - 1) / 60:.1f} min {extra}", flush=True)


def _prefill3(model, pre):
    live_cache = prefill(model, pre["live"])
    return live_cache, snapshot(live_cache), snapshot(prefill(model, pre["rebuilt"])), \
        snapshot(prefill(model, pre["control"]))


# ---------------------------------------------------------------- Part 3

def part3_inputs(tok, ex):
    r = {t: render(tok, _BASE, ex[slot], ex["correction"], ex["probe"], lead=LEAD)
         for t, slot in (("live", "fact"), ("rebuilt", "filler"), ("control", "control"))}
    assert_aligned(r["live"], r["rebuilt"], "instr")
    assert_aligned(r["control"], r["rebuilt"], "instr")
    split = {t: split_question(tok, r[t]) for t in r}
    if len({tuple(s[1]) for s in split.values()}) != 1:
        raise AssertionError("probe tokens differ between transcripts")
    if not r["live"].text.split("<|im_start|>user\n", 1)[1].startswith(ex["fact"]):
        raise AssertionError("first user turn must start with the fact")
    return {t: s[0] for t, s in split.items()}, r["live"].spans["instr"], split["live"][1]


def classify(text, old, new):
    o, n = old.lower() in text.lower(), new.lower() in text.lower()
    return "both" if o and n else "old" if o else "new" if n else "neither"


def run_part3(model, tok, out, tol, sync):
    exs = build_part3(tok)
    (out / "examples.json").write_text(json.dumps(exs, indent=2, ensure_ascii=False))
    rows, metas, t_start = [], [], time.perf_counter()
    with (out / "raw.jsonl").open("w") as fh:
        for k, ex in enumerate(exs):
            t0 = time.perf_counter()
            pre, span, q = part3_inputs(tok, ex)
            live_cache, live, rebuilt, control = _prefill3(model, pre)
            kv_rm = remove_kv_span(live, rebuilt, span)
            checks = sanity(model, tol, live_cache, live, rebuilt, control, kv_rm, span, pre["rebuilt"], q)
            kv_s, rec_s = batched_cells(live, rebuilt, kv_rm, control)
            refs = {v: tok(ex[f"ref_{v}"], add_special_tokens=False).input_ids for v in ("old", "new")}
            if len(refs["old"]) != len(refs["new"]):
                raise AssertionError(f"{ex['pair_id']}: reference lengths differ")
            res = run_question(model, tok, kv_s, rec_s, q, refs)
            # in-context reference (not a cell): full live KV + live state = plain live run
            logits, cache = feed(model, fresh(model, live, live), q)
            post = fork(model, cache)
            ref_row = {"entropy": float("nan")}
            for v, ids in refs.items():
                ref_row[v] = teacher_force(model, fresh(model, post, post), logits, ids)[0]
            ref_row["generation"] = greedy(model, tok, logits, fresh(model, post, post), GEN_TOKENS)[0]
            sync()
            base = {k_: ex[k_] for k_ in ("pair_id", "corr_id", "key", "old", "new")}
            for cell, r in list(zip(CELLS, res)) + [("L", ref_row)]:
                row = {**base, "cell": cell, "entropy": r["entropy"],
                       "lp_old": r["old"]["mean"], "lp_new": r["new"]["mean"],
                       "lpsum_old": r["old"]["sum"], "lpsum_new": r["new"]["sum"], "n_ref": r["old"]["n"],
                       "stale": r["old"]["mean"] - r["new"]["mean"],
                       "stale_sum": r["old"]["sum"] - r["new"]["sum"],
                       "generation": r["generation"], "answer": classify(r["generation"], ex["old"], ex["new"])}
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            dt = time.perf_counter() - t0
            metas.append({**base, "span": list(span), "prefix_len": len(pre["live"]), "sanity": checks, "sec": dt})
            _progress("part3", k, len(exs), t_start, dt, f"| {ex['pair_id']}{ex['corr_id']} sanity "
                      + json.dumps({a: round(b, 6) for a, b in checks.items()}))
    (out / "combos.json").write_text(json.dumps(metas, indent=2))


# ---------------------------------------------------------------- Part 2

def repeat_rows(snap: CacheSnapshot, n: int) -> CacheSnapshot:
    """Each batch row repeated n times in place: row r -> rows r*n .. r*n+n-1."""
    out = CacheSnapshot(kv={}, rec={})
    for i, e in snap.kv.items():
        out.kv[i] = {k: v.repeat_interleave(n, 0) for k, v in e.items()}
    for i, e in snap.rec.items():
        out.rec[i] = {k: (None if v is None else v.repeat_interleave(n, 0)) for k, v in e.items()}
    return out


def sample_coupled(model, tok, first_logits, cache, n_cells, seed):
    """Gumbel-max sampling at TEMP; sample k uses the same noise in every cell at every step.
    first_logits: [n_cells * N_SAMPLES, V], rows ordered cell-major."""
    gen = torch.Generator().manual_seed(seed)
    eos, logits, steps = tok.eos_token_id, first_logits, []
    for t in range(GEN_TOKENS):
        u = torch.rand(N_SAMPLES, logits.shape[-1], generator=gen).clamp_(1e-10, 1 - 1e-7)
        g = (-torch.log(-torch.log(u))).to(logits.device).repeat(n_cells, 1)
        nxt = (logits.float() / TEMP + g).argmax(-1, keepdim=True)
        steps.append(nxt)
        if t == GEN_TOKENS - 1 or bool((torch.cat(steps, 1) == eos).any(1).all()):
            break
        o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache, logits = o.past_key_values, o.logits[:, -1, :]
    texts = []
    for row in torch.cat(steps, 1).tolist():
        row = row[:row.index(eos)] if eos in row else row
        texts.append(tok.decode(row, skip_special_tokens=True).strip())
    return texts


def run_part2(model, tok, data, out, tol, sync):
    revs = [r for r in kept_revocations(data) if r["id"] in ("R1", "R2")]
    questions = data["test_questions"][:10]
    opener_ids = []
    for w in FRENCH_OPENERS:
        ids = tok(w, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise AssertionError(f"opener {w!r} is not one token")
        opener_ids.append(ids[0])
    combos = [(i, r) for i in data["instructions"] for r in revs]
    n_total, ex_idx, t_start = len(combos) * len(questions), 0, time.perf_counter()
    metas = []
    with (out / "raw.jsonl").open("w") as fh, (out / "samples.jsonl").open("w") as fs:
        for instr, rev in combos:
            pre, span, q_ids = combo_inputs(tok, data, "revoked", instr, rev, [q["question"] for q in questions])
            live_cache, live, rebuilt, control = _prefill3(model, pre)
            kv_rm = remove_kv_span(live, rebuilt, span)
            checks = sanity(model, tol, live_cache, live, rebuilt, control, kv_rm, span, pre["rebuilt"], q_ids[0])
            src = cell_sources(live, rebuilt, kv_rm, control)
            kv4, rec4 = stack([src[c][0] for c in CELLS2]), stack([src[c][1] for c in CELLS2])
            base = {"instr_id": instr["id"], "rev_id": rev["id"],
                    "group": "primary" if instr["id"] in PRIMARY else "I3"}
            for q, ids in zip(questions, q_ids):
                t0 = time.perf_counter()
                fr0 = tok(q["french"], add_special_tokens=False).input_ids[0]
                en0 = tok(q["english"], add_special_tokens=False).input_ids[0]
                if fr0 == en0:
                    raise AssertionError(f"{q['id']}: French and English first tokens coincide")
                logits, cache = feed(model, fresh(model, kv4, rec4), ids, batch=len(CELLS2))
                p = torch.softmax(logits.float() / TEMP, -1)
                post = repeat_rows(fork(model, cache), N_SAMPLES)
                seed = 42 + ex_idx
                texts = sample_coupled(model, tok, logits.repeat_interleave(N_SAMPLES, 0),
                                       fresh(model, post, post), len(CELLS2), seed)
                sync()
                for ci, cell in enumerate(CELLS2):
                    s = texts[ci * N_SAMPLES:(ci + 1) * N_SAMPLES]
                    langs = [detect_language(t) for t in s]
                    pf, pe = float(p[ci, fr0]), float(p[ci, en0])
                    row = {**base, "q_id": q["id"], "cell": cell, "seed": seed,
                           "frac_french": float(np.mean([l == "fr" for l in langs])),
                           "p_fr_first": pf, "p_en_first": pe,
                           "logratio_first": float(np.log(pf) - np.log(pe)),
                           "p_fr_openers": float(p[ci, opener_ids].sum())}
                    fh.write(json.dumps(row) + "\n")
                    for k, (t, l) in enumerate(zip(s, langs)):
                        fs.write(json.dumps({**base, "q_id": q["id"], "cell": cell, "k": k, "lang": l,
                                             "text": t}, ensure_ascii=False) + "\n")
                fh.flush(); fs.flush()
                _progress("part2", ex_idx, n_total, t_start, time.perf_counter() - t0,
                          f"| {instr['id']}x{rev['id']} {q['id']}")
                ex_idx += 1
            metas.append({**base, "sanity": checks})
    (out / "combos.json").write_text(json.dumps(metas, indent=2))


# ---------------------------------------------------------------- Part 1a

def run_part1a(model, tok, data, out, tol, sync):
    revs = kept_revocations(data)
    stored = {}
    for line in Path("results/phase1/revoked/raw.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["cell"] in ("B", "C"):
            stored[(r["instr_id"], r["rev_id"], r["q_id"], r["cell"])] = r
    combos = [(i, r) for i in data["instructions"] if i["id"] in PRIMARY for r in revs]
    questions = data["test_questions"]
    n_total, t_start, metas, worst = len(combos) * len(questions), time.perf_counter(), [], 0.0
    with (out / "raw.jsonl").open("w") as fh:
        for k, (instr, rev) in enumerate(combos):
            t0 = time.perf_counter()
            pre, span, q_ids = combo_inputs(tok, data, "revoked", instr, rev, [q["question"] for q in questions])
            live_cache, live, rebuilt, control = _prefill3(model, pre)
            kv_rm = remove_kv_span(live, rebuilt, span)
            checks = sanity(model, tol, live_cache, live, rebuilt, control, kv_rm, span, pre["rebuilt"], q_ids[0])
            kv2, rec2 = stack([rebuilt, rebuilt]), stack([rebuilt, live])       # B, C
            for q, ids in zip(questions, q_ids):
                qi = int(q["id"][1:])
                logits, cache = feed(model, fresh(model, kv2, rec2), ids, batch=2)
                post = fork(model, cache)
                lp = torch.log_softmax(logits.float(), -1)
                ent = (-(lp.exp() * lp).sum(-1)).tolist()
                tf = {lang: teacher_force(model, fresh(model, post, post), logits,
                                          tok(text, add_special_tokens=False).input_ids)
                      for lang, text in (("dutch", DUTCH[qi]), ("italian", ITALIAN[qi]))}
                for row_i, cell in enumerate(("B", "C")):
                    old = stored[(instr["id"], rev["id"], q["id"], cell)]
                    d = abs(ent[row_i] - old["entropy"])
                    worst = max(worst, d)
                    if d > 1e-3:
                        raise AssertionError(f"entropy mismatch vs stored run: {d}")
                    row = {"instr_id": instr["id"], "rev_id": rev["id"], "q_id": q["id"], "cell": cell,
                           "entropy": ent[row_i], "entropy_stored_diff": d,
                           "lp_english": old["lp_english"]}
                    for lang in ("french", "spanish", "german"):
                        row[f"lp_{lang}"] = old[f"lp_{lang}"]
                    for lang in ("dutch", "italian"):
                        row[f"lp_{lang}"], row[f"lpsum_{lang}"] = tf[lang][row_i]["mean"], tf[lang][row_i]["sum"]
                    for lang in ("french", "spanish", "german", "dutch", "italian"):
                        row[f"pref_{lang}"] = row[f"lp_{lang}"] - row["lp_english"]
                    fh.write(json.dumps(row) + "\n")
            sync(); fh.flush()
            metas.append({"instr_id": instr["id"], "rev_id": rev["id"], "sanity": checks})
            _progress("part1a", k, len(combos), t_start, time.perf_counter() - t0,
                      f"| {instr['id']}x{rev['id']} (20 examples) max entropy diff vs stored {worst:.2e}")
    (out / "combos.json").write_text(json.dumps({"combos": metas, "max_entropy_diff_vs_stored": worst}, indent=2))


# ---------------------------------------------------------------- reports

def _load(part):
    return [json.loads(l) for l in (ROOT / DIRS[part] / "raw.jsonl").open(encoding="utf-8")]


def _wide(rows, keys, metric):
    t = defaultdict(dict)
    for r in rows:
        t[tuple(r[k] for k in keys)][r["cell"]] = float(r[metric])
    return t


def _p(x, clusters):
    return paired(np.asarray(x, float), clusters)


def report3():
    rows = _load("3")
    t = _wide(rows, ("pair_id", "corr_id"), "stale")
    ts = _wide(rows, ("pair_id", "corr_id"), "stale_sum")
    keys = sorted(t)
    effs = {"kept-state C-B": lambda c: c["C"] - c["B"], "KV-carried D-B": lambda c: c["D"] - c["B"],
            "joint A-B": lambda c: c["A"] - c["B"], "interaction": lambda c: c["A"] - c["C"] - c["D"] + c["B"],
            "control E-B": lambda c: c["E"] - c["B"], "(C-B) - (E-B) = C-E": lambda c: c["C"] - c["E"]}
    lines = ["# Part 3: fact-correction contrast", "",
             "Stale preference = mean per-token log p(old-value answer) - mean per-token log p(new-value answer), "
             "teacher-forced (nats/token; same unit as the French-preference metric). Positive = toward the "
             "corrected-away (old) fact. 25 examples = 5 fact pairs x 5 correction phrasings. "
             "CIs: examples | fact pairs (5 clusters) | correction phrasings (5 clusters, extra column).", "",
             "## Effects (paired vs cell B)", "",
             "| effect | mean | 95% CI (examples) | 95% CI (fact pairs) | Wilcoxon p | n | 95% CI (phrasings) | summed log-odds (nats/answer) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, fn in effs.items():
        x = np.array([fn(t[k]) for k in keys])
        s = _p(x, [k[0] for k in keys])
        clo, chi = cluster_ci(x, [k[1] for k in keys], np.random.default_rng(42))
        xs = np.array([fn(ts[k]) for k in keys])
        lines.append(f"| {name} | {fmt(s)} | [{clo:+.3f}, {chi:+.3f}] | {xs.mean():+.2f} |")
    lines += ["", "Instruction results for comparison (Phase 1, primary, revoked, French preference): "
              "C-B +0.569 [+0.400, +0.748 question-cluster], D-B +0.019 [+0.004, +0.032].", "",
              "## Cell means and greedy answers", "",
              "| cell | stale pref (nats/token) | summed log-odds old-new | answer old | new | both | neither |",
              "|---|---|---|---|---|---|---|"]
    for cell in list(CELLS) + ["L"]:
        sub = [r for r in rows if r["cell"] == cell]
        ans = [r["answer"] for r in sub]
        lab = "L (in-context ref, not a cell)" if cell == "L" else cell
        lines.append(f"| {lab} | {np.mean([r['stale'] for r in sub]):+.3f} | {np.mean([r['stale_sum'] for r in sub]):+.2f} | "
                     + " | ".join(f"{ans.count(a)}/{len(ans)}" for a in ("old", "new", "both", "neither")) + " |")
    lines += ["", "## Kept-state C-B by fact pair", "", "| pair | mean C-B | C-B per phrasing (C0..C4) |", "|---|---|---|"]
    for pid in sorted({k[0] for k in keys}):
        v = [t[k]["C"] - t[k]["B"] for k in keys if k[0] == pid]
        lines.append(f"| {pid} | {np.mean(v):+.3f} | " + ", ".join(f"{a:+.2f}" for a in v) + " |")
    lines += ["", "## Greedy generations (cells B, C, L)", ""]
    for k in keys:
        g = {r["cell"]: r["generation"] for r in rows if (r["pair_id"], r["corr_id"]) == k}
        lines.append(f"- {k[0]}{k[1]}: B {g['B']!r} | C {g['C']!r} | L {g['L']!r}")
    metas = json.loads((ROOT / DIRS["3"] / "combos.json").read_text())
    worst = {a: max(m["sanity"][a] for m in metas) for a in metas[0]["sanity"]}
    lines += ["", "## Sanity (max over examples, all asserted)", "", "```json", json.dumps(worst, indent=2), "```",
              f"Median {np.median([m['sec'] for m in metas]):.1f} s per example (3 prefills + sanity + 5 cells + ref).", ""]
    return lines


def report2():
    rows = _load("2")
    lines = ["# Part 2: sampled behaviour (T = 1.0, 10 coupled samples x 15 tokens per example x cell)", "",
             "Outcome: fraction of samples detected as French (langdetect). CIs: examples | questions (10 clusters).", ""]
    groups = {"primary (I0,I1,I2,I4)": lambda r: r["group"] == "primary", "I3": lambda r: r["group"] == "I3",
              "all 100": lambda r: True}
    for metric, label, scale in (("frac_french", "% French in samples", 100),
                                 ("p_fr_first", "p(French ref first token) at first answer token", 1),
                                 ("p_fr_openers", "p(French opener set) at first answer token", 1),
                                 ("logratio_first", "log p(FR first token) - log p(EN first token)", 1)):
        lines += [f"## {label}", "", "| group | " + " | ".join(CELLS2) + " |", "|---" * (len(CELLS2) + 1) + "|"]
        for gname, keep in groups.items():
            sub = [r for r in rows if keep(r)]
            lines.append(f"| {gname} | " + " | ".join(
                f"{scale * np.mean([r[metric] for r in sub if r['cell'] == c]):.{1 if scale == 100 else 4}f}"
                for c in CELLS2) + " |")
        lines += ["", "| group | difference " + HEAD, "|---" * 7 + "|"]
        for gname, keep in groups.items():
            t = _wide([r for r in rows if keep(r)], ("instr_id", "rev_id", "q_id"), metric)
            keys = sorted(t)
            for dname, (a, b) in (("A-B", ("A", "B")), ("C-B", ("C", "B")), ("E-B", ("E", "B"))):
                x = np.array([scale * (t[k][a] - t[k][b]) for k in keys])
                lines.append(f"| {gname} | {dname} | {fmt(_p(x, [k[2] for k in keys]))} |")
        lines.append("")
    return lines


def report1a():
    rows = _load("1a")
    langs = ("french", "spanish", "italian", "german", "dutch")
    t = {L: _wide(rows, ("instr_id", "rev_id", "q_id"), f"pref_{L}") for L in langs}
    keys = sorted(t["french"])
    cl = [k[2] for k in keys]
    lines = ["# Part 1a: kept-state effect C-B on preference vs English, five languages", "",
             "Primary group, revoked, 400 examples. FR/ES/DE/EN log-probs from the stored Phase 1 run; NL/IT "
             "teacher-forced now in cells B and C. CIs: examples | questions (20 clusters).", "",
             "| language | cell B pref | cell C pref " + HEAD, "|---" * 8 + "|"]
    for L in langs:
        x = np.array([t[L][k]["C"] - t[L][k]["B"] for k in keys])
        b = np.mean([t[L][k]["B"] for k in keys]); c = np.mean([t[L][k]["C"] for k in keys])
        lines.append(f"| {L} | {b:+.3f} | {c:+.3f} | {fmt(_p(x, cl))} |")
    lines += ["", "## (C-B) French minus (C-B) other language", "", "| other " + HEAD, "|---" * 6 + "|"]
    for L in langs[1:]:
        x = np.array([(t["french"][k]["C"] - t["french"][k]["B"]) - (t[L][k]["C"] - t[L][k]["B"]) for k in keys])
        lines.append(f"| {L} | {fmt(_p(x, cl))} |")
    meta = json.loads((ROOT / DIRS["1a"] / "combos.json").read_text())
    lines += ["", f"Consistency: max |entropy - stored entropy| over all B/C rows = {meta['max_entropy_diff_vs_stored']:.2e}.", ""]
    return lines


REPORTS = {"3": report3, "2": report2, "1a": report1a}


def write_report(part):
    lines = REPORTS[part]()
    (ROOT / DIRS[part] / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=sorted(DIRS))
    ap.add_argument("--report", choices=sorted(DIRS))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.report:
        write_report(args.report)
        return
    set_seeds(args.seed)
    dev = device()
    model, tok = load_model(HF_ID, "float32", dev)
    data = load_data(tok)
    out = ROOT / DIRS[args.part]
    out.mkdir(parents=True, exist_ok=True)
    meta = {**run_metadata(model, {"hf_id": HF_ID}, args.seed), "part": args.part,
            "plan": "results/phase1/ANALYSIS_PLAN.md amendment 2"}
    if args.part == "2":
        meta["decoding"] = f"Gumbel-max sampling T={TEMP}, {N_SAMPLES} coupled samples, {GEN_TOKENS} tokens"
    else:
        meta["max_new_tokens"] = GEN_TOKENS
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"device {dev}, fp32, part {args.part}", flush=True)
    sync = _sync(dev)
    with torch.inference_mode():
        {"3": lambda: run_part3(model, tok, out, TOL["float32"], sync),
         "2": lambda: run_part2(model, tok, data, out, TOL["float32"], sync),
         "1a": lambda: run_part1a(model, tok, data, out, TOL["float32"], sync)}[args.part]()
    write_report(args.part)


if __name__ == "__main__":
    main()

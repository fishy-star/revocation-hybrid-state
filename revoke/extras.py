"""Amendment-2b extras: Part 3 value-token rescore, Part 2 A-B restated, Italian per-token check.

    python -m revoke.extras
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch

from swap.cache import snapshot
from swap.model import load_model

from .cells import HF_ID, PRIMARY, combo_inputs, prefill
from .data import kept_revocations, load_data
from .followup_data import FRENCH_OPENERS, ITALIAN, build_part3
from .followups import ROOT, _sync, part3_inputs
from .measure import _ids, feed
from .precision import device
from .stats import HEAD, cluster_ci, fmt, paired
from .surgery import CELLS, batched_cells, fork, fresh, remove_kv_span, stack

OUT = ROOT / "extras"


def tf_tokens(model, cache, first_logits, ref_ids):
    """Per-token log p(ref) [B, n], one forward pass over ref[:-1] (same as measure.teacher_force)."""
    b = first_logits.shape[0]
    logits = first_logits.float()[:, None, :]
    if len(ref_ids) > 1:
        rest = model(input_ids=_ids(model, ref_ids[:-1], b), past_key_values=cache, use_cache=True).logits.float()
        logits = torch.cat([logits, rest], 1)
    lp = torch.log_softmax(logits, -1)
    tgt = torch.tensor(ref_ids, device=lp.device)[None, :, None].expand(b, -1, 1)
    return lp.gather(2, tgt)[..., 0].cpu().numpy()


def rescore_part3(model, tok, sync):
    stored = {}
    for l in (ROOT / "part3_fact" / "raw.jsonl").open():
        r = json.loads(l)
        stored[(r["pair_id"], r["corr_id"], r["cell"])] = r
    rows, worst = [], 0.0
    for ex in build_part3(tok):
        pre, span, q = part3_inputs(tok, ex)
        live_cache = prefill(model, pre["live"])
        live, rebuilt = snapshot(live_cache), snapshot(prefill(model, pre["rebuilt"]))
        control = snapshot(prefill(model, pre["control"]))
        kv_rm = remove_kv_span(live, rebuilt, span)
        kv_s, rec_s = batched_cells(live, rebuilt, kv_rm, control)
        ids = {v: tok(ex[f"ref_{v}"], add_special_tokens=False).input_ids for v in ("old", "new")}
        diff = [i for i, (a, b) in enumerate(zip(ids["old"], ids["new"])) if a != b]
        per = {}
        logits, cache = feed(model, fresh(model, kv_s, rec_s), q, batch=len(CELLS))
        post = fork(model, cache)
        lg, cl = feed(model, fresh(model, live, live), q)
        pl = fork(model, cl)
        for v in ("old", "new"):
            a = tf_tokens(model, fresh(model, post, post), logits, ids[v])
            b = tf_tokens(model, fresh(model, pl, pl), lg, ids[v])
            per[v] = np.concatenate([a, b], 0)                       # rows: A B C D E L
        sync()
        for ri, cell in enumerate(list(CELLS) + ["L"]):
            s = stored[(ex["pair_id"], ex["corr_id"], cell)]
            worst = max(worst, abs(per["old"][ri].mean() - s["lp_old"]), abs(per["new"][ri].mean() - s["lp_new"]))
            d = per["old"][ri] - per["new"][ri]
            rows.append({"pair_id": ex["pair_id"], "corr_id": ex["corr_id"], "cell": cell,
                         "value_positions": diff, "n_value": len(diff),
                         "stale_value": float(d[diff].mean()), "stale_full": float(d.mean()),
                         "tok_old": per["old"][ri].tolist(), "tok_new": per["new"][ri].tolist()})
    if worst > 1e-4:
        raise AssertionError(f"part 3 recompute differs from stored by {worst}")
    return rows, worst


def italian_check(model, tok, data, sync):
    stored = {}
    for l in (ROOT / "part1a_nl_it" / "raw.jsonl").open():
        r = json.loads(l)
        stored[(r["instr_id"], r["rev_id"], r["q_id"], r["cell"])] = r["lp_italian"]
    opener_ids = {tok(w, add_special_tokens=False).input_ids[0] for w in FRENCH_OPENERS}
    qs = data["test_questions"]
    rows, worst = [], 0.0
    for ins in [i for i in data["instructions"] if i["id"] in PRIMARY]:
        for rv in kept_revocations(data):
            pre, span, q_ids = combo_inputs(tok, data, "revoked", ins, rv, [q["question"] for q in qs])
            live, rebuilt = snapshot(prefill(model, pre["live"])), snapshot(prefill(model, pre["rebuilt"]))
            kv2, rec2 = stack([rebuilt, rebuilt]), stack([rebuilt, live])
            for q, ids in zip(qs, q_ids):
                ref = tok(ITALIAN[int(q["id"][1:])], add_special_tokens=False).input_ids
                logits, cache = feed(model, fresh(model, kv2, rec2), ids, batch=2)
                post = fork(model, cache)
                t = tf_tokens(model, fresh(model, post, post), logits, ref)
                for ri, cell in enumerate(("B", "C")):
                    worst = max(worst, abs(t[ri].mean() - stored[(ins["id"], rv["id"], q["id"], cell)]))
                rows.append({"instr_id": ins["id"], "rev_id": rv["id"], "q_id": q["id"],
                             "french_looking": ref[0] in opener_ids, "first_token": tok.decode([ref[0]]),
                             "first_CmB": float(t[1, 0] - t[0, 0]),
                             "rest_CmB": float(t[1, 1:].mean() - t[0, 1:].mean()),
                             "all_CmB": float(t[1].mean() - t[0].mean())})
            sync()
            print(f"[italian] {ins['id']}x{rv['id']} done", flush=True)
    if worst > 1e-4:
        raise AssertionError(f"italian recompute differs from Part 1a by {worst}")
    return rows, worst


def report(p3, w3, it, wi):
    lines = ["# Amendment-2b extras", ""]
    # 1. Part 3 rescore
    t = {}
    for r in p3:
        t.setdefault((r["pair_id"], r["corr_id"]), {})[r["cell"]] = r
    keys = sorted(t)
    lines += ["## 1. Part 3 rescored on value tokens only", "",
              "Stale preference = mean over the value tokens (positions where the old and new answers differ) "
              "of log p(old) - log p(new). Value tokens per pair: " +
              ", ".join(sorted({f"{k[0]} {t[k]['B']['n_value']}" for k in keys})) +
              f". Recomputed full-reference means match the stored run (max |diff| {w3:.1e}).", "",
              "| effect | basis " + HEAD.replace("(questions)", "(fact pairs)") + " 95% CI (phrasings) |", "|---" * 8 + "|"]
    for name, (a, b) in (("kept-state C-B", ("C", "B")), ("KV-carried D-B", ("D", "B")), ("control E-B", ("E", "B")),
                         ("joint A-B", ("A", "B"))):
        for basis in ("stale_value", "stale_full"):
            x = np.array([t[k][a][basis] - t[k][b][basis] for k in keys])
            s = paired(x, [k[0] for k in keys])
            lo, hi = cluster_ci(x, [k[1] for k in keys], np.random.default_rng(42))
            lines.append(f"| {name} | {'value tokens' if basis == 'stale_value' else 'full reference'} | {fmt(s)} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ["", "CI columns: examples | fact pairs (5 clusters). French instruction for comparison: C-B +0.569 "
              "[+0.400, +0.748], D-B +0.019 (nats/token, every token differs between the French and English references).", "",
              "| cell | mean value-token stale pref |", "|---|---|"]
    for cell in list(CELLS) + ["L"]:
        lines.append(f"| {cell} | {np.mean([t[k][cell]['stale_value'] for k in keys]):+.3f} |")
    # 2. Part 2 A-B
    p2 = (ROOT / "part2_sampling" / "summary.md").read_text().split("## p(French ref first token)")[0]
    ab = [l for l in p2.splitlines() if "| A-B |" in l or "| C-B |" in l]
    lines += ["", "## 2. Part 2: A-B (and C-B) in % French samples (from part2_sampling/summary.md)", "",
              "| group | difference " + HEAD, "|---" * 7 + "|", *ab, ""]
    # 3. Italian
    lines += ["## 3. Italian check (exploratory): per-token C-B on the Italian references (French state)", "",
              f"French-looking = first token in {{{', '.join(FRENCH_OPENERS)}}}. Recomputed per-token means match "
              f"Part 1a (max |diff| {wi:.1e}).", "",
              "| answers | quantity " + HEAD, "|---" * 7 + "|"]
    for lab, fl in (("French-looking", True), ("non-French-looking", False)):
        sub = [r for r in it if r["french_looking"] == fl]
        qs = sorted({r["q_id"] for r in sub}, key=lambda s: int(s[1:]))
        for qty, name in (("first_CmB", "first token"), ("rest_CmB", "rest (mean/token)"), ("all_CmB", "all (mean/token)")):
            x = np.array([r[qty] for r in sub])
            lines.append(f"| {lab} ({len(qs)} q) | {name} | {fmt(paired(x, [r['q_id'] for r in sub]))} |")
    lines += ["", "Questions and first tokens: " + "; ".join(
        f"{q} {tok!r} {'FR-like' if fl else 'other'}" for q, tok, fl in
        sorted({(r["q_id"], r["first_token"], r["french_looking"]) for r in it}, key=lambda z: int(z[0][1:]))), ""]
    return lines


def main():
    dev = device()
    model, tok = load_model(HF_ID, "float32", dev)
    data = load_data(tok)
    OUT.mkdir(parents=True, exist_ok=True)
    sync = _sync(dev)
    t0 = time.perf_counter()
    with torch.inference_mode():
        p3, w3 = rescore_part3(model, tok, sync)
        print(f"[part3 rescore] {time.perf_counter() - t0:.0f} s, max diff vs stored {w3:.1e}", flush=True)
        it, wi = italian_check(model, tok, data, sync)
    for name, rows in (("part3_value_tokens.jsonl", p3), ("italian_tokens.jsonl", it)):
        with (OUT / name).open("w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    lines = report(p3, w3, it, wi)
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

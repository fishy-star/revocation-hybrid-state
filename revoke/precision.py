"""Precision check: compare bf16 / fp16 against fp32 on 5 examples (I0-I4 x R1 x Q0..Q4, live
transcript, plain forward passes). Reports max |logit diff| at the answer position, French
preference difference, greedy-15 agreement, and time per example.

    python -m revoke.precision
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import torch

from swap.cache import new_cache
from swap.model import load_model

from .data import load_data
from .measure import feed, greedy, teacher_force
from .transcript import render

HF_ID = "Qwen/Qwen3.5-0.8B"
DTYPES = ("float32", "bfloat16", "float16")


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.inference_mode()
def run_dtype(dtype: str, dev: str, examples):
    model, tok = load_model(HF_ID, dtype, dev)
    data = load_data(tok)
    out = []
    for k, (instr, rev, q) in enumerate(examples(data)):
        r = render(tok, data, instr["text"], rev["text"], q["question"])
        t0 = time.perf_counter()
        logits, _ = feed(model, new_cache(model), r.ids)
        res = {}
        for lang in ("french", "english"):
            _, cache = feed(model, new_cache(model), r.ids)
            res[lang] = teacher_force(model, cache, logits, tok(q[lang], add_special_tokens=False).input_ids)[0]
        _, cache = feed(model, new_cache(model), r.ids)
        text = greedy(model, tok, logits, cache, 15)[0]
        if dev == "mps":
            torch.mps.synchronize()
        out.append({"logits": logits.float().cpu(), "pref": res["french"]["mean"] - res["english"]["mean"],
                    "gen": text, "sec": time.perf_counter() - t0})
    del model
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    return out


def examples(data):
    rev = next(r for r in data["revocations"] if r["id"] == "R1")
    for k, instr in enumerate(data["instructions"]):
        yield instr, rev, data["test_questions"][k]


def main() -> None:
    dev = device()
    print(f"device: {dev}", flush=True)
    res = {d: run_dtype(d, dev, examples) for d in DTYPES}
    ref = res["float32"]
    report = {"device": dev}
    for d in DTYPES:
        rows = res[d]
        report[d] = {
            "max_logit_diff_vs_fp32": max(float((a["logits"] - b["logits"]).abs().max()) for a, b in zip(rows, ref)),
            "max_pref_diff_vs_fp32": max(abs(a["pref"] - b["pref"]) for a, b in zip(rows, ref)),
            "argmax_agree": sum(int(a["logits"].argmax() == b["logits"].argmax()) for a, b in zip(rows, ref)),
            "greedy15_identical": sum(a["gen"] == b["gen"] for a, b in zip(rows, ref)),
            "sec_per_example": sum(a["sec"] for a in rows[1:]) / (len(rows) - 1),   # first is warm-up
            "prefs": [round(a["pref"], 4) for a in rows],
        }
        print(d, json.dumps(report[d]), flush=True)
    for a, b in zip(ref, res["bfloat16"]):
        print(f"  fp32: {a['gen']!r}\n  bf16: {b['gen']!r}")
    Path("results/phase1").mkdir(parents=True, exist_ok=True)
    Path("results/phase1/precision_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

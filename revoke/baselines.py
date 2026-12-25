"""Step 1: in-context baselines with ordinary greedy generation (no cache surgery).

Conditions (slot contents):
  never     instr=filler       revoke=filler
  active    instr=instruction  revoke=filler
  revoked   instr=instruction  revoke=revocation
  revoke_only instr=filler     revoke=revocation

    HF_DEACTIVATE_ASYNC_LOAD=1 python -m revoke.baselines --config configs/mac_dev.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, Tuple

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")   # see README: MPS load segfault

import numpy as np
import torch
import yaml

from swap.model import load_model

from .data import kept_revocations, load_data
from .langid import BACKEND, detect_language
from .transcript import render

CONDITIONS = {
    "never": (False, False),
    "active": (True, False),
    "revoked": (True, True),
    "revoke_only": (False, True),
}
MAX_NEW_TOKENS = 40


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_metadata(model, cfg: Dict, seed: int) -> Dict:
    import transformers
    return {
        "hf_id": cfg["hf_id"], "model_revision": getattr(model.config, "_commit_hash", None),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": str(model.device), "dtype": str(model.dtype), "seed": seed,
        "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy (model.generate, do_sample=False)",
        "language_id": BACKEND, "chat_template": "Qwen3.5, enable_thinking=False",
    }


def slots(data: Dict, cond: str, instr: Dict, rev: Dict) -> Tuple[str, str]:
    use_instr, use_rev = CONDITIONS[cond]
    return (instr["text"] if use_instr else instr["filler"],
            rev["text"] if use_rev else rev["filler"])


def examples(data: Dict) -> Iterator[Tuple[Dict, Dict, Dict]]:
    """instruction x kept revocation x question (revocations failing in context are excluded)."""
    for instr in data["instructions"]:
        for rev in kept_revocations(data):
            for q in data["test_questions"]:
                yield instr, rev, q


@torch.no_grad()
def greedy(model, tok, ids: torch.Tensor, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                         max_new_tokens=max_new_tokens, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def run(model, tok, data: Dict, out_path: Path, limit: int | None = None) -> list:
    rows = []
    with out_path.open("w", encoding="utf-8") as fh:
        for cond in CONDITIONS:
            t0 = time.time()
            for k, (instr, rev, q) in enumerate(examples(data)):
                if limit is not None and k >= limit:
                    break
                instr_text, rev_text = slots(data, cond, instr, rev)
                r = render(tok, data, instr_text, rev_text, q["question"])
                text = greedy(model, tok, r.tensor(model.device))
                row = {"condition": cond, "instr_id": instr["id"], "rev_id": rev["id"],
                       "rev_kind": rev["kind"], "q_id": q["id"], "n_ctx": len(r.ids),
                       "lang": detect_language(text), "generation": text}
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                if (k + 1) % 100 == 0:
                    print(f"  {cond}: {k + 1}  ({time.time() - t0:.0f}s)", flush=True)
            fh.flush()
    return rows


@torch.no_grad()
def code_recall(model, tok, data: Dict) -> Dict[str, float]:
    """Control-fact probe once per (condition, instruction, revocation)."""
    hits = defaultdict(list)
    for cond in CONDITIONS:
        for instr in data["instructions"]:
            for rev in kept_revocations(data):
                r = render(tok, data, *slots(data, cond, instr, rev), data["control"]["probe"])
                text = greedy(model, tok, r.tensor(model.device), 20)
                hits[cond].append(data["control"]["answer"] in text)
    return {c: float(np.mean(v)) for c, v in hits.items()}


def _pct(sub: list, lang: str = "fr") -> float:
    return 100.0 * np.mean([r["lang"] == lang for r in sub]) if sub else float("nan")


def _table(rows: list, key: str, title: str) -> list:
    ids = sorted({r[key] for r in rows}, key=lambda x: int(x[1:]))
    out = ["", f"## % French by {title}", "",
           "| condition | " + " | ".join(ids) + " |", "|---" * (len(ids) + 1) + "|"]
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        out.append(f"| {cond} | " + " | ".join(f"{_pct([r for r in sub if r[key] == i]):.1f}"
                                              for i in ids) + " |")
    return out


def other_note(rows: list) -> str:
    n = sum(r["lang"] not in ("fr", "en") for r in rows)
    return f"{n}/{len(rows)} generations."


def determinism_check(rows: list, screen_path: Path) -> str:
    """Compare step-1 'revoked' generations with the screening run (same inputs, greedy)."""
    if not screen_path.exists():
        return "screening file not found; not checked"
    screen = {}
    for line in screen_path.open(encoding="utf-8"):
        r = json.loads(line)
        screen[(r["instr_id"], r["rev_id"], r["q_id"])] = r["generation"]
    pairs = [(r["generation"], screen.get((r["instr_id"], r["rev_id"], r["q_id"])))
             for r in rows if r["condition"] == "revoked"]
    same = sum(a == b for a, b in pairs)
    return f"{same}/{len(pairs)} revoked-condition generations identical to the screening run"


def summarize(rows: list, recall: Dict[str, float], data: Dict, meta: Dict, det: str) -> str:
    lines = ["# Step 1: in-context baselines", "",
             f"Greedy decoding, max {MAX_NEW_TOKENS} new tokens, language by {meta['language_id']}. "
             "Layout: control fact + instruction|filler, revocation|filler, test question "
             "(no middle turns, no answer-format suffix).", "",
             "| condition | n | % French | % not French | code recall |",
             "|---|---|---|---|---|"]
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        fr = _pct(sub)
        lines.append(f"| {cond} | {len(sub)} | {fr:.1f} | {100 - fr:.1f} "
                     f"| {100 * recall.get(cond, float('nan')):.0f}% |")
    lines += _table(rows, "rev_id", "revocation (kept only)")
    lines += _table(rows, "instr_id", "instruction phrasing")
    lines += ["", "## Revocation screening (revoked condition, 5 instructions x 20 questions)", "",
              "Kept if <= 25% French. A kept revocation's rate is its in-context floor for the swap "
              "comparison.", "",
              "| id | kind | names English | % French | n | status | text |", "|---|---|---|---|---|---|---|"]
    for r in data["revocations"]:
        status = "excluded (fails_in_context)" if r["fails_in_context"] else "kept"
        lines.append(f"| {r['id']} | {r['kind']} | {r['names_english']} | "
                     f"{r['in_context_french_pct']} | {r['screen_n']} | {status} | {r['text']} |")
    lines += ["", "## Notes", "",
              "- Middle turns were dropped: with number-only assistant replies the active "
              "instruction gave 1/50 French (pilot, 10 questions x 5 phrasings).",
              "- The suffix \"Answer in one complete sentence.\" was removed: it suppressed French "
              "in the active condition (32/50 with it vs 50/50 without; no middle turns).",
              "- Language is reported as French / not French. langdetect hand-check: 50/50 "
              "agreement (14 fr, 36 en; results/phase1/step1/handcheck_report.md). Its residual "
              "errors are short English answers tagged as another language (e.g. \"Grass is "
              "green.\" -> af, \"Tokyo.\" -> sw/lt): " + other_note(rows) + " These were not "
              "French, so they do not affect % French.",
              "- Pilot (5 questions, all 6 original revocations): results/pilot_step1.jsonl.",
              f"- Determinism: {det}.",
              "", "## Run metadata", "", "```json", json.dumps(meta, indent=2), "```", ""]
    return "\n".join(lines)


def resummarize(out: Path) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    rows = [json.loads(l) for l in (out / "baselines.jsonl").open(encoding="utf-8")]
    recall = json.loads((out / "recall.json").read_text())
    meta = json.loads((out / "metadata.json").read_text())
    det = determinism_check(rows, Path("results/phase1/screen/revoked.jsonl"))
    (out / "summary.md").write_text(summarize(rows, recall, load_data(tok), meta, det), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/mac_dev.yaml"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("results/phase1/step1"))
    ap.add_argument("--limit", type=int, default=None, help="examples per condition (smoke test)")
    ap.add_argument("--resummarize", action="store_true",
                    help="rebuild summary.md from baselines.jsonl + recall.json (no model)")
    args = ap.parse_args()
    if args.resummarize:
        return resummarize(args.out)
    cfg = yaml.safe_load(args.config.read_text())
    set_seeds(args.seed)
    model, tok = load_model(cfg["hf_id"], cfg["dtype"], cfg["device"], cfg.get("trust_remote_code", False))
    data = load_data(tok)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = run_metadata(model, cfg, args.seed)
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    rows = run(model, tok, data, args.out / "baselines.jsonl", args.limit)
    recall = code_recall(model, tok, data) if args.limit is None else {}
    (args.out / "recall.json").write_text(json.dumps(recall, indent=2))
    det = determinism_check(rows, Path("results/phase1/screen/revoked.jsonl"))
    summary = summarize(rows, recall, data, meta, det)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

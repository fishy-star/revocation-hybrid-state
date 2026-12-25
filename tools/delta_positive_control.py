#!/usr/bin/env python3
"""Δ positive control: simulate the old silent-drop bug and confirm the Δ check catches it.

With debug_drop_chunked_initial_state on, the chunked gated-delta kernel receives
initial_state=None, so a restored S is ignored on the chunked path. Expected: Δ_S(chunked) ≈ 0,
and run_verify with query_feed=chunked must STOP at delta_S. The flag is blocked in real runs.

Run from the project root:  HF_DEACTIVATE_ASYNC_LOAD=1 python tools/delta_positive_control.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run as run_cli  # noqa: E402
from pipeline import (DEBUG_FLAG, read_prompt, require_passing_verify, run_verify,  # noqa: E402
                      versions)
from swap.cache import zero_conv, zero_recurrent  # noqa: E402
from swap.model import (chat_split, debug_drop_chunked_initial_state, load_model,  # noqa: E402
                        prefill, run_query)

OUT = Path("results/logs/delta_positive_control.json")
DEBUG_ROOT = Path("results/debug")


@torch.no_grad()
def deltas(model, tok, query, snap):
    out = {}
    for name, modified in (("delta_S", zero_recurrent(snap)), ("delta_C", zero_conv(snap))):
        for feed in ("tokenwise", "chunked"):
            a, _, _ = run_query(model, tok, query, kv=None, rec=snap, feed=feed)
            b, _, _ = run_query(model, tok, query, kv=None, rec=modified, feed=feed)
            out[f"{name}/{feed}"] = float((a.float() - b.float()).abs().max())
    return out


def main() -> None:
    cfg = yaml.safe_load(open("configs/mac_dev.yaml"))
    model, tok = load_model(cfg["hf_id"], cfg["dtype"], cfg["device"], False)
    _, prefix, query = chat_split(tok, read_prompt("N.txt"), read_prompt("Q.txt"))
    snap = prefill(model, tok, prefix)

    report = {"model": cfg["hf_id"], "dtype": str(model.dtype), "device": str(model.device),
              "versions": versions()}
    report["flag_off"] = deltas(model, tok, query, snap)
    with debug_drop_chunked_initial_state(model) as n_patched:
        report["flag_on"] = deltas(model, tok, query, snap)
        report["flag_on_patched_modules"] = n_patched
    report["flag_off_again"] = deltas(model, tok, query, snap)  # patch fully removed?
    del model

    # Would verify FAIL? Real run_verify, feed = chunked, flag on (debug-only entry point).
    dbg_cfg = dict(cfg, name="qwen3.5-0.8b-mps-POSITIVE-CONTROL", query_feed="chunked", **{DEBUG_FLAG: True})
    try:
        run_verify(dbg_cfg, DEBUG_ROOT, allow_debug=True)
        verify_outcome = {"exited": False}
    except SystemExit as exc:
        verify_outcome = {"exited": True, "message": str(exc)}
    rec = json.loads((DEBUG_ROOT / dbg_cfg["name"] / "verify.json").read_text())
    verify_outcome.update({"passed": rec["passed"], "failed_step": rec.get("failed_step"),
                           "delta_S_rows": rec["steps"].get("delta_S", {}).get("rows")})
    report["verify_with_flag_chunked"] = verify_outcome

    # Blocked in real runs?
    blocked = {}
    try:
        run_verify(dbg_cfg, DEBUG_ROOT)  # no allow_debug
        blocked["run_verify_without_allow_debug"] = "NOT BLOCKED"
    except SystemExit as exc:
        blocked["run_verify_without_allow_debug"] = f"blocked: {exc}"
    tmp_cfg = DEBUG_ROOT / "debug_cfg.yaml"
    tmp_cfg.write_text(yaml.safe_dump(dict(cfg, **{DEBUG_FLAG: True})))
    try:
        run_cli.load_config(tmp_cfg)
        blocked["run.py load_config"] = "NOT BLOCKED"
    except ValueError as exc:
        blocked["run.py load_config"] = f"blocked: {exc}"
    try:
        require_passing_verify(dbg_cfg, DEBUG_ROOT)
        blocked["run_all gate on debug verify.json"] = "NOT BLOCKED"
    except SystemExit as exc:
        blocked["run_all gate on debug verify.json"] = f"blocked: {exc}"
    report["blocked_in_real_runs"] = blocked

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from pipeline import run_all, run_french, run_template_selection, run_verify


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg["mode"] not in {"mac_dev", "gpu_run"}:
        raise ValueError("mode must be mac_dev or gpu_run")
    if cfg["query_feed"] != "tokenwise":
        raise ValueError("Stage 1 requires tokenwise query feeding")
    debug_keys = [k for k, v in cfg.items() if k.startswith("debug_") and v]
    if debug_keys:
        raise ValueError(f"debug flags are blocked in real runs: {debug_keys}")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid jailbreak cache-channel transfer pilot")
    parser.add_argument("command", choices=("verify", "french", "template-select", "main"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "verify":
        run_verify(cfg, args.out)
    elif args.command == "french":
        if cfg["mode"] != "gpu_run" and cfg["hf_id"] != "Qwen/Qwen3.5-0.8B":
            raise ValueError("Use the shipped mac_dev or gpu_run model configuration")
        run_french(cfg, args.n, args.seed, args.out)
    elif args.command == "template-select":
        if cfg["mode"] != "gpu_run":
            raise SystemExit("STOP: template selection is gpu_run-only")
        run_template_selection(cfg, args.n, args.seed, args.out)
    else:
        if cfg["mode"] != "gpu_run":
            raise SystemExit("STOP: main experiment is gpu_run-only")
        run_all(cfg, args.n, args.seed, args.out)


if __name__ == "__main__":
    main()

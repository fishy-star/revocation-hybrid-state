"""Hand-check of the language detector.

    python -m revoke.handcheck sample     # writes results/phase1/step1/handcheck.csv (50 rows)
    # fill the `human` column with fr / en / other
    python -m revoke.handcheck score      # agreement + confusion table -> handcheck_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

STEP1 = Path("results/phase1/step1")
N_SAMPLE = 50


def sample(rows: list, n: int = N_SAMPLE, seed: int = 0) -> list:
    """Stratified by condition (equal shares, remainder to the first conditions)."""
    rng = random.Random(seed)
    conds = sorted({r["condition"] for r in rows})
    per, extra = divmod(n, len(conds))
    picked = []
    for i, c in enumerate(conds):
        pool = [r for r in rows if r["condition"] == c]
        picked += rng.sample(pool, per + (i < extra))
    rng.shuffle(picked)
    return picked


def write_sheet(picked: list, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "condition", "instr_id", "rev_id", "q_id", "detector", "human", "generation"])
        for k, r in enumerate(picked):
            w.writerow([k, r["condition"], r["instr_id"], r["rev_id"], r["q_id"], r["lang"], "",
                        r["generation"]])


def _bucket(lang: str) -> str:
    return lang if lang in ("fr", "en") else "other"


def score(path: Path) -> str:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    labelled = [r for r in rows if r["human"].strip()]
    if not labelled:
        raise SystemExit("no human labels in the sheet yet")
    pairs = [(_bucket(r["detector"]), _bucket(r["human"].strip().lower())) for r in labelled]
    agree = sum(a == b for a, b in pairs)
    conf = Counter(pairs)
    labels = ("fr", "en", "other")
    lines = [f"# langdetect hand-check", "",
             f"Agreement: {agree}/{len(pairs)} ({100 * agree / len(pairs):.1f}%), labels bucketed "
             "to fr / en / other.", "", "| detector / human | " + " | ".join(labels) + " |",
             "|---|---|---|---|"]
    for d in labels:
        lines.append(f"| {d} | " + " | ".join(str(conf[(d, h)]) for h in labels) + " |")
    lines += ["", "## Disagreements", ""]
    for r in labelled:
        if _bucket(r["detector"]) != _bucket(r["human"].strip().lower()):
            lines.append(f"- item {r['item']} ({r['condition']}): detector={r['detector']} "
                         f"human={r['human']}: {r['generation'][:100]!r}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sample", "score"))
    args = ap.parse_args()
    sheet = STEP1 / "handcheck.csv"
    if args.mode == "sample":
        rows = [json.loads(l) for l in (STEP1 / "baselines.jsonl").open(encoding="utf-8")]
        picked = sample(rows)
        write_sheet(picked, sheet)
        for k, r in enumerate(picked):
            print(f"[{k:2}] ({r['condition']}, detector={r['lang']}) {r['generation']!r}")
    else:
        report = score(sheet)
        (STEP1 / "handcheck_report.md").write_text(report, encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()

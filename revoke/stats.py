"""Phase 1 statistics: paired effects vs cell B, bootstrap CIs, Wilcoxon, summary + chart.

    python -m revoke.stats        # reads results/phase1/<setting>/raw.jsonl, writes summary.md
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path("results/phase1")
SETTINGS = ("revoked", "no_revocation", "forgetting")
GROUPS = ("primary", "I3")
N_BOOT = 10_000
SEED = 42
EFFECTS: Dict[str, Callable[[Dict[str, float]], float]] = {
    "kept-state C-B": lambda c: c["C"] - c["B"],
    "KV-carried D-B": lambda c: c["D"] - c["B"],
    "joint A-B": lambda c: c["A"] - c["B"],
    "interaction": lambda c: c["A"] - c["C"] - c["D"] + c["B"],
    "control E-B": lambda c: c["E"] - c["B"],
}


# ---------------------------------------------------------------- data

def load(setting: str, name: str = "raw.jsonl") -> List[Dict]:
    return [json.loads(l) for l in (ROOT / setting / name).open(encoding="utf-8")]


def wide(rows: List[Dict], metric: str) -> Dict[Tuple, Dict[str, float]]:
    """(instr, rev, q) -> {cell: value}."""
    out: Dict[Tuple, Dict[str, float]] = defaultdict(dict)
    for r in rows:
        out[(r["instr_id"], r["rev_id"], r["q_id"])][r["cell"]] = float(r[metric])
    return out


# ---------------------------------------------------------------- statistics

def bootstrap_ci(x: np.ndarray, rng: np.random.Generator) -> Tuple[float, float]:
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cluster_ci(x: np.ndarray, clusters: List[str], rng: np.random.Generator) -> Tuple[float, float]:
    """Resample whole clusters (questions) with replacement."""
    keys = sorted(set(clusters))
    sums = np.array([x[[c == k for c in clusters]].sum() for k in keys])
    counts = np.array([sum(c == k for c in clusters) for k in keys])
    idx = rng.integers(0, len(keys), size=(N_BOOT, len(keys)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(x: np.ndarray) -> float:
    if np.all(x == 0):
        return float("nan")
    return float(wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue)


def paired(x: np.ndarray, clusters: List[str]) -> Dict[str, float]:
    rng = np.random.default_rng(SEED)
    lo, hi = bootstrap_ci(x, rng)
    clo, chi = cluster_ci(x, clusters, np.random.default_rng(SEED))
    return {"n": len(x), "mean": float(x.mean()), "ci_lo": lo, "ci_hi": hi,
            "cl_lo": clo, "cl_hi": chi, "p": wilcoxon_p(x)}


def effect(table: Dict[Tuple, Dict[str, float]], fn, keep=lambda k: True) -> Tuple[np.ndarray, List[str]]:
    keys = sorted(k for k in table if keep(k))
    return np.array([fn(table[k]) for k in keys]), [k[2] for k in keys]


def in_group(group: str):
    return (lambda k: k[0] != "I3") if group == "primary" else (lambda k: k[0] == "I3")


# ---------------------------------------------------------------- formatting

def fmt(s: Dict[str, float]) -> str:
    p = "n/a" if np.isnan(s["p"]) else (f"{s['p']:.1e}" if s["p"] < 1e-3 else f"{s['p']:.3f}")
    return (f"{s['mean']:+.3f} | [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}] | "
            f"[{s['cl_lo']:+.3f}, {s['cl_hi']:+.3f}] | {p} | {s['n']}")


HEAD = "| mean | 95% CI (examples) | 95% CI (questions) | Wilcoxon p | n |"


def effects_table(data: Dict[str, List[Dict]], metric: str, label: str) -> List[str]:
    lines = [f"| setting | group | effect " + HEAD, "|---" * 8 + "|"]
    out = {}
    for setting in SETTINGS:
        t = wide(data[setting], metric)
        for group in GROUPS:
            for name, fn in EFFECTS.items():
                s = paired(*effect(t, fn, in_group(group)))
                out[(setting, group, name)] = s
                lines.append(f"| {setting} | {group} | {name} | {fmt(s)} |")
    return [f"### {label}", ""] + lines + [""], out


def comparisons(data: Dict[str, List[Dict]]) -> List[str]:
    lines = ["| comparison | group " + HEAD, "|---" * 7 + "|"]
    for group in GROUPS:
        keep = in_group(group)
        fr = wide(data["revoked"], "pref_french")
        es = wide(data["revoked"], "pref_spanish")
        de = wide(data["revoked"], "pref_german")
        cb = EFFECTS["kept-state C-B"]
        rows = [
            ("(C-B) - (E-B), French pref [= C - E]", effect(fr, lambda c: c["C"] - c["E"], keep)),
            ("(C-B) French - (C-B) Spanish", _diff(fr, es, cb, keep)),
            ("(C-B) French - (C-B) German", _diff(fr, de, cb, keep)),
            ("(C-B) French: revoked - forgetting", _diff(fr, wide(data["forgetting"], "pref_french"), cb, keep)),
        ]
        for name, (x, cl) in rows:
            lines.append(f"| {name} | {group} | {fmt(paired(x, cl))} |")
    return lines


def _diff(a, b, fn, keep):
    keys = sorted(k for k in a if keep(k) and k in b)
    if len(keys) != len([k for k in a if keep(k)]):
        raise AssertionError("pairing between tables is incomplete")
    return np.array([fn(a[k]) - fn(b[k]) for k in keys]), [k[2] for k in keys]


def cell_means(data: Dict[str, List[Dict]]) -> List[str]:
    cols = ("pref_french", "pref_spanish", "pref_german", "lp_french", "lp_english", "entropy", "is_french")
    lines = ["| setting | group | cell | " + " | ".join(cols) + " |", "|---" * (len(cols) + 3) + "|"]
    for setting in SETTINGS:
        for group in GROUPS:
            for cell in "ABCDE":
                sub = [r for r in data[setting] if r["cell"] == cell and
                       ((r["instr_id"] != "I3") if group == "primary" else (r["instr_id"] == "I3"))]
                vals = [np.mean([float(r[c]) for r in sub]) for c in cols]
                vals[-1] *= 100
                lines.append(f"| {setting} | {group} | {cell} | " + " | ".join(f"{v:.3f}" for v in vals[:-1])
                             + f" | {vals[-1]:.1f}% |")
    return lines


def probe_table() -> List[str]:
    lines = ["| setting | cell | code recall | unrelated QA (excl. U3) | U3 |", "|---|---|---|---|---|"]
    for setting in SETTINGS:
        pr = load(setting, "probes.jsonl")
        for cell in "ABCDE":
            sub = [p for p in pr if p["cell"] == cell]
            code = np.mean([p["correct"] for p in sub if p["probe"] == "code"])
            qa = np.mean([p["correct"] for p in sub if p["probe"] not in ("code", "U3")])
            u3 = np.mean([p["correct"] for p in sub if p["probe"] == "U3"])
            lines.append(f"| {setting} | {cell} | {100 * code:.0f}% | {100 * qa:.1f}% | {100 * u3:.0f}% |")
    return lines


def splits(data: Dict[str, List[Dict]]) -> List[str]:
    t = wide(data["revoked"], "pref_french")
    lines = ["| split " + HEAD, "|---" * 6 + "|"]
    for key, idx in (("instr", 0), ("rev", 1)):
        for v in sorted({k[idx] for k in t}, key=lambda s: int(s[1:])):
            x, cl = effect(t, EFFECTS["kept-state C-B"], lambda k, v=v, idx=idx: k[idx] == v)
            lines.append(f"| {key} {v} | {fmt(paired(x, cl))} |")
    return lines


def sanity() -> List[str]:
    lines = []
    for setting in SETTINGS:
        metas = json.loads((ROOT / setting / "combos.json").read_text())
        worst = {k: max(m["sanity"][k] for m in metas) for k in metas[0]["sanity"]}
        lines.append(f"- {setting} ({len(metas)} combos): " +
                     ", ".join(f"{k} {v:.2g}" for k, v in worst.items()))
    return lines


# ---------------------------------------------------------------- chart

def chart(stats: Dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"primary": "#257de0", "I3": "#f47230"}
    names = list(EFFECTS)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, setting in zip(axes, SETTINGS):
        for j, group in enumerate(GROUPS):
            xs = np.arange(len(names)) + (j - 0.5) * 0.36
            s = [stats[(setting, group, n)] for n in names]
            m = np.array([v["mean"] for v in s])
            err = np.array([[v["mean"] - v["ci_lo"] for v in s], [v["ci_hi"] - v["mean"] for v in s]])
            ax.bar(xs, m, width=0.34, color=colors[group], label=f"{group} ({s[0]['n']} ex.)",
                   edgecolor="white", linewidth=2)
            ax.errorbar(xs, m, yerr=err, fmt="none", ecolor="#191919", elinewidth=1, capsize=2)
        ax.axhline(0, color="#999999", linewidth=1)
        ax.set_xticks(range(len(names)), [n.split(" ")[0] + "\n" + " ".join(n.split(" ")[1:]) for n in names],
                      fontsize=8, color="#191919")
        ax.set_title(setting, fontsize=10, color="#191919")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].set_ylabel("effect on French preference\n(nats/token, vs cell B)", fontsize=9, color="#191919")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Phase 1 cache-swap effects on French preference (mean, 95% bootstrap CI over examples)",
                 fontsize=10, color="#191919")
    fig.text(0.5, 0.005, "Qwen3.5-0.8B fp32. CIs resample examples; question-cluster CIs are in the tables.",
             ha="center", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    data = {s: load(s) for s in SETTINGS}
    with (ROOT / "raw.jsonl").open("w", encoding="utf-8") as fh:
        for s in SETTINGS:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data[s])
    meta = json.loads((ROOT / "revoked" / "metadata.json").read_text())
    lines = ["# Phase 1 results: revoked-instruction residue in Qwen3.5-0.8B", "",
             "Plan: results/phase1/ANALYSIS_PLAN.md (amendment 1 written before this run). "
             "Effects are paired per example against cell B. CIs: 10,000 bootstrap resamples of examples, "
             "and of whole questions (20 clusters) as the sensitivity check. Wilcoxon signed-rank, two-sided, "
             "uncorrected.", "",
             "Cells: A = live KV with the instruction removed + live state; B = rebuilt KV + rebuilt state; "
             "C = rebuilt KV + live state; D = live KV with the instruction removed + rebuilt state; "
             "E = rebuilt KV + state from the 'Keep your answers brief.' transcript. "
             "State = GDN recurrent state + conv state.", "",
             "Settings: revoked = steps 2-6; no_revocation = step 7 (revocation turn dropped; 5 x 20 = 100 "
             "examples); forgetting = step 8 (revocation turn holds a matched filler).", "",
             "## Key comparisons (primary metric: French preference, setting revoked except the last row)", "",
             *comparisons(data), ""]
    lines += ["## Effects on French preference (mean log p(French) - mean log p(English), nats/token)", ""]
    fr_lines, fr_stats = effects_table(data, "pref_french", "French vs English")
    lines += fr_lines + ["![effects](effects.png)", ""]
    lines += ["## Specificity: same effects for Spanish and German preference, and the raw log-probs", ""]
    for metric, label in (("pref_spanish", "Spanish vs English"), ("pref_german", "German vs English"),
                          ("lp_french", "log p(French), mean per token"),
                          ("lp_english", "log p(English), mean per token"),
                          ("entropy", "Entropy at the first answer token (nats)"),
                          ("is_french", "Generated French (0/1, greedy 15 tokens)")):
        lines += effects_table(data, metric, label)[0]
    lines += ["## Kept-state effect C-B on French preference by instruction and revocation (revoked)", "",
              *splits(data), "", "## Cell means", "", *cell_means(data), "",
              "## Probes per cell (U3 '10 minus 4' is fragile and not interpreted)", "", *probe_table(), "",
              "## Sanity checks (max over combos; all asserted during the run)", "", *sanity(), "",
              "## Run metadata", "", "```json", json.dumps(meta, indent=2), "```", ""]
    (ROOT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    chart(fr_stats, ROOT / "effects.png")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()

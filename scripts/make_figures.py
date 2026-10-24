"""Rebuild report figures from run artifacts (no recomputation, no network).

    python scripts/make_figures.py --data-root /scratch/<user>/chord

Writes reports/figures/*.png plus the exact plotted numbers as *.json next to each figure.
Colors: reference categorical slots in fixed order; every series also has a marker and a
direct label, so identity never relies on color alone.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
REPO = Path(__file__).resolve().parent.parent
DENSITY_RUNS = {0.0: "eval_wdi_v0_bm25ocr_density0.0", 0.25: "eval_wdi_v0_bm25ocr_density0.25",
                0.5: "eval_wdi_v0_bm25ocr_density0.5", 1.0: "eval_wdi_v0_bm25ocr_ocrpair"}
METHODS = [  # (key suffix in report, label) in fixed slot order
    ("top2", "Independent top-2"),
    ("mmr", "MMR diversity"),
    ("random_edges", "Random edges"),
    ("learned_pair_siglip2b256_ocr_wdi_v0", "Learned, SigLIP2-B/256 + OCR"),
    ("learned_pair_siglip2_so400m_patch16_512_ocr_wdi_v0", "Learned, SigLIP2-so400m/512 + OCR"),
]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def density_figure(runs: Path, out: Path, split: str) -> dict:
    data = {}
    for dens, tag in DENSITY_RUNS.items():
        rep = json.loads((runs / tag / "report.json").read_text())
        agg = collections.defaultdict(list)
        n = None
        for name, v in rep["splits"][split].items():
            key = name.split("_visible_text_ocr_")[-1]
            key = key.rsplit("_s", 1)[0] if key.startswith("learned") else key
            agg[key].append(v["summary"]["metrics"]["strict_composable_success"]["mean"])
            n = v["summary"]["n_questions"]
        data[dens] = {k: {"mean": st.mean(v), "min": min(v), "max": max(v), "n_seeds": len(v)}
                      for k, v in agg.items()}
        data[dens]["_n_questions"] = n
        data[dens]["_corpus_size"] = rep["params"].get("corpus_size")
    xs = list(DENSITY_RUNS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150, facecolor=SURFACE)
    _style(ax)
    oracle = [data[x]["oracle_compat_UPPER_BOUND"]["mean"] for x in xs]
    ax.plot(xs, oracle, color=INK2, linestyle=(0, (4, 3)), linewidth=1.5)
    ax.annotate("Oracle compatibility (upper bound)", (xs[-1], oracle[-1]), xytext=(6, 6),
                textcoords="offset points", fontsize=8, color=INK2)
    markers = ["o", "s", "^", "D", "v"]
    for (key, label), color, mk in zip(METHODS, SLOTS, markers):
        ys = [data[x][key]["mean"] for x in xs]
        ax.plot(xs, ys, color=color, linewidth=2, marker=mk, markersize=6, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        if data[xs[0]][key]["n_seeds"] > 1:
            ax.fill_between(xs, [data[x][key]["min"] for x in xs], [data[x][key]["max"] for x in xs],
                            color=color, alpha=0.12, linewidth=0)
    for key, label in (METHODS[0], METHODS[4]):
        ax.annotate(label, (xs[-1], data[xs[-1]][key]["mean"]), xytext=(6, -3),
                    textcoords="offset points", fontsize=8, color=INK)
    n = data[1.0]["_n_questions"]
    ax.set_xticks(xs, [f"{x:g}\n({data[x]['_corpus_size']} charts)" for x in xs])
    ax.set_xlim(-0.05, 1.45)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Fraction of counterfactual twins planted in the corpus", color=INK, fontsize=9)
    ax.set_ylabel("Strict composable success (B=2)", color=INK, fontsize=9)
    ax.set_title(f"More planted twins break independent top-2, not learned compatibility\n"
                 f"WDI life expectancy, {split} split, n={n} questions, BM25+OCR top-20 pools\n"
                 f"Bands: min–max over 3 seeds",
                 fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


def ablation_figure(runs: Path, out: Path) -> dict:
    """Share of INVALID twin pairs rejected (p_valid < dev threshold), by mutation, test split."""
    groups = {"Full training": "pair_siglip2_so400m_patch16_512_wdi_v0_s4{}",
              "Ablation D: no twin negatives": "pair_siglip2_so400m_patch16_512_wdi_v0_ablD_s4{}"}
    muts = ["time_slice", "measure_swap", "entity_drop", "index_normalize", "unit_convert",
            "chart_type_variant", "log_display"]
    data = {}
    for g, pattern in groups.items():
        per = collections.defaultdict(list)
        for s in (2, 3, 4):
            run = runs / pattern.format(s)
            thr = json.loads((run / "metrics.json").read_text())["threshold"]
            hits = collections.defaultdict(list)
            for line in (run / "predictions_test.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["label"] == 0 and r["mutation"]:
                    hits[r["mutation"]].append(r["p_valid"] < thr)
            for m in muts:
                if hits[m]:
                    per[m].append(sum(hits[m]) / len(hits[m]))
        data[g] = {m: {"mean": st.mean(v), "n_seeds": len(v)} for m, v in per.items()}
    present = [m for m in muts if all(m in data[g] for g in groups)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150, facecolor=SURFACE)
    _style(ax)
    w = 0.38
    # Full model keeps its figure-1 color (slot 5); the ablation takes slot 2.
    for k, (g, color) in enumerate(zip(groups, [SLOTS[4], SLOTS[1]])):
        xs = [i + (k - 0.5) * w for i in range(len(present))]
        ys = [data[g][m]["mean"] for m in present]
        ax.bar(xs, ys, width=w - 0.03, color=color, label=g, edgecolor=SURFACE, linewidth=2)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(present)), [m.replace("_", "\n") for m in present], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Invalid pairs with this twin\ntype that are rejected", color=INK, fontsize=9)
    ax.set_title("Counterfactual twins are what teach compatibility\nSigLIP2-so400m/512 pair "
                 "model, test split, mean of 3 seeds, threshold chosen on dev",
                 fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


V1_RUNS = {"Mixed lineages (n=206)": "eval_wdi_v1_bm25ocr",
           "Unemployment family held out (n=455)": "eval_wdi_v1hold_bm25ocr"}
V1_METHODS = [("top2", "Independent top-2"), ("mmr", "MMR diversity"),
              ("random_edges", "Random edges"),
              ("learned_pair_so400m_ocr_ablD", "Learned, no twin negatives (ablation D)"),
              ("learned_pair_b256_ocr", "Learned, SigLIP2-B/256 + OCR"),
              ("learned_pair_so400m_ocr", "Learned, SigLIP2-so400m/512 + OCR"),
              ("oracle_compat_UPPER_BOUND", "Oracle compatibility (upper bound)")]


def v1_figure(runs: Path, out: Path) -> dict:
    data = {}
    for split_label, tag in V1_RUNS.items():
        rep = json.loads((runs / tag / "report.json").read_text())
        agg = collections.defaultdict(list)
        for name, v in rep["splits"]["test"].items():
            key = name.split("_visible_text_ocr_")[-1]
            if key.startswith("learned"):
                key = key.rsplit("_wdi_", 1)[0]
            agg[key].append(v["summary"]["metrics"]["strict_composable_success"]["mean"])
        data[split_label] = {k: {"mean": st.mean(v), "min": min(v), "max": max(v), "n_seeds": len(v)}
                             for k, v in agg.items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150, facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    h = 0.38
    for k, (split_label, color) in enumerate(zip(V1_RUNS, SLOTS[:2])):
        ys = [i + (k - 0.5) * h for i in range(len(V1_METHODS))]
        vals = [data[split_label][key]["mean"] for key, _ in V1_METHODS]
        ax.barh(ys, vals, height=h - 0.04, color=color, label=split_label, edgecolor=SURFACE,
                linewidth=2)
        for y, (key, _), v in zip(ys, V1_METHODS, vals):
            d = data[split_label][key]
            if d["n_seeds"] > 1:
                ax.plot([d["min"], d["max"]], [y, y], color=INK, linewidth=1)
            ax.annotate(f"{v:.2f}", (max(v, d["max"]), y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(V1_METHODS)), [lab for _, lab in V1_METHODS], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Strict composable success on test (B=2, BM25+OCR top-20 pools)", color=INK, fontsize=9)
    ax.set_title("Learned compatibility transfers to an unseen indicator family\n"
                 "WDI v1: 3 families, 1,080 charts\nLearned rows: mean of 3 seeds, black line = min–max",
                 fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(-0.45, -0.14), ncol=2,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


STAGEB_POOLS = {20: "evalsets_cov_bridge_k20", 30: "evalsets_cov_bridge_k30", 40: "evalsets_cov_bridge_k40"}


def stageb_pool_figure(runs: Path, out: Path) -> dict:
    """v1 bridge test: strict success vs BM25+OCR pool size, v3 set model (3 seeds) vs oracle ceiling."""
    data = {"k": [], "panels": {}}
    panels = [("3", "3-chart questions (n=53)"), ("2", "2-chart questions (n=153)"), (None, "All questions (n=206)")]
    for k, tag in STAGEB_POOLS.items():
        t = json.loads((runs / tag / "report.json").read_text())["splits"]["test"]
        data["k"].append(k)
        for size, _ in panels:
            def val(m):
                sm = t[m]["summary"]
                return sm["by_gold_size"][size]["strict_composable_success"]["mean"] if size else \
                    sm["metrics"]["strict_composable_success"]["mean"]
            seeds = [val(m) for m in t if m.startswith("learned_setcov_")]
            p = data["panels"].setdefault(str(size), {"learned_mean": [], "learned_min": [], "learned_max": [],
                                                       "oracle": [], "top2": []})
            p["learned_mean"].append(st.mean(seeds))
            p["learned_min"].append(min(seeds))
            p["learned_max"].append(max(seeds))
            p["oracle"].append(val("oracle_set_UPPER_BOUND"))
            p["top2"].append(val("top2"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=150, facecolor=SURFACE, sharey=True)
    xs = data["k"]
    for ax, (size, title) in zip(axes, panels):
        p = data["panels"][str(size)]
        _style(ax)
        ax.plot(xs, p["oracle"], color=INK2, linestyle=(0, (4, 3)), linewidth=1.5)
        ax.annotate("oracle ceiling", (xs[-1], p["oracle"][-1]), xytext=(-4, 6), textcoords="offset points",
                    fontsize=8, color=INK2, ha="right")
        ax.fill_between(xs, p["learned_min"], p["learned_max"], color=SLOTS[0], alpha=0.12, linewidth=0)
        ax.plot(xs, p["learned_mean"], color=SLOTS[0], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label="Set model v3 (+coverage), 3 seeds")
        ax.plot(xs, p["top2"], color=SLOTS[1], linewidth=2, marker="s", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label="Independent top-2")
        ax.annotate(f"{p['learned_mean'][-1]:.2f}", (xs[-1], p["learned_mean"][-1]), xytext=(6, -3),
                    textcoords="offset points", fontsize=8, color=INK)
        ax.set_xticks(xs)
        ax.set_xlim(17, 44)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("BM25+OCR candidate pool size k", color=INK, fontsize=9)
    axes[0].set_ylabel("Strict composable success (test)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle("Stage B (v1 bridge): adaptive 2–3 chart selection gains with pool depth", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()
    runs = Path(args.data_root) / "runs"
    figs = REPO / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for split in ("test", "dev"):
        d = density_figure(runs, figs / f"twin_density_{split}.png", split)
        (figs / f"twin_density_{split}.json").write_text(json.dumps(d, indent=2, default=str))
    d = ablation_figure(runs, figs / "ablation_twin_rejection_test.png")
    (figs / "ablation_twin_rejection_test.json").write_text(json.dumps(d, indent=2))
    if all((runs / t / "report.json").exists() for t in V1_RUNS.values()):
        d = v1_figure(runs, figs / "v1_headline_test.png")
        (figs / "v1_headline_test.json").write_text(json.dumps(d, indent=2))
    if all((runs / t / "report.json").exists() for t in STAGEB_POOLS.values()):
        d = stageb_pool_figure(runs, figs / "stageb_pool_depth_test.png")
        (figs / "stageb_pool_depth_test.json").write_text(json.dumps(d, indent=2))
    print(f"wrote figures to {figs}")


if __name__ == "__main__":
    main()

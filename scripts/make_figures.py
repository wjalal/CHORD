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


CR_LEARNED = "learned_pair_siglip2_so400m_patch16_512_ocr_wdi_v0_s4"


def composable_density_figure(runs: Path, out: Path) -> dict:
    """main.tex RQ1 on the twin-density runs: ordinary Recall@20 against Composable Recall@20 (``composable-metrics``
    runs ``cm_<density run>``, test split)."""
    data = {}
    for dens, tag in DENSITY_RUNS.items():
        m = {k.split("_visible_text_ocr_")[-1]: v
             for k, v in json.loads((runs / f"cm_{tag}" / "report.json").read_text())["methods"].items()}
        learned = [v["composable@20"]["mean"] for k, v in m.items() if k.startswith(CR_LEARNED)]
        data[dens] = {"recall": m["top2"]["recall@20"]["mean"], "relevance_cr": m["top2"]["composable@20"]["mean"],
                      "learned_cr": st.mean(learned), "learned_min": min(learned), "learned_max": max(learned),
                      "n_seeds": len(learned), "oracle_cr": m["oracle_compat_UPPER_BOUND"]["composable@20"]["mean"]}
    xs = list(DENSITY_RUNS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150, facecolor=SURFACE)
    _style(ax)
    oracle = [data[x]["oracle_cr"] for x in xs]
    ax.plot(xs, oracle, color=INK2, linestyle=(0, (4, 3)), linewidth=1.5, label="Oracle compatibility")
    ax.fill_between(xs, [data[x]["learned_min"] for x in xs], [data[x]["learned_max"] for x in xs],
                    color=SLOTS[2], alpha=0.12, linewidth=0)
    series = [("recall", "Ordinary Recall@20 (gold charts retrieved)", "o", "Ordinary recall", -11),
              ("relevance_cr", "Composable Recall@20, relevance-only", "s", "Relevance-only", -3),
              ("learned_cr", "Composable Recall@20, learned so400m + OCR", "^", "Learned", 5)]
    for (key, label, mk, short, dy), color in zip(series, SLOTS):  # dy: direct labels apart at density 1
        ys = [data[x][key] for x in xs]
        ax.plot(xs, ys, color=color, linewidth=2, marker=mk, markersize=6, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(short, (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.set_xlim(-0.05, 1.45)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Fraction of counterfactual twins planted in the corpus", color=INK, fontsize=9)
    ax.set_ylabel("Share of test questions", color=INK, fontsize=9)
    ax.set_title("Twins leave ordinary recall unchanged but break relevance-only composable recall\n"
                 "WDI life expectancy, test split, n=66 questions, BM25+OCR top-20 pools\n"
                 "Band: min–max of the learned model over 3 seeds",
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


STAGEB_RUNS = {  # dataset tag -> (title, n per gold size, runs at any k; a k may appear in several runs)
    "v1": ("v1 bridge", {"3": 53, "2": 153, None: 206},
           ["evalsets_cov_bridge_k20", "evalsets_cov_bridge_k30", "evalsets_cov_bridge_k40",
            "evalsets_covpool_bridge_k40", "evalsets_cov_bridge_k50", "evalsets_covpool4050_bridge_k50",
            "evalsets_covpool4050_bridge_k60", "evalsets_covpool4050_bridge_k80", "evalsets_covpool_bridge_k100",
            "evalsets_covpool50_bridge_k100"]),
    "v2": ("v2 bridge", {"3": 85, "2": 249, None: 334},
           ["evalsets_cov_bridge2_k30", "evalsets_cov_bridge2_k40", "evalsets_covpool_bridge2_k40",
            "evalsets_cov_bridge2_k50", "evalsets_covpool4050_bridge2_k50", "evalsets_covpool4050_bridge2_k60",
            "evalsets_covpool4050_bridge2_k80", "evalsets_covpool_bridge2_k100", "evalsets_covpool50_bridge2_k100"]),
}
STAGEB_FAMILIES = [  # (method-key prefix, label, slot, marker); top-2 keeps slot 1
    ("learned_setcov_", "Set model v3 (+coverage)", 0, "o"),
    ("learned_setcovpool_", "v3 + pool negatives (top-40 pools)", 2, "D"),
    ("learned_setcovpool50_", "v3 + pool negatives (top-50 pools)", 3, "^"),
]


def stageb_pool_figure(runs: Path, out: Path, tag: str) -> dict:
    """Bridge test: strict success vs BM25+OCR pool size per set-model family (3 seeds each, mean and
    min-max band) against independent top-2 and the oracle ceiling. Only runs that exist are plotted."""
    title, ns, run_names = STAGEB_RUNS[tag]
    panels = [("3", "3-chart"), ("2", "2-chart"), (None, "All questions")]
    per_k: dict[int, dict] = {}
    for name in run_names:
        f = runs / name / "report.json"
        if not f.exists():
            continue
        rep = json.loads(f.read_text())
        k = json.loads((runs / name / "run.json").read_text())["params"]["k"]
        per_k.setdefault(k, {}).update(rep["splits"]["test"])
    data = {"k": sorted(per_k), "panels": {}}

    def val(sm, size):
        return sm["by_gold_size"][size]["strict_composable_success"]["mean"] if size else \
            sm["metrics"]["strict_composable_success"]["mean"]

    for size, _ in panels:
        p = data["panels"][str(size)] = {"oracle": [], "top2": [], "families": {}}
        for k in data["k"]:
            t = per_k[k]
            p["oracle"].append(val(t["oracle_set_UPPER_BOUND"]["summary"], size))
            p["top2"].append(val(t["top2"]["summary"], size))
            for prefix, *_ in STAGEB_FAMILIES:
                seeds = [val(v["summary"], size) for m, v in t.items() if m.startswith(prefix)]
                if seeds:
                    fam = p["families"].setdefault(prefix, {"k": [], "mean": [], "min": [], "max": []})
                    fam["k"].append(k)
                    fam["mean"].append(st.mean(seeds))
                    fam["min"].append(min(seeds))
                    fam["max"].append(max(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), dpi=150, facecolor=SURFACE, sharey=True)
    xs = data["k"]
    for ax, (size, ptitle) in zip(axes, panels):
        p = data["panels"][str(size)]
        _style(ax)
        ax.plot(xs, p["oracle"], color=INK2, linestyle=(0, (4, 3)), linewidth=1.5,
                label="Oracle set ceiling (upper bound)")
        ax.plot(xs, p["top2"], color=SLOTS[1], linewidth=2, marker="s", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label="Independent top-2")
        best = None
        for prefix, label, slot, marker in STAGEB_FAMILIES:
            fam = p["families"].get(prefix)
            if not fam:
                continue
            if len(fam["k"]) > 1:
                ax.fill_between(fam["k"], fam["min"], fam["max"], color=SLOTS[slot], alpha=0.12, linewidth=0)
            ax.plot(fam["k"], fam["mean"], color=SLOTS[slot], linewidth=2, marker=marker, markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{label}, 3 seeds")
            if best is None or (fam["mean"][-1], fam["k"][-1]) > (best[1], best[0]):
                best = (fam["k"][-1], fam["mean"][-1])
        if best:
            ax.annotate(f"{best[1]:.2f}", best, xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
        ax.set_xticks(xs)
        ax.set_xlim(xs[0] - 3, xs[-1] + 6)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{ptitle} (n={ns[size]})", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("BM25+OCR candidate pool size k", color=INK, fontsize=9)
    axes[0].set_ylabel("Strict composable success (test)", color=INK, fontsize=9)
    handles = {lab: h for ax in axes for h, lab in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=8, loc="lower center", ncol=3,
               labelcolor=INK)
    fig.suptitle(f"Stage B ({title}): adaptive 2–3 chart selection vs pool depth", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


ANSWER_PANELS = [  # (title, {reader: [table-qa runs]}, learned-method substring)
    ("v1 bridge, k = 40, set model v3 (n=206)",
     {"DePlot": ["tableqa_fix_cov_bridge_k40"], "Qwen2.5-VL-7B table": ["tableqa_vlm_cov_bridge_k40"]},
     "learned_setcov_"),
    ("v2 bridge, k = 40, set model v3 (n=334)",
     {"DePlot": ["tableqa_fix_cov_bridge2_k40"], "Qwen2.5-VL-7B table": ["tableqa_vlm_cov_bridge2_k40"]},
     "learned_setcov_"),
    ("Publisher holdout (OWID), fine-tuned pair (n=756)",
     {"DePlot": ["tableqa_fix_pubhold", "tableqa_fix_pubhold_ft_s42", "tableqa_fix_pubhold_ft_s43s44"],
      "Qwen2.5-VL-7B table": ["tableqa_vlmtable7b_pubhold_bm25ocr", "tableqa_vlmtable7b_pubhold_ft_s42",
                              "tableqa_vlmtable7b_pubhold_ft_s43s44"]},
     "learned_ft_"),
]
ANSWER_GROUPS = ["Top-2", "Learned", "Oracle", "Gold"]


def _answer_group(method: str, learned: str) -> str | None:
    if method.endswith("top2"):
        return "Top-2"
    if "oracle" in method:
        return "Oracle"
    if method == "gold_evidence":
        return "Gold"
    return "Learned" if learned in method else None


def answer_figure(runs: Path, out: Path) -> dict:
    """Answer accuracy (test) by evidence source and chart-to-table reader; learned bars are the seed
    mean with a min-max whisker."""
    data = {}
    for title, readers, learned in ANSWER_PANELS:
        d = data[title] = {}
        for reader, names in readers.items():
            vals: dict[str, dict[str, float]] = {g: {} for g in ANSWER_GROUPS}
            for name in names:
                for m, v in json.loads((runs / name / "report.json").read_text())["methods"].items():
                    g = _answer_group(m, learned)
                    if g:
                        vals[g][m] = v["correct"]["mean"]
            d[reader] = {g: {"mean": st.mean(x.values()), "min": min(x.values()), "max": max(x.values()),
                             "n_seeds": len(x)} for g, x in vals.items() if x}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=150, facecolor=SURFACE, sharey=True)
    w = 0.38
    for ax, (title, readers, _) in zip(axes, ANSWER_PANELS):
        _style(ax)
        for r_i, reader in enumerate(readers):
            d = data[title][reader]
            xs = [g_i + (r_i - 0.5) * (w + 0.02) for g_i in range(len(ANSWER_GROUPS))]
            means = [d[g]["mean"] for g in ANSWER_GROUPS]
            ax.bar(xs, means, width=w, color=SLOTS[r_i], edgecolor=SURFACE, linewidth=2,
                   label=reader if ax is axes[0] else None)
            lg = d["Learned"]
            x = xs[1]
            if lg["n_seeds"] > 1:
                ax.vlines(x, lg["min"], lg["max"], color=INK, linewidth=1)
            ax.annotate(f"{lg['mean']:.2f}", (x, lg["max"]), xytext=(0, 3), textcoords="offset points",
                        fontsize=7.5, color=INK, ha="center")
        ax.set_xticks(range(len(ANSWER_GROUPS)))
        ax.set_xticklabels(ANSWER_GROUPS, fontsize=8.5, color=INK)
        ax.set_ylim(0, 0.8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    axes[0].set_ylabel("Answer accuracy (test)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle("Answer level: derender-then-execute accuracy by evidence source and reader", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


A = "bm25_visible_text_ocr_"
TRACK_METHODS = [  # (label, method key without seed suffix); learned keys end in "_s" and are seed-averaged
    ("Join + 7B question parse (frozen reference)", "parsed"),
    ("VLM-schema join, 7B reader", "vlm7"),
    ("VLM-schema join, 32B reader", "vlm32"),
    ("Learned, zero-shot", "learned"),
    ("Cascade, 7B reader + zero-shot learned", "cas7"),
    ("Cascade, 32B reader + zero-shot learned", "cas32"),
]
TRACKS = {  # title -> (prefix, tag, learned stem, oracle key, run per method)
    "T4a Stage A": (A, "owidg", "pair_so400m_owidg_zs", "oracle_compat_UPPER_BOUND",
                    {"parsed": "eval_t4a_owidg_k20", "7": "eval_t4a_owidg_cascade_k20",
                     "32": "eval_t4a_owidg_vlm32cascade_k20"}),
    "T4a Stage B": ("", "owidgb", "setcovpool_so400m_ocr_owidgb_zs", "oracle_set_UPPER_BOUND",
                    {"parsed": "evalsets_t4a_owidgb_k40", "7": "evalsets_t4a_owidgb_cascade_k40",
                     "32": "evalsets_t4a_owidgb_vlm32cascade_k40"}),
    "T4a x paraphrase, Stage A": (A, "owidg", "pair_so400m_owidg_zs", "oracle_compat_UPPER_BOUND",
                                  {"parsed": "eval_t4a_para_vlmcascade_k20", "7": "eval_t4a_para_vlmcascade_k20",
                                   "32": "eval_t4a_para_vlm32cascade_k20"}),
    "T4a x paraphrase, Stage B": ("", "owidgb", "setcovpool_so400m_ocr_owidgb_zs", "oracle_set_UPPER_BOUND",
                                  {"parsed": "evalsets_t4a_para_vlmcascade_k40", "7": "evalsets_t4a_para_vlmcascade_k40",
                                   "32": "evalsets_t4a_para_vlm32cascade_k40"}),
}


def _strict(runs: Path, run: str, key: str) -> dict:
    """Mean / min / max strict success of ``key`` (``..._s`` = mean over seeds 42-44) in a run's test report."""
    t = json.loads((runs / run / "report.json").read_text())["splits"]["test"]
    keys = [f"{key}{s}" for s in (42, 43, 44)] if key.endswith("_s") else [key]
    v = [t[k]["summary"]["metrics"]["strict_composable_success"]["mean"] for k in keys]
    return {"mean": st.mean(v), "min": min(v), "max": max(v), "n_seeds": len(v)}


def tracks_figure(runs: Path, out: Path) -> dict:
    """Real-chart tracks (T4a, T4a x paraphrase): extraction vs learned vs cascade, test strict success."""
    data = {}
    for title, (pre, tag, stem, oracle, r) in TRACKS.items():
        join = f"{pre}derender_join_vlmtable7b_{tag}"
        cas = f"cascade__derender_join_vlmtable7b_{tag}_llmparse_vlmschema__learned_{stem}_s"  # hybrids: no prefix
        keys = {"parsed": (r["parsed"], f"{join}_llmparse"), "vlm7": (r["7"], f"{join}_llmparse_vlmschema"),
                "vlm32": (r["32"], f"{join}_llmparse_vlmschema"), "learned": (r["7"], f"{pre}learned_{stem}_s"),
                "cas7": (r["7"], cas), "cas32": (r["32"], cas), "oracle": (r["7"], f"{pre}{oracle}")}
        data[title] = {m: _strict(runs, run, key) for m, (run, key) in keys.items()}
    fig, axes = plt.subplots(1, len(TRACKS), figsize=(11, 3.9), dpi=150, facecolor=SURFACE, sharey=True)
    for ax, (title, d) in zip(axes, data.items()):
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for i, ((_, m), color) in enumerate(zip(TRACK_METHODS, SLOTS)):
            v = d[m]
            ax.barh(i, v["mean"], height=0.7, color=color, edgecolor=SURFACE, linewidth=1.5)
            if v["n_seeds"] > 1:
                ax.plot([v["min"], v["max"]], [i, i], color=INK, linewidth=1)
            ax.annotate(f"{v['mean']:.2f}", (v["max"], i), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7, color=INK2)
        ax.axvline(d["oracle"]["mean"], color=INK, linestyle="--", linewidth=1)
        ax.set_xlim(0, 1.12)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].set_yticks(range(len(TRACK_METHODS)), [lab for lab, _ in TRACK_METHODS], fontsize=8)
    axes[0].invert_yaxis()
    fig.supxlabel("Strict composable success on test (440 questions; black line = seed min-max; dashed = oracle)",
                  fontsize=9, color=INK)
    fig.suptitle("Real OWID charts: a strong extraction reader closes the gap; a weak one needs the learned fallback",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


def tracer_figure(out: Path) -> dict:
    """Pixel line tracer (sg001, lanes TR / TR2): reference-chart answers, LoRA table reader vs the tracer hybrid, from
    reports/tracer_eval{,_v2}.json (scripts/tracer_eval.py; strict grade, n8-mix standardized, paired 95% CIs)."""
    v1 = json.loads((REPO / "reports" / "tracer_eval.json").read_text())
    v2 = json.loads((REPO / "reports" / "tracer_eval_v2.json").read_text())
    tracks = ["dense n2, A", "dense n4, A", "dense n8, A", "dense n12, A", "dense n8, B", "T4a, A", "T4a, B"]
    labels = ["Dense\n2", "Dense\n4", "Dense\n8", "Dense\n12", "Dense 8\nStage B", "T4a\nA", "T4a\nB"]
    data = {t: {"lora": v1[f"{t}/strict"]["lora_std"], "v1": v1[f"{t}/strict"]["tracer_std"], "v1_ci": v1[f"{t}/strict"]["ci"],
                "v2": v2[f"{t}/strict"]["tracer_std"], "v2_ci": v2[f"{t}/strict"]["ci"]} for t in tracks}
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150, facecolor=SURFACE)
    _style(ax)
    x = list(range(len(tracks)))
    w = 0.26
    bars = [("LoRA table reader (r42)", "lora", SLOTS[0]), ("Tracer v1 (pre-registered)", "v1", SLOTS[1]),
            ("Tracer v2 (post hoc)", "v2", SLOTS[2])]
    for i, (lab, key, color) in enumerate(bars):
        xs = [xi + (i - 1) * w for xi in x]
        ys = [data[t][key] for t in tracks]
        ax.bar(xs, ys, width=w - 0.03, color=color, label=lab)
        for xx, yy in zip(xs, ys):
            ax.annotate(f"{yy:.2f}", (xx, yy), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Reference-chart answers (strict)", fontsize=8, color=INK)
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return data


def series_count_figure(runs: Path, out: Path) -> dict:
    """Matched-concept density sweep (sg035): reference-chart answers (n8-mix standardized) and cells within 5% by countries
    per chart. Numbers come from scripts/density_sweep.py's loaders and from runs/diag_extract_dense*/summary.json."""
    import sys

    import numpy as np

    sys.path.insert(0, str(REPO / "scripts"))
    import density_sweep as dsw

    root = runs.parent
    ops, w8 = {}, collections.Counter()
    for n, d in dsw.DATASETS.items():
        for line in (root / "data" / "datasets" / d / "questions" / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            if q["split"] == "test":
                ops[q["question_id"]] = q["program"].get("op")
                if n == 8:
                    w8[q["program"].get("op")] += 1
    ns = sorted(dsw.DATASETS)
    data = {"answers": {}, "cells": {}}
    for rd in dsw.READERS:
        data["answers"][rd] = {n: (dsw.standardized(r, w8) if (r := dsw.load_rows(runs, n, rd, ops)) else None) for n in ns}
    # n12: only the 1,536-token reads (768 tokens truncate 12 x 10 tables; lanes BKT*, cells from lane RD), when all exist
    n12 = runs / "diag_extract_dense_n12_t1536_all" / "summary.json"
    ns = [n for n in ns if n != 12 or (n12.exists() and len(json.loads(n12.read_text())) == 4)]
    for n in ns:
        tag = "dense" if n == 8 else f"dense_n{n}"
        f = n12 if n == 12 else runs / f"diag_extract_{tag}" / "summary.json"
        summ = json.loads(f.read_text())
        data["cells"][n] = {rd.replace(f"_{tag}", "").replace("_t1536", ""): v[f"owid_grapher/?/{n}series"]["cells_within_tol"]
                            for rd, v in summ.items()}
    lora = [f"loratable7b_r{s}" for s in (42, 43, 44)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, facecolor=SURFACE)
    ax = axes[0]
    _style(ax)
    series = [("LoRA table reader (3 seeds)", [[data["answers"][r][n] for r in lora] for n in ns]),
              ("Unadapted 7B tables", [[data["answers"]["vlmtable7b"][n]] for n in ns]),
              ("Targeted 7B reads", [[data["answers"]["targeted7b"][n]] for n in ns])]
    for (lab, vals), color, mk, dy in zip(series, SLOTS, "osD", (-17, -15, 6)):
        m = [float(np.mean(v)) for v in vals]
        ax.plot(ns, m, color=color, marker=mk, linewidth=1.8, label=lab)
        if len(vals[0]) > 1:
            ax.vlines(ns, [min(v) for v in vals], [max(v) for v in vals], color=color, linewidth=1)

    ax.axhline(0.686, color=INK, linestyle="--", linewidth=1)
    ax.annotate("T4a (15 values), LoRA r42", (8, 0.686), xytext=(-4, 4), textcoords="offset points", ha="right",
                fontsize=7, color=INK2)
    ax.set_xticks(ns)
    ax.set_xlabel("Countries per chart (10 years each)", fontsize=8, color=INK)
    ax.set_ylabel("Reference-chart answers (n8 operation mix)", fontsize=8, color=INK)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.set_ylim(0.3, 0.8)
    ax = axes[1]
    _style(ax)
    for (lab, keys), color, mk in zip([("LoRA table reader (3 seeds)", lora), ("Unadapted 7B tables", ["vlmtable7b"])],
                                      SLOTS, "os"):
        vals = [[data["cells"][n][k] for k in keys] for n in ns]
        m = [float(np.mean(v)) for v in vals]
        ax.plot(ns, m, color=color, marker=mk, linewidth=1.8, label=lab)
        if len(keys) > 1:
            ax.vlines(ns, [min(v) for v in vals], [max(v) for v in vals], color=color, linewidth=1)

    ax.set_xticks(ns)
    ax.set_xlabel("Countries per chart (10 years each)", fontsize=8, color=INK)
    ax.set_ylabel("Cells read within 5% (test charts)", fontsize=8, color=INK)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.set_ylim(0.3, 0.8)
    fig.suptitle("Same concepts, years and countries: reading falls with the number of series per chart",
                 fontsize=10, color=INK, x=0.01, ha="left")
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
    if all((runs / f"cm_{t}" / "report.json").exists() for t in DENSITY_RUNS.values()):
        d = composable_density_figure(runs, figs / "composable_recall_density_test.png")
        (figs / "composable_recall_density_test.json").write_text(json.dumps(d, indent=2))
    d = ablation_figure(runs, figs / "ablation_twin_rejection_test.png")
    (figs / "ablation_twin_rejection_test.json").write_text(json.dumps(d, indent=2))
    if all((runs / t / "report.json").exists() for t in V1_RUNS.values()):
        d = v1_figure(runs, figs / "v1_headline_test.png")
        (figs / "v1_headline_test.json").write_text(json.dumps(d, indent=2))
    for tag, suffix in (("v1", ""), ("v2", "_v2")):
        d = stageb_pool_figure(runs, figs / f"stageb_pool_depth{suffix}_test.png", tag)
        (figs / f"stageb_pool_depth{suffix}_test.json").write_text(json.dumps(d, indent=2))
    if all((runs / n / "report.json").exists() for _, rd, _ in ANSWER_PANELS for ns in rd.values() for n in ns):
        d = answer_figure(runs, figs / "answer_level_test.png")
        (figs / "answer_level_test.json").write_text(json.dumps(d, indent=2))
    if all((runs / run / "report.json").exists() for *_, r in TRACKS.values() for run in r.values()):
        d = tracks_figure(runs, figs / "real_chart_tracks_test.png")
        (figs / "real_chart_tracks_test.json").write_text(json.dumps(d, indent=2))
    if all((runs / f"diag_extract_{t}" / "summary.json").exists() for t in ("dense", "dense_n2", "dense_n4")):
        d = series_count_figure(runs, figs / "dense_series_count_test.png")
        (figs / "dense_series_count_test.json").write_text(json.dumps(d, indent=2, default=str))
    if (REPO / "reports" / "tracer_eval.json").exists() and (REPO / "reports" / "tracer_eval_v2.json").exists():
        d = tracer_figure(figs / "dense_tracer_test.png")
        (figs / "dense_tracer_test.json").write_text(json.dumps(d, indent=2))
    print(f"wrote figures to {figs}")


if __name__ == "__main__":
    main()

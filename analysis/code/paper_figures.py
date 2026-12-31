"""Draw Figures 1 to 6.

    python analysis/code/paper_figures.py --out output

Every plotted value is read from analysis/build/ or study/. Writes <out>/figures/Fig*.png and .pdf.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from common import BUILD, LEVELS, PARTIALLY, RATER_KEYS, ROOT, SEED
from figure_style import (BRICK, DASHED, DOTTED, GARNET, GOLD, LEVEL_COLORS, MODEL_NAMES, MUTED,
                          NIGHT, SAND, WATER, category_axis, grid, level_legend, panel_letter, save,
                          set_style)
from results import N_PAIRS, backend_runs, latencies, ledger, load_results, repeat_runs

TIERS = [(True, GARNET, "o"), (False, WATER, "s")]


def read_json(name):
    return json.loads((BUILD / name).read_text(encoding="utf-8"))


def figure1(results, out):
    """Study flow."""
    models = results.groupby("name").commercial.first()
    corpus = pd.read_csv(ROOT / "study/corpus_counts.csv")
    sample = pd.read_csv(ROOT / "study/sample_manifest.csv")
    ratings = pd.read_csv(ROOT / "study/gold_expert.csv")
    settled = len(pd.read_csv(ROOT / "study/gold_labels.csv"))
    rated = [int((ratings.rater_key == key).sum()) for key in RATER_KEYS]
    both = int(ratings.groupby(["manuscript", "pair_id"]).size().eq(2).sum())
    claims_sampled = sample.groupby("manuscript").claim_id.nunique().sum()
    coverage = round(100 * corpus.checkable.sum() / corpus.pairs.sum())

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.05, 4.75)

    def box(x, y, w, h, head, detail="", face="white", edge=NIGHT):
        ax.add_patch(FancyBboxPatch((x, y), w, h, fc=face, ec=edge, lw=0.8,
                                    boxstyle="round,pad=0.02,rounding_size=0.08"))
        if not detail:
            ax.text(x + w / 2, y + h / 2, head, ha="center", va="center", fontsize=7.5,
                    linespacing=1.3)
            return
        ax.text(x + w / 2, y + h - 0.2, head, ha="center", va="center", fontsize=7.5,
                fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.36) / 2, detail, ha="center", va="center", fontsize=6.5,
                color=MUTED, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=NIGHT, shrinkA=0, shrinkB=0))

    w, h = 2.3, 0.9
    left = [0.1, 2.6, 5.1, 7.6]
    center = [x + w / 2 for x in left]
    top, middle, lower, bottom = 3.8, 2.45, 1.1, 0.0
    expert = dict(face="#F7F3EA", edge=GOLD)
    model = dict(face="#F6EEF0", edge=GARNET)

    box(left[0], top, w, h, f"{len(corpus)} manuscripts",
        f"{corpus.claims.sum()} claims\n{corpus.pairs.sum()} claim–reference pairs")
    box(left[1], top, w, h, f"{corpus.checkable.sum()} checkable pairs",
        f"full source retrieved\n({coverage}% of pairs)")
    box(left[2], top, w, h, f"{len(sample)} sampled pairs",
        f"from {claims_sampled} claims,\nweighted sampling")
    box(left[0], middle, left[1] + w - left[0], h, "Passage retrieval, identical for every model",
        "20 passages by similarity,\n6 kept by a reranker", face="#F4F4F4", edge=MUTED)
    box(left[2], middle, w, h, "Expert rating",
        f"Rater 1, {rated[0]} pairs; Rater 2, {rated[1]}\n{both} rated by both", **expert)
    box(left[2], lower, w, h, "Reference standard",
        f"{settled} settled pairs\n{len(sample) - settled} disputed pairs", **expert)
    box(left[3], middle, w, h, f"{len(models)} language models",
        f"{models.sum()} commercial\n{(~models).sum()} open-weight", **model)
    box(left[3], lower, w, h, f"{len(results)} configurations", "reasoning and\nprompting settings", **model)
    box(left[2], bottom, left[3] + w - left[2], 0.7,
        "Agreement of each configuration\nwith the reference standard")

    arrow(left[0] + w, top + h / 2, left[1], top + h / 2)
    arrow(left[1] + w, top + h / 2, left[2], top + h / 2)
    ax.plot([left[2] + w, center[3]], [top + h / 2] * 2, color=NIGHT, lw=0.8)
    arrow(center[3], top + h / 2, center[3], middle + h)
    arrow(center[1], top, center[1], middle + h)
    arrow(center[2], top, center[2], middle + h)
    for x in center[2:]:
        arrow(x, middle, x, lower + h)
        arrow(x, lower, x, bottom + 0.7)
    save(fig, out, "Fig1_study_flow")


def figure2(out):
    """How each expert used the scale (A), and where they agreed on the shared pairs (B)."""
    scale = read_json("expert_scale.json")
    rows = [("Rater 1, all pairs rated", scale["dist_all"]["rater1"]),
            ("Rater 2, all pairs rated", scale["dist_all"]["rater2"]),
            ("Rater 1, shared pairs", scale["dist_shared"]["rater1"]),
            ("Rater 2, shared pairs", scale["dist_shared"]["rater2"])][::-1]
    fig = plt.figure(figsize=(7.0, 2.7))
    layout = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.55)

    ax = fig.add_subplot(layout[0])
    for y, (_, counts) in enumerate(rows):
        n, left = sum(counts.values()), 0
        for level in LEVELS:
            width = 100 * counts[level] / n
            ax.barh(y, width, left=left, color=LEVEL_COLORS[level], height=0.62,
                    edgecolor="white", lw=1)
            if counts[level]:
                ax.text(left + width / 2, y, str(counts[level]), ha="center", va="center",
                        fontsize=6.5, color=NIGHT if level == PARTIALLY else "white")
            left += width
        ax.text(101.5, y, f"n = {n}", va="center", fontsize=6.5, color=MUTED)
    category_axis(ax, range(4), [label for label, _ in rows])
    ax.axhline(1.5, color=NIGHT, lw=0.6, ls=DOTTED)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Verdicts (% of pairs rated)")
    level_legend(ax)
    panel_letter(ax, "A", 1.12)

    ax = fig.add_subplot(layout[1])
    counts = np.array(scale["matrix_rows_rater1_cols_rater2"])
    for (i, j), n in np.ndenumerate(counts):
        if i == j:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=SAND, ec="none", zorder=0))
        if n:
            ax.scatter(j, i, s=900 * n / counts.max(), color=GARNET, lw=0, zorder=2)
        ax.text(j, i, str(n), ha="center", va="center", fontsize=8, zorder=3,
                color="white" if n else NIGHT, fontweight="bold" if i == j else "normal")
    short = ["Fully", "Partially", "Unsub."]
    ax.set_xticks(range(3))
    ax.set_xticklabels(short, fontsize=7.5)
    category_axis(ax, range(3), short)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_aspect("equal")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel(f"Rater 2 (n = {scale['n_shared']} shared pairs)")
    ax.set_ylabel("Rater 1")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    panel_letter(ax, "B", 1.12)
    save(fig, out, "Fig2_expert_scale_use")


def figure3(results, out):
    """Every configuration against Rater 1, Rater 2 and the reference standard."""
    by_expert = pd.read_csv(BUILD / "model_vs_expert_strict.csv").set_index("cell")
    experts = read_json("human_agreement.json")
    n_reference = len(pd.read_csv(ROOT / "study/gold_labels.csv"))
    results = results.assign(k_r1=results.cell.map(by_expert.k_r1),
                             k_r2=results.cell.map(by_expert.k_r2))
    order = list(results.groupby("model").ipw_kappa.median().sort_values().index)
    n_shared = experts["n_pairs"]
    expert_kappa = experts["strict"]["kappa"]
    panels = [("k_r1", f"Against Rater 1\n({n_shared} shared pairs)", True),
              ("k_r2", f"Against Rater 2\n({n_shared} shared pairs)", True),
              ("ipw_kappa", f"Against the reference standard\n({n_reference} pairs, weighted)",
               False)]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.7), sharey=True, gridspec_kw=dict(wspace=0.12))
    for letter, ax, (column, title, show_experts) in zip("ABC", axes, panels):
        if show_experts:
            ax.axvspan(*experts["strict"]["ci"], color=GOLD, alpha=0.28, lw=0, zorder=0)
            ax.axvline(expert_kappa, color=GOLD, lw=1.6, zorder=1)
            ax.text(expert_kappa + 0.02, len(order) - 0.1, "Experts with\neach other",
                    color=BRICK, fontsize=6.3, va="bottom")
        ax.axvline(0, color=NIGHT, lw=0.6, zorder=1)
        overall = results[column].median()
        ax.axvline(overall, color=MUTED, lw=0.8, ls=DASHED, zorder=1)
        ax.text(overall - 0.02, len(order) - 0.1, "Median", color=MUTED, fontsize=6.3, ha="right",
                va="bottom")
        for y, model in enumerate(order):
            rows = results[results.model == model]
            _, color, marker = TIERS[0] if rows.commercial.iloc[0] else TIERS[1]
            edge = color if rows.commercial.iloc[0] else NIGHT
            ax.scatter(rows[column], [y] * len(rows), s=13, facecolor="white", edgecolor=edge,
                       lw=0.7, marker=marker, zorder=2)
            ax.scatter([rows[column].median()], [y], s=34, color=color, edgecolor=edge, lw=0.7,
                       marker=marker, zorder=3)
        ax.set_xlim(-0.4, 1.0)
        ax.set_xticks([-0.4, 0, 0.4, 0.8])
        ax.set_ylim(-0.7, len(order) + 0.9)
        grid(ax, "x")
        ax.set_title(title, fontsize=7.5, loc="left", pad=16)
        panel_letter(ax, letter, 1.10)
    category_axis(axes[0], range(len(order)), [MODEL_NAMES[m] for m in order], fontsize=7.3)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("Cohen's κ, two-level scheme", fontsize=8, y=0.02)
    handles = [
        Line2D([], [], marker="o", ls="", color=GARNET, ms=5,
               label="Commercial, median of configurations"),
        Line2D([], [], marker="s", ls="", color=WATER, mec=NIGHT, ms=5,
               label="Open-weight, median of configurations"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=4,
               label="Single configuration")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.8,
               bbox_to_anchor=(0.55, -0.06), handletextpad=0.3)
    save(fig, out, "Fig3_agreement_by_expert")


def figure4(results, out):
    """Within-model contrasts (A), and claims citing one or several references (B)."""
    contrasts = pd.read_csv(BUILD / "contrasts_lancet2strict.csv")
    split = read_json("human_agreement.json")["split"]
    counts = read_json("sensitivity.json")["single_several"]
    kinds = [("shots", "Few-shot − zero-shot"),
             ("prompted CoT", "Step-by-step prompt − direct"),
             ("effort", "High − low effort"), ("native toggle", "Reasoning on − off")]
    fig = plt.figure(figsize=(7.0, 3.0))
    layout = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.45)

    ax = fig.add_subplot(layout[0])
    rng = np.random.default_rng(SEED)
    labels = []
    for i, (kind, label) in enumerate(kinds):
        rows = contrasts[contrasts.kind == kind]
        pooled = rows[rows.tier == "pooled"].iloc[0]
        single = rows[rows.tier != "pooled"]
        y = i + rng.uniform(-0.16, 0.16, len(single))
        commercial = single.tier.eq("frontier").to_numpy()
        difference = single["diff"].to_numpy()
        ax.scatter(difference[commercial], y[commercial], s=11, color=GARNET, alpha=0.85, lw=0,
                   zorder=2)
        ax.scatter(difference[~commercial], y[~commercial], s=11, color=WATER, edgecolor=NIGHT,
                   lw=0.4, marker="s", zorder=2)
        ax.plot([pooled.lo, pooled.hi], [i + 0.34] * 2, color=NIGHT, lw=1.6,
                solid_capstyle="round")
        ax.scatter([pooled["diff"]], [i + 0.34], marker="D", s=26, color=NIGHT, zorder=3)
        labels.append(f"{label}\n{len(single)} comparisons")
    ax.axvline(0, color=NIGHT, lw=0.7)
    ax.spines["left"].set_visible(False)
    category_axis(ax, [i + 0.1 for i in range(4)], labels, fontsize=6.8)
    ax.set_xlim(-0.3, 0.3)
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
    ax.set_ylim(-0.5, 3.75)
    ax.set_xlabel("Within-model change in κ")
    grid(ax, "x")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=GARNET, ms=4, label="Commercial"),
        Line2D([], [], marker="s", ls="", color=WATER, mec=NIGHT, ms=4, label="Open-weight"),
        Line2D([], [], marker="D", color=NIGHT, ms=4, lw=1.6, label="Mean, 95% CI")],
        loc="lower left", fontsize=6.5, ncol=3, bbox_to_anchor=(0, 1.0))
    panel_letter(ax, "A", 1.14)

    ax = fig.add_subplot(layout[1])
    ax.plot([-0.2, 1], [-0.2, 1], color=MUTED, lw=0.7, ls=DASHED, zorder=1)
    for commercial, color, marker in TIERS:
        rows = results[results.commercial == commercial]
        ax.scatter(rows.single_kappa, rows.multi_kappa, s=13, color=color, lw=0.5, marker=marker,
                   edgecolor=color if commercial else NIGHT, alpha=0.9, zorder=2)
    experts = (split["one_reference"]["kappa"], split["several_references"]["kappa"])
    ax.scatter(*experts, marker="*", s=120, color=GOLD, edgecolor=NIGHT, lw=0.7, zorder=4)
    ax.annotate("Experts", experts, (0.08, 0.82), fontsize=6.8,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=NIGHT))
    ax.set(xlim=(-0.2, 1), ylim=(-0.2, 1), xticks=[0, 0.5, 1.0], yticks=[0, 0.5, 1.0])
    ax.set_aspect("equal", anchor="W")
    grid(ax)
    ax.set_xlabel(f"κ, claims citing one\nreference ({counts['n_single']} pairs)", fontsize=7.5)
    ax.set_ylabel(f"κ, claims citing several\n({counts['n_several']} pairs)", fontsize=7.5)
    panel_letter(ax, "B", 1.06)
    save(fig, out, "Fig4_sources_of_disagreement")


def figure5(out):
    """Repeat runs of each open-weight model (A), and one configuration on two backends (B)."""
    repeats = repeat_runs()
    cpu, gpu = backend_runs()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.7),
                                 gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.55))

    rows = range(len(repeats))
    unchanged = [100 * n / N_PAIRS for _, n in repeats]
    ax.hlines(rows, 0.85, unchanged, color="#E6E6E6", lw=1)
    ax.scatter(unchanged, rows, s=30, color=WATER, edgecolor=NIGHT, lw=0.6, marker="s", zorder=3,
               clip_on=False)
    category_axis(ax, rows, [name for name, _ in repeats])
    ax.set_xlim(85, 100)
    ax.set_xticks([85, 90, 95, 100])
    ax.set_xlabel("Verdicts unchanged on a repeat run (%)")
    grid(ax, "x")
    panel_letter(ax, "A")

    runs = list({**cpu, **gpu}.items())[::-1]
    for y, (_, verdicts) in enumerate(runs):
        left = 0
        for level in LEVELS:
            n = int((verdicts == level).sum())
            bx.barh(y, n, left=left, color=LEVEL_COLORS[level], height=0.66, edgecolor="white",
                    lw=1)
            if n >= 8:
                bx.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=6.5,
                        color=NIGHT if level == PARTIALLY else "white")
            left += n
        if left < len(verdicts):
            bx.barh(y, len(verdicts) - left, left=left, color="#BBBBBB", height=0.66,
                    edgecolor="white", lw=1)
    category_axis(bx, range(len(runs)), [name for name, _ in runs])
    bx.axhline(len(gpu) - 0.5, color=NIGHT, lw=0.6, ls=DOTTED)
    bx.set_xlim(0, N_PAIRS)
    bx.set_xticks([0, 30, 60, 90, N_PAIRS])
    bx.set_xlabel(f"Verdicts, Qwen 3.6 35B (n = {N_PAIRS})")
    level_legend(bx)
    panel_letter(bx, "B")
    save(fig, out, "Fig5_reproducibility")


def figure6(results, out):
    """Time per pair (A), and cost against agreement for commercial configurations (B)."""
    seconds, expert_seconds = latencies()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.6),
                                 gridspec_kw=dict(width_ratios=[1, 1], wspace=0.45))
    groups = [("Expert", expert_seconds, GOLD),
              ("Open-weight model,\nlocal workstation",
               seconds[seconds.tier == "local"].latency_s.dropna(), WATER),
              ("Commercial model", seconds[seconds.tier == "frontier"].latency_s.dropna(), GARNET)]
    for y, (_, values, color) in enumerate(groups):
        p5, q1, median, q3, p95 = np.percentile(values, [5, 25, 50, 75, 95])
        ax.plot([p5, p95], [y, y], color=NIGHT, lw=0.8)
        ax.add_patch(plt.Rectangle((q1, y - 0.22), q3 - q1, 0.44, fc=color, ec=NIGHT, lw=0.7))
        ax.plot([median, median], [y - 0.22, y + 0.22], lw=1.4,
                color="white" if color == GARNET else NIGHT)
        ax.text(p95 * 1.25, y, f"n = {len(values):,}", va="center", fontsize=6.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(1, 20000)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    category_axis(ax, range(3), [label for label, _, _ in groups])
    ax.set_xlabel("Time per pair (s)")
    grid(ax, "x")
    panel_letter(ax, "A")

    costs = ledger().merge(results[["cell", "ipw_kappa"]], on="cell")
    vendors = [("Anthropic", "claude", "o"), ("Google", "gemini", "^"), ("OpenAI", "gpt", "D")]
    for vendor, prefix, marker in vendors:
        rows = costs[costs.model.str.startswith(prefix)]
        bx.scatter(rows.usd, rows.ipw_kappa, marker=marker, s=22, color=GARNET, edgecolor=GARNET,
                   lw=0.5, alpha=0.9)
    bx.set_xscale("log")
    bx.set_xlim(0.04, 20)
    bx.set_xticks([0.05, 0.1, 1, 10])
    bx.set_xticklabels(["0.05", "0.10", "1", "10"])
    bx.set_ylim(0, 0.6)
    bx.set_yticks([0, 0.2, 0.4, 0.6])
    bx.set_xlabel(f"Cost per {N_PAIRS} pairs (US$)")
    bx.set_ylabel("Cohen's κ")
    grid(bx)
    bx.legend(handles=[Line2D([], [], marker=marker, ls="", color=GARNET, ms=4.5, label=vendor)
                       for vendor, _, marker in vendors],
              fontsize=6.5, loc="lower right", handletextpad=0.2)
    panel_letter(bx, "B")
    save(fig, out, "Fig6_time_and_cost")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    out = ap.parse_args().out
    set_style()
    results = load_results()
    figure1(results, out)
    figure2(out)
    figure3(results, out)
    figure4(results, out)
    figure5(out)
    figure6(results, out)
    print(f"wrote Figures 1 to 6 to {out / 'figures'}")


if __name__ == "__main__":
    main()

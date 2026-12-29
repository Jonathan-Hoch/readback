"""Draw Supplementary Figures S1 and S2.

    python analysis/code/supp_heatmaps.py --out output

S1 shows, for each settled pair and configuration, whether the configuration matched the reference
standard, did not match, or gave no answer. S2 shows Cohen's kappa between every two configurations.
Both are unweighted, on the strict two-level scheme, with configurations grouped commercial then
open-weight and ordered by weighted kappa.

Writes <out>/figures/FigS1_*, FigS2_* and analysis/build/supp_heatmaps.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

from common import BUILD, ROOT, SCHEMES, eh, read_csv
from figure_style import BLUE, MUTED, NIGHT, SAND, save, set_style
from results import load_results

NOT_MATCHED, MATCHED, NO_ANSWER = 0, 1, 2


def two_level(path):
    """Strict two-level verdicts of one label file, keyed by (manuscript, pair)."""
    strict = SCHEMES["strict"]
    return {(r["manuscript"], r["pair_id"]): strict[r["verdict"]]
            for r in read_csv(path) if r["verdict"] in strict}


def group_centers(first, total):
    """Tick positions at the middle of two adjacent groups."""
    return [first / 2 - 0.5, first + (total - first) / 2 - 0.5]


def hide_axes(ax):
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)


def figure_s1(gold, keys, configurations, n_commercial, out):
    outcome = np.array([[NO_ANSWER if k not in c else int(c[k] == gold[k]) for c in configurations]
                        for k in keys])
    n_fully = sum(gold[k] == "S" for k in keys)
    n_open = len(configurations) - n_commercial
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    ax.imshow(outcome, aspect="auto", cmap=ListedColormap([SAND, BLUE, "#FFFFFF"]), vmin=0, vmax=2,
              interpolation="nearest")
    ax.axhline(n_fully - 0.5, color=NIGHT, lw=1.2)
    ax.axvline(n_commercial - 0.5, color=NIGHT, lw=1.2)
    ax.set_yticks(group_centers(n_fully, len(keys)))
    ax.set_yticklabels([f"Fully substantiated\n({n_fully} pairs)",
                        f"Partially or\nunsubstantiated\n({len(keys) - n_fully} pairs)"])
    ax.set_xticks(group_centers(n_commercial, len(configurations)))
    ax.set_xticklabels([f"Commercial ({n_commercial} configurations)",
                        f"Open-weight ({n_open} configurations)"])
    hide_axes(ax)
    ax.legend(handles=[Patch(fc=BLUE, label="matched the reference standard"),
                       Patch(fc=SAND, label="did not match"),
                       Patch(fc="#FFFFFF", ec=MUTED, lw=0.6, label="no answer")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=7.5)
    ax.set_ylabel("Settled pairs, ordered within each label by the share of configurations that "
                  "matched", fontsize=7)
    save(fig, out, "FigS1_pair_by_configuration")


def figure_s2(agreement, n_commercial, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    colors = LinearSegmentedColormap.from_list("agreement", ["#F4F4F4", BLUE, NIGHT])
    image = ax.imshow(agreement, cmap=colors, vmin=0, vmax=1, interpolation="nearest")
    ax.axhline(n_commercial - 0.5, color="white", lw=1.5)
    ax.axvline(n_commercial - 0.5, color="white", lw=1.5)
    centers = group_centers(n_commercial, len(agreement))
    ax.set_xticks(centers)
    ax.set_xticklabels(["Commercial", "Open-weight"])
    ax.set_yticks(centers)
    ax.set_yticklabels(["Commercial", "Open-weight"], rotation=90, va="center")
    hide_axes(ax)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Cohen's κ between two configurations", fontsize=7.5)
    bar.outline.set_visible(False)
    save(fig, out, "FigS2_configuration_agreement")


def pairwise_kappa(keys, configurations):
    """Matrix of kappa between configurations, on the pairs both answered."""
    n = len(configurations)
    matrix = np.eye(n)
    for i in range(n):
        for j in range(i):
            a, b = configurations[i], configurations[j]
            shared = [k for k in keys if k in a and k in b]
            matrix[i, j] = matrix[j, i] = eh.cohen_kappa([(a[k], b[k]) for k in shared])
    return matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    out = ap.parse_args().out
    set_style()

    results = load_results().sort_values(["commercial", "ipw_kappa"], ascending=False)
    n_commercial = int(results.commercial.sum())
    gold = two_level(ROOT / "study/gold_labels.csv")
    configurations = [two_level(BUILD / "cells" / f"{cell}.csv") for cell in results.cell]
    matched = {k: np.mean([c[k] == gold[k] for c in configurations if k in c]) for k in gold}
    keys = sorted(gold, key=lambda k: (gold[k] != "S", -matched[k]))

    figure_s1(gold, keys, configurations, n_commercial, out)
    agreement = pairwise_kappa(keys, configurations)
    figure_s2(agreement, n_commercial, out)

    off_diagonal = ~np.eye(len(agreement), dtype=bool)
    commercial = np.arange(len(agreement)) < n_commercial
    with_reference = [eh.cohen_kappa([(gold[k], c[k]) for k in keys if k in c])
                      for c in configurations]

    def median_between(rows, columns):
        block = np.outer(rows, columns) & off_diagonal
        return round(float(np.nanmedian(agreement[block])), 2)

    everything = np.ones(len(agreement), dtype=bool)
    summary = {
        "pairs": len(keys), "configs": len(configurations), "commercial": n_commercial,
        "pairs_under_20pct": sum(m < 0.2 for m in matched.values()),
        "pairs_over_80pct": sum(m > 0.8 for m in matched.values()),
        "median_config_config_kappa": median_between(everything, everything),
        "median_config_reference_kappa_unweighted": round(float(np.median(with_reference)), 2),
        "within_commercial": median_between(commercial, commercial),
        "within_open": median_between(~commercial, ~commercial),
        "across_tiers": median_between(commercial, ~commercial),
    }
    text = json.dumps(summary, indent=1, default=int)
    (BUILD / "supp_heatmaps.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

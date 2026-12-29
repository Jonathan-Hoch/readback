"""Two preregistered comparisons: commercial against open-weight models, and models against baselines.

    python analysis/code/tier_baseline.py [--map lancet2strict]

1. Mean weighted kappa over the commercial configurations minus the mean over the open-weight ones.
   The bootstrap resamples claims once per replicate for every configuration. The contrast is
   repeated without Claude Opus 5.5, which refused some pairs, and on the pairs that model answered
   in all four of its configurations.
2. Macro-F1 of each non-language-model baseline beside the best configuration. A baseline gives a
   score, so it gets the cutoff that maximizes its macro-F1 on the reference labels, which is an
   optimistic upper bound.
"""
import argparse
import collections
import sys

from common import (BUILD, N_BOOT, ROOT, bootstrap_p, eh, group_by_claim, load_configurations,
                    load_design, load_verdicts, percentile_ci, stratified_resamples)

REFUSING_MODEL = "claude-opus-5-5"


def mean(values):
    return sum(values) / len(values)


def macro_f1(pairs):
    return eh.macro_f1_of(eh.prf1(pairs))


def best_cutoff(scored):
    """Return (macro-F1, cutoff) for the cutoff that maximizes macro-F1 on (score, label) pairs."""
    best = (0, None)
    for cutoff in sorted({score for score, _ in scored}):
        f1 = macro_f1([(label, "Substantiated" if score >= cutoff else "Unsubstantiated")
                       for score, label in scored])
        if f1 > best[0]:
            best = (f1, cutoff)
    return best


def tier_contrast(gold, design, configurations, n_boot):
    """Print the commercial minus open-weight difference in mean kappa, three ways."""
    refusing = [c for c in configurations if REFUSING_MODEL in c]
    always_answered = set(gold).intersection(*(configurations[c] for c in refusing))
    others = [c for c in configurations if c not in refusing]
    variants = {
        "all models": (list(configurations), set(gold)),
        "without Opus 5.5": (others, set(gold)),
        f"pairs Opus 5.5 answered in all four configurations (n={len(always_answered)})":
            (list(configurations), always_answered),
    }

    def tier_means(sample, names, allowed):
        kappas = collections.defaultdict(list)
        for name in names:
            keys = [k for k in sample if k in configurations[name] and k in allowed]
            kappas[name.split("__")[0]].append(
                eh.cohen_kappa([(gold[k], configurations[name][k]) for k in keys],
                               [design[k]["w"] for k in keys]))
        return mean(kappas["frontier"]), mean(kappas["local"])

    keys = sorted(gold)
    clusters = group_by_claim(keys, {k: design[k]["cluster"] for k in keys})
    replicates = collections.defaultdict(list)
    for sample in stratified_resamples(clusters, n_boot):
        for label, (names, allowed) in variants.items():
            commercial, open_weight = tier_means(sample, names, allowed)
            replicates[label].append(commercial - open_weight)

    print(f"mean weighted kappa, commercial minus open-weight, {n_boot} bootstrap replicates")
    for label, (names, allowed) in variants.items():
        commercial, open_weight = tier_means(keys, names, allowed)
        low, high = percentile_ci(replicates[label])
        print(f"  {label}: commercial {commercial:.3f}, open-weight {open_weight:.3f}, "
              f"difference {commercial - open_weight:.3f} [{low:.3f}, {high:.3f}], "
              f"bootstrap P {bootstrap_p(replicates[label]):.4f}")


def baseline_comparison(gold, configurations, scheme):
    """Print each baseline's best macro-F1 beside the best configuration's."""
    print("\nbaselines, cutoff fitted on the reference labels, unweighted macro-F1")
    for name in ("nli", "rerank", "lexical"):
        rows = eh.load(BUILD / f"baselines/baseline__{name}.csv", eh.TAXONOMY_MAPS[scheme], None,
                       True, score_mode=True)
        scored = [(rows[k]["score"], gold[k]) for k in sorted(gold)
                  if k in rows and "score" in rows[k]]
        f1, cutoff = best_cutoff(scored)
        print(f"  {name}: n {len(scored)}, best macro-F1 {f1:.3f} at cutoff {cutoff:.4f}")
    scores = {c: macro_f1([(gold[k], v) for k, v in verdicts.items()])
              for c, verdicts in configurations.items()}
    best = max(scores, key=scores.get)
    print(f"  best configuration by macro-F1: {best} {scores[best]:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", default="lancet2strict", choices=sorted(eh.TAXONOMY_MAPS))
    ap.add_argument("-B", type=int, default=N_BOOT, help="bootstrap replicates")
    args = ap.parse_args()
    gold = load_verdicts(ROOT / "study/gold_labels.csv", args.map)
    configurations = {name: {k: v for k, v in verdicts.items() if k in gold}
                      for name, verdicts in load_configurations(args.map).items()}
    tier_contrast(gold, load_design().rows, configurations, args.B)
    baseline_comparison(gold, configurations, args.map)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

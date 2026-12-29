"""Secondary analysis: agreement when the 14 disputed pairs are included.

    python analysis/code/adjudicated_check.py

Scores every configuration against four label sets: the 103 settled pairs (primary), all 117 with
the adjudicated verdicts, and all 117 with each expert's own verdict on the disputed pairs. Claude
Opus 5.5 is also reported separately, because it refused some pairs. Rank agreement is the Spearman
correlation of the configurations' kappas on the settled pairs with those on each expert's label set.
Writes analysis/build/adjudicated.json.
"""
import json
import statistics

from common import BUILD, ROOT, eh, load_configurations, load_design, load_verdicts

SCHEME = "lancet2strict"
LABEL_SETS = {
    "primary_103": ROOT / "study/gold_labels.csv",
    "adjudicated_117": BUILD / "gold_adjudicated.csv",
    "rater1_bound_117": BUILD / "gold_bound_rater1.csv",
    "rater2_bound_117": BUILD / "gold_bound_rater2.csv",
}


def weighted_kappa(gold, verdicts, weight):
    """Inverse-probability-weighted kappa on the pairs the configuration answered."""
    keys = [k for k in gold if k in verdicts]
    return eh.cohen_kappa([(gold[k], verdicts[k]) for k in keys], [weight[k] for k in keys])


def summarize(gold, kappas):
    opus = [c for c in kappas if "claude-opus-5-5" in c]
    best = max(kappas, key=kappas.get)
    ranked = sorted(kappas.values(), reverse=True)
    return {
        "n": len(gold),
        "median_kappa": round(statistics.median(kappas.values()), 3),
        "max_kappa": round(kappas[best], 3),
        "best": best.split("__", 2)[2],
        "median_without_opus55": round(
            statistics.median(k for c, k in kappas.items() if c not in opus), 3),
        "opus55": {c.split("__", 3)[3]: round(kappas[c], 3) for c in opus},
        "opus55_rank_of_best": 1 + ranked.index(max(kappas[c] for c in opus)),
    }


def main():
    weight = {k: row["w"] for k, row in load_design().rows.items()}
    configurations = load_configurations(SCHEME)
    gold = {name: load_verdicts(path, SCHEME) for name, path in LABEL_SETS.items()}
    kappas = {name: {c: weighted_kappa(labels, v, weight) for c, v in configurations.items()}
              for name, labels in gold.items()}
    results = {name: summarize(gold[name], kappas[name]) for name in LABEL_SETS}
    settled = list(kappas["primary_103"].values())
    results["rank_agreement"] = {
        name: round(statistics.correlation(settled, list(kappas[name].values()),
                                           method="ranked"), 3)
        for name in ("rater1_bound_117", "rater2_bound_117")}
    text = json.dumps(results, indent=1)
    (BUILD / "adjudicated.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

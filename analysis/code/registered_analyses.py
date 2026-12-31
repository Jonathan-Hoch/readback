"""The three confirmatory comparisons, analyzed as the registration specified them.

    python analysis/code/registered_analyses.py

The registration (doi.org/10.17605/OSF.IO/X2ZU4) set 10,000 bootstrap resamples and a Bonferroni
correction over three comparisons, so each comparison has a 95% and a 98.3% interval:

    reasoning         reasoning on minus off, averaged within each model and then over the models
                      that have both settings
    commercial_open   difference in mean kappa (the registered secondary analysis). The registered
                      primary analysis is a mixed-effects logistic regression; this script writes
                      its data to registered_h2.csv for registered_mixed_model.R
    best_vs_baseline  best configuration minus best baseline in AUROC and in average precision for
                      citations that are not fully substantiated. A configuration's score is its
                      three-level verdict. Both sides are selected again in every resample

Each comparison uses the 103 settled pairs, then all 117 pairs with the adjudicated verdicts.
Writes analysis/build/registered.json.
"""
import collections
import csv
import json

import numpy as np

from common import (BUILD, DEFAULT_REASONING, FULLY, PARTIALLY, ROOT, UNSUBSTANTIATED, eh,
                    group_by_claim, load_configurations, load_design, load_verdicts, read_csv,
                    stratified_resamples)
from contrasts import plan

N_RESAMPLES = 10_000
N_COMPARISONS = 3
SUBSTANTIATED = "Substantiated"
BASELINES = ("nli", "rerank", "lexical")
CONCERN = {FULLY: 0, PARTIALLY: 1, UNSUBSTANTIATED: 2}
LABEL_SETS = {"settled_103": ROOT / "study/gold_labels.csv",
              "adjudicated_117": BUILD / "gold_adjudicated.csv"}


def resample_weights(keys, design):
    """Weights of the observed sample (first row) and of every bootstrap resample."""
    column = {k: i for i, k in enumerate(keys)}
    counts = np.zeros((N_RESAMPLES + 1, len(keys)))
    counts[0] = 1
    clusters = group_by_claim(keys, {k: design[k]["cluster"] for k in keys})
    for row, sample in enumerate(stratified_resamples(clusters, N_RESAMPLES), start=1):
        for key in sample:
            counts[row, column[key]] += 1
    return counts * np.array([design[k]["w"] for k in keys])


def kappa_by_resample(weights, gold, verdict, answered):
    """Weighted two-level kappa in every resample."""
    w = weights * answered
    total = w.sum(1)
    observed = w @ (gold == verdict) / total
    p_gold, p_verdict = w @ gold / total, w @ verdict / total
    expected = p_gold * p_verdict + (1 - p_gold) * (1 - p_verdict)
    return (observed - expected) / (1 - expected)


def auroc_by_resample(weights, positive, score, answered):
    """Weighted AUROC in every resample, counting ties as one half."""
    w = weights * answered
    wins = np.sign(score[:, None] - score[None, :]) / 2 + 0.5
    w_positive, w_negative = w * positive, w * ~positive
    return ((w_positive @ wins) * w_negative).sum(1) / (w_positive.sum(1) * w_negative.sum(1))


def precision_by_resample(weights, positive, score, answered):
    """Weighted average precision in every resample, with equal scores processed together."""
    w = weights * answered
    total, previous, average = (w * positive).sum(1), 0, 0
    for cutoff in np.unique(score[answered])[::-1]:
        flagged = w * (score >= cutoff)
        true = (flagged * positive).sum(1)
        flagged = flagged.sum(1)
        precision = np.divide(true, flagged, out=np.zeros_like(true), where=flagged > 0)
        average = average + (true - previous) / total * precision
        previous = true
    return average


def summarize(values):
    """Observed value, percentile intervals and bootstrap P value of a difference."""
    observed, resampled = values[0], values[1:][~np.isnan(values[1:])]
    tail = 100 * 0.05 / N_COMPARISONS / 2
    p = 2 * min((resampled <= 0).mean(), (resampled >= 0).mean())
    return {"estimate": round(float(observed), 3),
            "ci_95": np.percentile(resampled, [2.5, 97.5]).round(3).tolist(),
            "ci_98_3": np.percentile(resampled, [tail, 100 - tail]).round(3).tolist(),
            "p": round(float(min(1, max(p, 1 / len(resampled)))), 4)}


def reasoning_contrast(kappas):
    """Mean within-model difference, reasoning on minus off, over the models with both settings."""
    contrasts = [c for c in plan(kappas) if c["kind"] != "shots"]
    has_off = {c["model"] for c in contrasts if c["kind"] != "effort"}
    by_model = collections.defaultdict(list)
    for c in contrasts:
        if c["model"] in DEFAULT_REASONING or (c["kind"] == "effort" and c["model"] in has_off):
            continue
        by_model[c["model"]].append(kappas[c["on"]] - kappas[c["off"]])
    return {"n_models": len(by_model),
            **summarize(np.mean([np.mean(d, axis=0) for d in by_model.values()], axis=0))}


def load_scores(keys):
    """Baseline scores, reversed so that a higher score means less support."""
    scores = {}
    for name in BASELINES:
        rows = {("pid", eh.manuscript_key(r["manuscript"]), r["pair_id"]): r["score"]
                for r in read_csv(BUILD / f"baselines/baseline__{name}.csv")}
        scores[name] = np.array([-float(rows[k]) if rows.get(k) else np.nan for k in keys])
    return scores


def analyze(gold_path, design, write_pairs):
    labels = load_verdicts(gold_path, "lancet2strict")
    keys = sorted(labels)
    gold = np.array([labels[k] == SUBSTANTIATED for k in keys])
    weights = resample_weights(keys, design)
    two_level = load_configurations("lancet2strict")
    three_level = load_configurations("lancet3")

    kappas, ranking = {}, {"auroc": {}, "average_precision": {}}
    measures = {"auroc": auroc_by_resample, "average_precision": precision_by_resample}
    for name, verdicts in two_level.items():
        answered = np.array([k in verdicts for k in keys])
        verdict = np.array([verdicts.get(k) == SUBSTANTIATED for k in keys])
        kappas[name] = kappa_by_resample(weights, gold, verdict, answered)
        score = np.array([CONCERN.get(three_level[name].get(k), 0) for k in keys])
        for measure, function in measures.items():
            ranking[measure][name] = function(weights, ~gold, score, answered)

    tiers = {tier: np.mean([v for n, v in kappas.items() if n.startswith(tier)], axis=0)
             for tier in ("frontier", "local")}
    result = {"n_pairs": len(keys), "reasoning": reasoning_contrast(kappas),
              "commercial_open": summarize(tiers["frontier"] - tiers["local"])}
    for measure, function in measures.items():
        baseline = {name: function(weights, ~gold, np.nan_to_num(score), ~np.isnan(score))
                    for name, score in load_scores(keys).items()}
        models = np.array(list(ranking[measure].values()))
        best = np.max(list(baseline.values()), axis=0)
        result[f"best_vs_baseline_{measure}"] = {
            "best_configuration": round(float(models[:, 0].max()), 3),
            "median_configuration": round(float(np.median(models[:, 0])), 3),
            "baselines": {name: round(float(v[0]), 3) for name, v in baseline.items()},
            **summarize(models.max(0) - best),
            "median_minus_baseline": summarize(np.median(models, axis=0) - best)}

    if write_pairs:
        with open(BUILD / "registered_h2.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["correct", "commercial", "model", "claim", "weight"])
            for name, verdicts in two_level.items():
                tier, _, model, *_ = name.split("__")
                writer.writerows([int(verdicts[k] == labels[k]), int(tier == "frontier"), model,
                                  "/".join(design[k]["cluster"]), design[k]["w"]]
                                 for k in keys if k in verdicts)
    return result


def main():
    design = load_design().rows
    results = {name: analyze(path, design, write_pairs=name == "settled_103")
               for name, path in LABEL_SETS.items()}
    text = json.dumps(results, indent=1)
    (BUILD / "registered.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

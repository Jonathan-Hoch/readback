"""Score every configuration against each expert separately on the 40 shared pairs.

    python analysis/code/model_vs_expert.py [--map strict|lenient|three]

Exploratory: defined after the ratings were returned. Kappa is unweighted and uses the shared pairs
a configuration answered. The bootstrap resamples claims once per replicate and recomputes every
configuration on that sample, so the intervals for the median and the mean across configurations
reflect the shared pairs. Writes analysis/build/model_vs_expert_<map>.csv and a _summary.json.
"""
import argparse
import collections
import csv
import json
import random
import statistics
import sys

from common import (BUILD, N_BOOT, SCHEMES, SEED, is_number, kappa, load_expert_pairs,
                    percentile_ci, read_csv)


def load_configurations(scheme, keys):
    """Verdicts of every first-run configuration on the shared pairs."""
    configurations = {}
    for path in sorted((BUILD / "cells").glob("*__run1__*.csv")):
        verdicts = {(r["manuscript"], r["pair_id"]): r["verdict"] for r in read_csv(path)}
        configurations[path.stem] = {k: scheme[v] for k, v in verdicts.items()
                                     if k in keys and v in scheme}
    return configurations


def summarize(kappas):
    """Median kappa with each expert, and the mean within-configuration difference."""
    defined = [(a, b) for a, b in kappas.values() if is_number(a) and is_number(b)]
    return (statistics.median(a for a, _ in kappas.values() if is_number(a)),
            statistics.median(b for _, b in kappas.values() if is_number(b)),
            statistics.mean(a - b for a, b in defined))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", default="strict", choices=list(SCHEMES))
    args = ap.parse_args()
    scheme = SCHEMES[args.map]

    pairs = load_expert_pairs()
    keys = [(a["manuscript"], a["pair_id"]) for a, _ in pairs]
    expert1 = {k: scheme[a["verdict"]] for k, (a, _) in zip(keys, pairs)}
    expert2 = {k: scheme[b["verdict"]] for k, (_, b) in zip(keys, pairs)}
    expert_kappa = kappa([expert1[k] for k in keys], [expert2[k] for k in keys])
    configurations = load_configurations(scheme, set(keys))

    def score(sample):
        kappas = {}
        for name, verdicts in configurations.items():
            answered = [k for k in sample if k in verdicts]
            model = [verdicts[k] for k in answered]
            kappas[name] = (kappa(model, [expert1[k] for k in answered]),
                            kappa(model, [expert2[k] for k in answered]))
        return kappas

    clusters = collections.defaultdict(list)
    for key, (a, _) in zip(keys, pairs):
        clusters[(a["manuscript"], a["claim_id"])].append(key)
    claims = list(clusters)
    rng = random.Random(SEED)
    replicates, pooled = collections.defaultdict(list), []
    for _ in range(N_BOOT):
        kappas = score([k for c in (rng.choice(claims) for _ in claims) for k in clusters[c]])
        for name, (a, b) in kappas.items():
            if is_number(a) and is_number(b):
                replicates[name].append((a, b, a - b))
        pooled.append(summarize(kappas))

    observed = score(keys)
    n_differ = 0
    with open(BUILD / f"model_vs_expert_{args.map}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell", "n", "k_r1", "k_r1_lo", "k_r1_hi", "k_r2", "k_r2_lo", "k_r2_hi",
                         "diff", "diff_lo", "diff_hi"])
        for name, (a, b) in observed.items():
            row = [name, len(configurations[name])]
            for value, values in zip((a, b, a - b), zip(*replicates[name])):
                low, high = percentile_ci(values)
                row += [round(value, 3), round(low, 3), round(high, 3)]
            n_differ += low > 0 or high < 0
            writer.writerow(row)

    estimates = [[round(x, 3) for x in (value, *percentile_ci(values))]
                 for value, values in zip(summarize(observed), zip(*pooled))]
    summary = {
        "expert_kappa": round(expert_kappa, 3), "n_pairs": len(keys), "n_claims": len(claims),
        "median_r1": estimates[0], "median_r2": estimates[1], "mean_diff": estimates[2],
        "n_diff_excl0": n_differ, "n_cells": len(observed),
        "n_ge_expert_r1": sum(a >= expert_kappa for a, _ in observed.values()),
        "n_ge_expert_r2": sum(b >= expert_kappa for _, b in observed.values()),
    }
    text = json.dumps(summary, indent=1)
    (BUILD / f"model_vs_expert_{args.map}_summary.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

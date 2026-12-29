"""Shared data loading and statistics for the analysis scripts.

Pairs are keyed the way eval_harness keys them, so labels, weights and model verdicts always align.
"""
import collections
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "analysis" / "build"
sys.path.insert(0, str(ROOT))

import eval_harness as eh  # noqa: E402

SEED = 20260801
N_BOOT = 2000

LEVELS = ["Fully substantiated", "Partially substantiated", "Unsubstantiated"]
FULLY, PARTIALLY, UNSUBSTANTIATED = LEVELS

# Verdict schemes. "strict" is the preregistered primary scheme: only a fully substantiated
# citation counts as substantiated.
SCHEMES = {
    "strict": {FULLY: "S", PARTIALLY: "U", UNSUBSTANTIATED: "U"},
    "lenient": {FULLY: "S", PARTIALLY: "S", UNSUBSTANTIATED: "U"},
    "three": {level: level for level in LEVELS},
}

# A "nothink" run used the lowest reasoning setting the model accepts. LOWEST_REASONING models have
# no off setting. DEFAULT_REASONING models ran at the vendor default in both runs, so their two runs
# do not contrast reasoning.
LOWEST_REASONING = ("claude-fable-5-2", "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen",
                    "gpt-6.3-astra", "gpt-6.2-sol")
DEFAULT_REASONING = ("claude-opus-5-5", "claude-sonnet-5-5")
RATER_KEYS = ("rater1", "rater2")


def read_csv(path):
    """Rows of a CSV file as dictionaries."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def is_number(x):
    """False for NaN and None."""
    return x is not None and x == x


def kappa(a, b):
    """Unweighted Cohen's kappa between two equal-length label sequences (NaN if undefined)."""
    n = len(a)
    if not n:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = collections.Counter(a), collections.Counter(b)
    expected = sum(count_a[k] * count_b[k] for k in set(count_a) | set(count_b)) / n / n
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def percentile_ci(values, min_values=20):
    """95% percentile interval of bootstrap replicates, ignoring undefined ones."""
    v = sorted(x for x in values if is_number(x))
    if len(v) < min_values:
        return float("nan"), float("nan")
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def bootstrap_p(values):
    """Two-sided bootstrap P value for a difference of zero."""
    v = [x for x in values if is_number(x)]
    if not v:
        return float("nan")
    p = 2 * min(sum(x <= 0 for x in v), sum(x >= 0 for x in v)) / len(v)
    return min(1.0, max(p, 1 / len(v)))  # a bootstrap cannot show a P value below 1 / replicates


def group_by_claim(keys, claim_of):
    """Map each claim to its pairs, so a bootstrap can resample claims instead of pairs."""
    clusters = collections.defaultdict(list)
    for key in keys:
        clusters[claim_of[key]].append(key)
    return clusters


def stratified_resamples(clusters, n_boot=N_BOOT, seed=SEED):
    """Yield bootstrap samples of pairs, drawing claims within the sampling strata."""
    names = sorted(clusters)
    rng = random.Random(seed)
    for _ in range(n_boot):
        yield [key for name in eh.stratified_draw(names, rng) for key in clusters[name]]


def load_design():
    """Sampling weight, claim, stratum and manuscript of every sampled pair."""
    return eh.Design(ROOT / "study/sample_manifest.csv", True)


def load_verdicts(path, scheme):
    """Verdicts in one label file under an eval_harness scheme, keyed by pair."""
    rows = eh.load(Path(path), eh.TAXONOMY_MAPS[scheme], None, True)
    return {key: row["verdict"] for key, row in rows.items()}


def load_configurations(scheme):
    """Verdicts of every model configuration (first run only), keyed by configuration name."""
    return {path.stem: load_verdicts(path, scheme)
            for path in sorted((BUILD / "cells").glob("*__run1__*.csv"))}


def load_expert_pairs():
    """The pairs both experts rated, as (Rater 1 row, Rater 2 row)."""
    by_pair = collections.defaultdict(dict)
    for row in read_csv(ROOT / "study/gold_expert.csv"):
        by_pair[(row["manuscript"], row["pair_id"])][row["rater_key"]] = row
    first, second = RATER_KEYS
    return [(d[first], d[second]) for d in by_pair.values() if len(d) == 2]


def bootstrap_expert_pairs(pairs, statistic, n_boot=N_BOOT, seed=SEED):
    """Bootstrap a statistic of the shared pairs over claims.

    Returns (low, high, number of defined replicates, number of claims).
    """
    clusters = collections.defaultdict(list)
    for pair in pairs:
        clusters[(pair[0]["manuscript"], pair[0]["claim_id"])].append(pair)
    names = list(clusters)
    rng = random.Random(seed)
    replicates = []
    for _ in range(n_boot):
        sample = [p for name in (rng.choice(names) for _ in names) for p in clusters[name]]
        replicates.append(statistic(sample))
    defined = [x for x in replicates if is_number(x)]
    return (*percentile_ci(defined), len(defined), len(names))

"""Simulated precision of kappa and of rare-class recall and precision, by number of rated pairs.

    python analysis/code/power_analysis.py

For given prevalences p and Cohen's kappa k, the joint label table

    P = k * diag(p) + (1 - k) * outer(p, p)

has exactly those marginals and that kappa. Each simulation draws N pairs from P and recomputes
kappa and the recall and precision of the unsubstantiated class. The half-width reported is 1.96
standard deviations of the simulated estimates. Uses no study data.
"""
import sys

import numpy as np

SEED = 20260713
N_SIMULATIONS = 5000
CLASSES = ["fully", "partially", "unsubstantiated"]
PREVALENCES = {
    "natural": np.array([0.68, 0.20, 0.12]),
    "enriched": np.array([0.45, 0.25, 0.30]),
}
KAPPAS = {"expert with expert": 0.65, "expert with model": 0.45}
SAMPLE_SIZES = [50, 75, 100, 150]


def joint(p, kappa):
    """Joint label table with marginals p and the given Cohen's kappa."""
    p = np.asarray(p, float)
    return kappa * np.diag(p) + (1 - kappa) * np.outer(p, p)


def cohen_kappa(counts):
    """Cohen's kappa of a square table of counts or proportions."""
    n = counts.sum()
    observed = np.trace(counts) / n
    expected = (counts.sum(1) / n * counts.sum(0) / n).sum()
    return (observed - expected) / (1 - expected) if expected < 1 else np.nan


def simulate(p, kappa, n, rng):
    """Simulated kappa, recall, precision and count of the unsubstantiated class.

    Rows are treated as the reference and columns as the classifier.
    """
    tables = rng.multinomial(n, joint(p, kappa).flatten(), size=N_SIMULATIONS).reshape(-1, 3, 3)
    rare = CLASSES.index("unsubstantiated")
    hits = tables[:, rare, rare]
    reference, predicted = tables[:, rare, :].sum(1), tables[:, :, rare].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(reference > 0, hits / reference, np.nan)
        precision = np.where(predicted > 0, hits / predicted, np.nan)
    return np.array([cohen_kappa(t) for t in tables]), recall, precision, reference


def mean_and_half_width(x):
    """Mean and 1.96 SD of the defined values."""
    x = x[~np.isnan(x)]
    return f"{x.mean():.2f} +/- {1.96 * x.std():.2f}"


def main():
    rng = np.random.default_rng(SEED)
    print(f"{N_SIMULATIONS} simulated samples per row; +/- is the 95% half-width")
    for scenario, p in PREVALENCES.items():
        shares = ", ".join(f"{name} {share:.0%}" for name, share in zip(CLASSES, p))
        for comparison, kappa in KAPPAS.items():
            print(f"\n{scenario} prevalence ({shares}); {comparison}, kappa {kappa}")
            print(f"{'N':>4} {'unsubstantiated':>16} {'kappa':>15} {'recall':>15} {'precision':>15}")
            for n in SAMPLE_SIZES:
                kappas, recall, precision, count = simulate(p, kappa, n, rng)
                print(f"{n:>4} {count.mean():>16.1f} {mean_and_half_width(kappas):>15} "
                      f"{mean_and_half_width(recall):>15} {mean_and_half_width(precision):>15}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

"""Tests of the statistics against hand calculations, reference libraries and simulated data.

Each function in eval_harness.py and analysis/code/ is compared with a hand-worked example, with
scikit-learn or statsmodels where they implement the same statistic, or with simulated data whose
answer is known.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss
from statsmodels.stats.multitest import multipletests

import eval_harness as eh

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "analysis" / "code"
sys.path.insert(0, str(CODE))
import common  # noqa: E402
import expert_scale  # noqa: E402
import power_analysis  # noqa: E402
import sensitivity_analyses  # noqa: E402

L3 = ["F", "P", "U"]


def random_pairs(seed, n=120, labels=L3, agree=0.6):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        g = rng.choice(labels)
        out.append((g, g if rng.random() < agree else rng.choice(labels)))
    return out


def random_weights(seed, n):
    rng = random.Random(seed + 1000)
    return [rng.choice([1.0, 4.78, 8.32]) * rng.uniform(0.5, 1.5) for _ in range(n)]


# Cohen's kappa

def test_kappa_hand_worked_two_by_two():
    # Both S 8, gold S and predicted U 2, gold U and predicted S 3, both U 7: po = 15/20 = 0.75.
    # Gold S is 10/20 and predicted S 11/20, so pe = 0.5*0.55 + 0.5*0.45 = 0.5 and kappa = 0.5.
    pairs = [("S", "S")] * 8 + [("S", "U")] * 2 + [("U", "S")] * 3 + [("U", "U")] * 7
    assert eh.cohen_kappa(pairs) == pytest.approx(0.5)
    assert common.kappa([g for g, _ in pairs], [p for _, p in pairs]) == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(10))
def test_kappa_matches_sklearn(seed):
    pairs = random_pairs(seed)
    g, p = zip(*pairs)
    assert eh.cohen_kappa(pairs) == pytest.approx(cohen_kappa_score(g, p), abs=1e-12)
    assert common.kappa(list(g), list(p)) == pytest.approx(cohen_kappa_score(g, p), abs=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_weighted_kappa_matches_sklearn_sample_weight(seed):
    pairs = random_pairs(seed)
    w = random_weights(seed, len(pairs))
    g, p = zip(*pairs)
    assert eh.cohen_kappa(pairs, w) == pytest.approx(
        cohen_kappa_score(g, p, sample_weight=w), abs=1e-12)


def test_integer_weights_equal_duplicated_rows():
    pairs = random_pairs(3, n=40)
    w = [random.Random(i).randint(1, 4) for i in range(40)]
    dup = [pr for pr, k in zip(pairs, w) for _ in range(k)]
    assert eh.cohen_kappa(pairs, w) == pytest.approx(eh.cohen_kappa(dup), abs=1e-12)


def test_power_analysis_kappa_and_its_simulated_tables():
    counts = np.array([[8, 2], [3, 7]])
    assert power_analysis.cohen_kappa(counts) == pytest.approx(0.5)
    # joint() builds a table with exact marginals and exact kappa; check both.
    for kap in (0.2, 0.36, 0.6):
        m = power_analysis.joint([0.55, 0.35, 0.10], kap)
        assert m.sum(1) == pytest.approx([0.55, 0.35, 0.10])
        assert power_analysis.cohen_kappa(m) == pytest.approx(kap)


# The experts' agreement statistics

@pytest.mark.parametrize("seed", range(10))
def test_linear_weighted_kappa_matches_sklearn(seed):
    rng = random.Random(seed)
    a = [rng.randrange(3) for _ in range(40)]
    b = [x if rng.random() < 0.5 else rng.randrange(3) for x in a]
    assert expert_scale.wkappa(a, b) == pytest.approx(cohen_kappa_score(a, b, weights="linear"), abs=1e-12)


def test_pabak_hand_worked():
    pabak = sensitivity_analyses.pabak
    # Two levels, 30 of 40 agree: po = 0.75, PABAK = 2*0.75 - 1 = 0.5.
    a = ["S"] * 30 + ["S"] * 10
    b = ["S"] * 30 + ["U"] * 10
    assert pabak(a, b, 2) == pytest.approx(0.5)
    # Three levels, 20 of 40 agree: po = 0.5, PABAK = (3*0.5 - 1)/2 = 0.25.
    assert pabak(["F"] * 40, ["F"] * 20 + ["P"] * 20, 3) == pytest.approx(0.25)


def test_fleiss_matches_statsmodels():
    rng = random.Random(7)
    items = []
    for _ in range(60):
        base = rng.choice(L3)
        items.append([base if rng.random() < 0.6 else rng.choice(L3) for _ in range(4)])
    table = np.array([[it.count(c) for c in L3] for it in items])
    assert eh.fleiss_kappa(items) == pytest.approx(sm_fleiss(table), abs=1e-12)


# F1, AUROC, average precision

@pytest.mark.parametrize("seed", range(10))
def test_macro_f1_matches_sklearn(seed):
    pairs = random_pairs(seed)
    w = random_weights(seed, len(pairs))
    g, p = zip(*pairs)
    for wt in (None, w):
        ours = eh.macro_f1_of(eh.prf1(pairs, wt))
        ref = f1_score(g, p, average="macro", sample_weight=wt,
                       labels=sorted(set(g) | set(p)), zero_division=0)
        assert ours == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_auroc_and_average_precision_match_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.random(120) < 0.2
    s = np.round(rng.normal(y * 0.8, 1.0), 1)        # rounding forces tied scores
    w = rng.uniform(0.5, 8.0, 120)
    items = list(zip(s.tolist(), y.tolist()))
    assert eh.roc_auc(items, w.tolist()) == pytest.approx(
        roc_auc_score(y, s, sample_weight=w), abs=1e-12)
    assert eh.average_precision(items, w.tolist()) == pytest.approx(
        average_precision_score(y, s, sample_weight=w), abs=1e-12)


# Holm

@pytest.mark.parametrize("seed", range(10))
def test_holm_matches_statsmodels(seed):
    p = np.random.default_rng(seed).uniform(0, 0.3, 5).tolist()
    assert eh.holm(p) == pytest.approx(multipletests(p, method="holm")[1].tolist(), abs=1e-12)


def test_holm_reproduces_the_reported_adjusted_values():
    # Raw P for H3 baseline, H2 tier, and the three H1 reasoning controls (Methods S6).
    raw = [0.001, 0.039, 0.094, 0.76, 0.85]
    adj = eh.holm(raw)
    assert [round(x, 3) for x in adj[:2]] == [0.005, 0.156]   # reported 0.005 and 0.16
    assert round(adj[2], 2) == 0.28
    assert adj[3] == adj[4] == 1.0


# The bootstraps

def _clustered(seed, n_clusters=60, p_agree=0.7):
    rng = random.Random(seed)
    pairs, clusters = [], []
    for c in range(n_clusters):
        for _ in range(rng.randint(1, 3)):
            pairs.append(("S", "S") if rng.random() < p_agree else ("S", "U"))
            clusters.append(("m", str(c)))
    return pairs, clusters


def test_cluster_bootstrap_is_reproducible_by_seed():
    pairs, clusters = _clustered(1)
    w = [1.0] * len(pairs)
    a = eh.cluster_bootstrap(eh.weighted_accuracy, pairs, w, clusters, 500, 20260801)
    b = eh.cluster_bootstrap(eh.weighted_accuracy, pairs, w, clusters, 500, 20260801)
    c = eh.cluster_bootstrap(eh.weighted_accuracy, pairs, w, clusters, 500, 1)
    assert a == b and a != c


def test_stratified_draw_keeps_counts_and_never_resamples_the_census(monkeypatch):
    strata = {**{("d", str(i)): "depth" for i in range(5)},
              **{("a", str(i)): "A" for i in range(4)},
              **{("b", str(i)): "B-T1" for i in range(3)}}
    monkeypatch.setattr(eh, "STRATUM_OF", strata)
    names = list(strata)
    rng = random.Random(0)
    for _ in range(200):
        draw = eh.stratified_draw(names, rng)
        assert (sorted(n for n in draw if strata[n] == "depth")
                == sorted(n for n in names if strata[n] == "depth"))
        assert sum(strata[n] == "A" for n in draw) == 4
        assert sum(strata[n] == "B-T1" for n in draw) == 3


def test_cluster_bootstrap_covers_a_known_value_about_95_percent(monkeypatch):
    # Simulated clustered agreement with known pair-level rate 0.7; the percentile interval
    # should contain it in roughly 95% of samples.
    monkeypatch.setattr(eh, "STRATUM_OF", {})
    hits, sims = 0, 300
    for s in range(sims):
        pairs, clusters = _clustered(s)
        lo, hi = eh.cluster_bootstrap(
            eh.weighted_accuracy, pairs, [1.0] * len(pairs), clusters, 400, s)
        hits += lo <= 0.7 <= hi
    assert 0.90 <= hits / sims <= 0.985


def test_expert_bootstrap_resamples_claims_without_strata():
    # bootstrap_expert_pairs draws whole claims from one pool: every replicate holds the same
    # number of claims, and the same seed gives the same interval.
    pairs = []
    for c in range(29):
        for _ in range(1 + c % 2):
            v = "F" if c % 3 else "P"
            pairs.append(({"manuscript": "m", "claim_id": str(c), "verdict": v},
                          {"verdict": v if c % 4 else "U"}))
    stat = lambda ps: common.kappa([a["verdict"] for a, _ in ps], [b["verdict"] for _, b in ps])
    r1 = common.bootstrap_expert_pairs(pairs, stat, n_boot=500, seed=20260801)
    r2 = common.bootstrap_expert_pairs(pairs, stat, n_boot=500, seed=20260801)
    assert r1 == r2 and r1[3] == 29

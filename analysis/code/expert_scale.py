"""How each expert used the three-level scale, and how that relates to their agreement.

    python analysis/code/expert_scale.py

Reports each expert's verdict counts (all pairs they rated, and the 40 shared pairs), the 3 x 3
table on the shared pairs, observed agreement and kappa on the two-level and three-level schemes,
and linearly weighted kappa, in which an adjacent disagreement costs half as much as an opposite
one. Unweighted, with intervals that resample claims. Writes analysis/build/expert_scale.json.
"""
import collections
import json

from common import (BUILD, LEVELS, RATER_KEYS, ROOT, SCHEMES, bootstrap_expert_pairs, kappa,
                    load_expert_pairs, read_csv)


def wkappa(a, b, k=3):
    """Linearly weighted kappa on ordinal codes 0 to k - 1."""
    n = len(a)
    if not n:
        return float("nan")

    def weight(i, j):
        return 1 - abs(i - j) / (k - 1)

    observed = sum(weight(x, y) for x, y in zip(a, b)) / n
    count_a, count_b = collections.Counter(a), collections.Counter(b)
    expected = sum(weight(i, j) * count_a[i] * count_b[j]
                   for i in range(k) for j in range(k)) / n ** 2
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def agreement(pairs):
    """Observed agreement and kappa on the shared pairs, by scheme."""
    a = [first["verdict"] for first, _ in pairs]
    b = [second["verdict"] for _, second in pairs]
    strict = SCHEMES["strict"]
    a2, b2 = [strict[v] for v in a], [strict[v] for v in b]
    return {"obs2": sum(x == y for x, y in zip(a2, b2)) / len(a2),
            "k2": kappa(a2, b2),
            "obs3": sum(x == y for x, y in zip(a, b)) / len(a),
            "k3": kappa(a, b),
            "wk3": wkappa([LEVELS.index(v) for v in a], [LEVELS.index(v) for v in b])}


def count_levels(verdicts):
    counts = collections.Counter(verdicts)
    return {level: counts[level] for level in LEVELS}


def main():
    pairs = load_expert_pairs()
    ratings = read_csv(ROOT / "study/gold_expert.csv")
    cells = collections.Counter((a["verdict"], b["verdict"]) for a, b in pairs)
    results = {
        "n_shared": len(pairs),
        "dist_all": {f"rater{i}": count_levels(r["verdict"] for r in ratings
                                               if r["rater_key"] == key)
                     for i, key in enumerate(RATER_KEYS, 1)},
        "dist_shared": {f"rater{i}": count_levels(pair[i - 1]["verdict"] for pair in pairs)
                        for i in (1, 2)},
        "matrix_rows_rater1_cols_rater2": [[cells[row, col] for col in LEVELS] for row in LEVELS],
        "labels": LEVELS,
    }
    for name, value in agreement(pairs).items():
        low, high, *_ = bootstrap_expert_pairs(pairs, lambda s, name=name: agreement(s)[name])
        results[name] = [round(value, 3), round(low, 3), round(high, 3)]
    text = json.dumps(results, indent=1)
    (BUILD / "expert_scale.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

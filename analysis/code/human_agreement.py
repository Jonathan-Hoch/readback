"""Agreement between the two experts on the 40 pairs both rated.

    python analysis/code/human_agreement.py

Agreement is measured before any discussion and is unweighted, because the shared pairs are a
stratified subsample. Confidence intervals resample claims. The script also reports:

    split    the experts' kappa on claims citing one reference and on claims citing several
    range    a secondary analysis in which each rating becomes a set of acceptable verdicts: a
             rating with confidence 3 or less also accepts the adjacent verdicts, and a verdict the
             expert entered before amending it stays in the set. Two ratings agree when their sets
             overlap; chance overlap comes from re-pairing the two experts' sets at random.

Writes analysis/build/human_agreement.json.
"""
import collections
import json
import random
import sys

from common import (BUILD, LEVELS, ROOT, SCHEMES, bootstrap_expert_pairs, kappa, load_expert_pairs,
                    read_csv)

LOW_CONFIDENCE = 3
N_PERMUTATIONS = 5000


def scheme_kappa(pairs, scheme):
    """The experts' kappa after mapping their verdicts to a scheme."""
    return kappa([scheme[a["verdict"]] for a, _ in pairs], [scheme[b["verdict"]] for _, b in pairs])


def prior_verdicts():
    """Every verdict an expert entered for an item, including those later amended."""
    entered = collections.defaultdict(set)
    for row in read_csv(ROOT / "study/prior_verdicts.csv"):
        entered[(row["rater_key"], int(row["item"]))].add(row["verdict"])
    return entered


def acceptable_verdicts(rating, entered):
    """Indices of the verdicts a rating accepts in the range analysis."""
    i = LEVELS.index(rating["verdict"])
    accepted = {i}
    if int(rating["confidence"]) <= LOW_CONFIDENCE:
        accepted |= {j for j in (i - 1, i + 1) if 0 <= j < len(LEVELS)}
    earlier = entered.get((rating["rater_key"], int(rating["item"])), ())
    return accepted | {LEVELS.index(v) for v in earlier}


def range_agreement(pairs):
    """Observed, chance and chance-corrected overlap of the experts' acceptable verdicts."""
    entered = prior_verdicts()
    first = [acceptable_verdicts(a, entered) for a, _ in pairs]
    second = [acceptable_verdicts(b, entered) for _, b in pairs]

    def overlap(xs, ys):
        return sum(bool(x & y) for x, y in zip(xs, ys))

    rng = random.Random(1)
    shuffled = second[:]
    chance = 0
    for _ in range(N_PERMUTATIONS):
        rng.shuffle(shuffled)
        chance += overlap(first, shuffled)
    chance /= N_PERMUTATIONS * len(pairs)
    observed = overlap(first, second)
    return {"overlapping_pairs": observed, "chance": round(chance, 3),
            "chance_corrected": round((observed / len(pairs) - chance) / (1 - chance), 3),
            "ratings_with_a_range": sum(len(s) > 1 for s in first + second)}


def main():
    pairs = load_expert_pairs()
    co_cited = {(r["manuscript"], r["pair_id"]): int(r["co_cited_n"])
                for r in read_csv(ROOT / "study/sample_manifest.csv")}
    results = {"n_pairs": len(pairs)}

    for name, scheme in SCHEMES.items():
        low, high, n_defined, n_claims = bootstrap_expert_pairs(
            pairs, lambda sample, scheme=scheme: scheme_kappa(sample, scheme))
        results[name] = {
            "agreed": sum(scheme[a["verdict"]] == scheme[b["verdict"]] for a, b in pairs),
            "kappa": round(scheme_kappa(pairs, scheme), 3),
            "ci": [round(low, 3), round(high, 3)],
            "defined_replicates": n_defined, "n_claims": n_claims}

    single = [p for p in pairs if co_cited[(p[0]["manuscript"], p[0]["pair_id"])] == 1]
    several = [p for p in pairs if co_cited[(p[0]["manuscript"], p[0]["pair_id"])] > 1]
    results["split"] = {
        name: {"n": len(group), "kappa": round(scheme_kappa(group, SCHEMES["strict"]), 3)}
        for name, group in (("one_reference", single), ("several_references", several))}
    results["range"] = range_agreement(pairs)

    text = json.dumps(results, indent=1)
    (BUILD / "human_agreement.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

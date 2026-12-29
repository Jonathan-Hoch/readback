"""Sensitivity and secondary analyses on the primary (strict two-level) scheme.

    python analysis/code/sensitivity_analyses.py

First-run configurations only; unanswered pairs are dropped. Weighted statistics use inverse
selection probability; intervals resample claims within the sampling strata unless noted.
Writes analysis/build/sensitivity.json with one entry per analysis:

    per_manuscript           agreement with the reference standard, by manuscript
    lomo                     median kappa with each manuscript left out
    disputed_2level          median kappa after adding the disputed pairs on which the experts agree
                             under the two-level scheme
    prevalence_bounds        share fully substantiated if all, or none, of the disputed pairs were
    phase_a                  unweighted agreement on the simple random part of the sample
    single_several           kappa on claims citing one reference minus claims citing several
    best_vs_baseline         best configuration against the best baseline, both re-selected and the
                             baseline cutoff refitted in every bootstrap sample
    held_out                 the same comparison with the configuration, baseline and cutoff chosen on
                             half of the claims and scored on the other half
    confirmatory             P values of the pre-registered tests, Holm-adjusted, and the differences
                             detectable with 80% power
    config_vs_expert         kappa of a configuration with one expert minus the other expert's kappa
                             with that expert, on the 40 shared pairs
    pabak                    prevalence- and bias-adjusted kappa on the shared pairs
"""
import collections
import json
import random
import re
import statistics

from common import (BUILD, N_BOOT, ROOT, SCHEMES, SEED, bootstrap_p, eh, group_by_claim, is_number,
                    kappa, load_configurations, load_design, load_expert_pairs, load_verdicts,
                    percentile_ci, read_csv, stratified_resamples)

SCHEME = "lancet2strict"
SUBSTANTIATED, NOT_SUBSTANTIATED = "Substantiated", "Unsubstantiated"
BASELINES = ("nli", "rerank", "lexical")
N_SPLITS = 1000


def median(values):
    """Median of the defined values."""
    defined = [x for x in values if is_number(x)]
    return statistics.median(defined) if defined else float("nan")


def rounded_ci(values):
    return tuple(round(x, 3) for x in percentile_ci(values))


def pabak(a, b, k):
    """Prevalence- and bias-adjusted kappa for k categories."""
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    return (k * observed - 1) / (k - 1)


class Study:
    """Reference labels, model verdicts and the sampling design, keyed by pair."""

    def __init__(self):
        rows = load_design().rows
        self.weight = {k: r["w"] for k, r in rows.items()}
        self.manuscript = {k: r["manuscript"] for k, r in rows.items()}
        self.claim = {k: r["cluster"] for k, r in rows.items()}
        self.stratum = {k: r["stratum"] for k, r in rows.items()}
        self.key_of = {(self.manuscript[k], k[-1]): k for k in rows}
        self.co_cited = {self.key_of[r["manuscript"], r["pair_id"]]: int(r["co_cited_n"])
                         for r in read_csv(ROOT / "study/sample_manifest.csv")}
        self.gold = load_verdicts(ROOT / "study/gold_labels.csv", SCHEME)
        self.models = load_configurations(SCHEME)
        self.settled = sorted(self.gold)

    def kappa(self, keys, model, gold=None, weighted=True):
        gold = self.gold if gold is None else gold
        verdicts = self.models[model]
        keys = [k for k in keys if k in verdicts and k in gold]
        weights = [self.weight[k] for k in keys] if weighted else None
        return eh.cohen_kappa([(gold[k], verdicts[k]) for k in keys], weights)

    def accuracy(self, keys, model):
        verdicts = self.models[model]
        keys = [k for k in keys if k in verdicts and k in self.gold]
        if not keys:
            return float("nan")
        return sum(self.gold[k] == verdicts[k] for k in keys) / len(keys)

    def median_kappa(self, keys, **options):
        return median([self.kappa(keys, m, **options) for m in self.models])

    def n_claims(self, keys):
        return len({self.claim[k] for k in keys})

    def resamples(self, keys):
        return stratified_resamples(group_by_claim(keys, self.claim))


def per_manuscript(s):
    out = {}
    for manuscript in sorted({s.manuscript[k] for k in s.settled}):
        keys = [k for k in s.settled if s.manuscript[k] == manuscript]
        accuracy = [s.accuracy(keys, m) for m in s.models]
        out[manuscript] = {
            "n": len(keys), "claims": s.n_claims(keys), "median_acc": round(median(accuracy), 3),
            "min": round(min(accuracy), 3), "max": round(max(accuracy), 3),
            "median_kappa_unw": round(s.median_kappa(keys, weighted=False), 3)}
    return out


def leave_one_manuscript_out(s):
    return {manuscript: round(s.median_kappa([k for k in s.settled
                                              if s.manuscript[k] != manuscript]), 3)
            for manuscript in sorted({s.manuscript[k] for k in s.settled})}


def disputed_two_level(s, expert_pairs):
    scheme = eh.TAXONOMY_MAPS[SCHEME]
    added = {}
    for a, b in expert_pairs:
        if a["verdict"] != b["verdict"] and scheme[a["verdict"]] == scheme[b["verdict"]]:
            added[s.key_of[a["manuscript"], a["pair_id"]]] = scheme[a["verdict"]]
    extended = {**s.gold, **added}
    before = [s.kappa(s.settled, m) for m in s.models]
    after = [s.kappa(sorted(extended), m, gold=extended) for m in s.models]
    return {"n_added": len(added), "labels": collections.Counter(added.values()),
            "median_kappa_103": round(median(before), 3),
            "median_kappa_with": round(median(after), 3),
            "max_kappa_103": round(max(before), 3), "max_kappa_with": round(max(after), 3)}


def prevalence_bounds(s):
    disputed = [k for k in s.weight if k not in s.gold]

    def share_substantiated(labels):
        keys = sorted(labels)
        return round(sum(s.weight[k] * (labels[k] == SUBSTANTIATED) for k in keys)
                     / sum(s.weight[k] for k in keys), 3)

    return {"settled": share_substantiated(s.gold), "n_disputed": len(disputed),
            "all_disputed_F": share_substantiated(
                {**s.gold, **dict.fromkeys(disputed, SUBSTANTIATED)}),
            "no_disputed_F": share_substantiated(
                {**s.gold, **dict.fromkeys(disputed, NOT_SUBSTANTIATED)})}


def phase_a(s):
    keys = [k for k in s.settled if s.stratum[k] == "A"]
    return {"n_pairs": len(keys), "claims": s.n_claims(keys),
            "median_acc": round(median([s.accuracy(keys, m) for m in s.models]), 3),
            "median_kappa_unw": round(s.median_kappa(keys, weighted=False), 3),
            "fully_share_unw": round(sum(s.gold[k] == SUBSTANTIATED for k in keys) / len(keys), 3)}


def single_versus_several(s):
    single = {k for k in s.settled if s.co_cited[k] == 1}
    several = [k for k in s.settled if k not in single]

    def median_gap(keys):
        one = [k for k in keys if k in single]
        many = [k for k in keys if k not in single]
        return median([s.kappa(one, m) - s.kappa(many, m) for m in s.models])

    return {"n_single": len(single), "claims_single": s.n_claims(single),
            "n_several": len(several), "claims_several": s.n_claims(several),
            "median_gap": round(median_gap(s.settled), 3),
            "ci": rounded_ci([median_gap(sample) for sample in s.resamples(s.settled)]),
            "single_from_depth": sum(s.stratum[k] == "depth" for k in single)}


def load_baseline_scores(s):
    scores = {}
    for name in BASELINES:
        scores[name] = {}
        for r in read_csv(BUILD / f"baselines/baseline__{name}.csv"):
            key = ("pid", eh.manuscript_key(r["manuscript"]), r["pair_id"])
            if key in s.weight and r["score"]:
                scores[name][key] = float(r["score"])
    return scores


def best_versus_baseline(s):
    baselines = load_baseline_scores(s)

    def macro_f1(keys, predict):
        return eh.macro_f1_of(eh.prf1([(s.gold[k], predict(k)) for k in keys],
                                      [s.weight[k] for k in keys]))

    def baseline_f1(keys, scores):
        keys = [k for k in keys if k in scores]
        return max(macro_f1(keys, lambda k: SUBSTANTIATED if scores[k] >= cutoff
                            else NOT_SUBSTANTIATED)
                   for cutoff in sorted({scores[k] for k in keys}))

    def advantage(keys):
        """Macro-F1 of the best and of the median configuration, minus the best baseline's."""
        model_f1 = [macro_f1([k for k in keys if k in v], v.get) for v in s.models.values()]
        baseline = max(baseline_f1(keys, scores) for scores in baselines.values())
        return max(model_f1) - baseline, median(model_f1) - baseline

    best, middle = advantage(s.settled)
    best_reps, middle_reps = zip(*(advantage(sample) for sample in s.resamples(s.settled)))
    return {"best_minus_baseline": round(best, 3), "ci": rounded_ci(best_reps),
            "median_minus_baseline": round(middle, 3), "ci_median": rounded_ci(middle_reps),
            "p_best": round(bootstrap_p(best_reps), 4),
            "p_median": round(bootstrap_p(middle_reps), 4)}


def held_out_comparison(s):
    """Best configuration minus best baseline, chosen on half of the claims, scored on the rest."""
    baselines = load_baseline_scores(s)
    clusters = group_by_claim(s.settled, s.claim)

    def macro_f1(keys, predict):
        return eh.macro_f1_of(eh.prf1([(s.gold[k], predict(k)) for k in keys],
                                      [s.weight[k] for k in keys]))

    def model_f1(keys, verdicts):
        return macro_f1([k for k in keys if k in verdicts], verdicts.get)

    def baseline_f1(keys, scores, cutoff):
        return macro_f1([k for k in keys if k in scores],
                        lambda k: SUBSTANTIATED if scores[k] >= cutoff else NOT_SUBSTANTIATED)

    names = sorted(clusters)
    rng = random.Random(SEED)
    differences = []
    for _ in range(N_SPLITS):
        rng.shuffle(names)
        half = len(names) // 2
        chosen = [k for name in names[:half] for k in clusters[name]]
        held_out = [k for name in names[half:] for k in clusters[name]]
        verdicts = max(s.models.values(), key=lambda v: model_f1(chosen, v))
        scores, cutoff = max(
            ((scores, cutoff) for scores in baselines.values()
             for cutoff in sorted({scores[k] for k in chosen if k in scores})),
            key=lambda pair: baseline_f1(chosen, *pair))
        differences.append(model_f1(held_out, verdicts) - baseline_f1(held_out, scores, cutoff))
    return {"mean_difference": round(statistics.mean(differences), 3),
            "range_95": rounded_ci(differences),
            "share_at_or_below_zero": round(sum(d <= 0 for d in differences) / N_SPLITS, 3)}


class SharedPairs:
    """The 40 pairs both experts rated, with two-level codes for experts and models."""

    def __init__(self, s, expert_pairs):
        strict = SCHEMES["strict"]
        self.experts = {s.key_of[a["manuscript"], a["pair_id"]]:
                        (strict[a["verdict"]], strict[b["verdict"]]) for a, b in expert_pairs}
        self.models = {m: {k: "S" if v == SUBSTANTIATED else "U" for k, v in verdicts.items()
                           if k in self.experts} for m, verdicts in s.models.items()}
        self.clusters = group_by_claim(self.experts, s.claim)

    def expert(self, keys, i):
        return [self.experts[k][i] for k in keys]

    def resamples(self):
        names = sorted(self.clusters)
        rng = random.Random(SEED)
        for _ in range(N_BOOT):
            yield [k for name in (names[rng.randrange(len(names))] for _ in names)
                   for k in self.clusters[name]]


def configuration_versus_expert(shared):
    def differences(keys):
        """For each configuration, its kappa with each expert minus the experts' own kappa."""
        between_experts = kappa(shared.expert(keys, 0), shared.expert(keys, 1))
        out = {}
        for model, verdicts in shared.models.items():
            answered = [k for k in keys if k in verdicts]
            codes = [verdicts[k] for k in answered]
            out[model] = [kappa(codes, shared.expert(answered, i)) - between_experts
                          for i in (0, 1)]
        return out

    observed = differences(sorted(shared.experts))
    replicates = collections.defaultdict(list)
    for sample in shared.resamples():
        for model, pair in differences(sample).items():
            replicates[model].append(pair)
    out = {}
    for i, label in enumerate(("r1", "r2")):
        intervals = [percentile_ci([pair[i] for pair in reps]) for reps in replicates.values()]
        out[label] = {"median_diff": round(median([d[i] for d in observed.values()]), 3),
                      "ci_excl0_above": sum(low > 0 for low, _ in intervals),
                      "ci_excl0_below": sum(high < 0 for _, high in intervals)}
    return out


def adjusted_kappa(shared):
    def between_experts(keys):
        return pabak(shared.expert(keys, 0), shared.expert(keys, 1), 2)

    def median_with(i):
        return round(median([pabak(list(v.values()), shared.expert(v, i), 2)
                             for v in shared.models.values()]), 3)

    return {"experts_2level": round(between_experts(list(shared.experts)), 3),
            "ci": rounded_ci([between_experts(sample) for sample in shared.resamples()]),
            "median_config_vs_r1": median_with(0), "median_config_vs_r2": median_with(1)}


def confirmatory_tests(best_p):
    """Holm-adjusted P values of the five pre-registered tests, and detectable differences.

    Reads the outputs of contrasts.py and tier_baseline.py. The minimum detectable difference has
    80% power at a two-sided 5% level, with the standard error taken from the bootstrap interval.
    """
    contrasts = read_csv(BUILD / "contrasts_lancet2strict.csv")
    pooled = {row["kind"]: row for row in contrasts if row["tier"] == "pooled"}
    log = (BUILD / "tier_baseline_strict.log").read_text(encoding="utf-8")
    low, high, tier_p = map(float, re.search(
        r"all models: .*\[([-\d.]+), ([-\d.]+)\], bootstrap P ([\d.]+)", log).groups())

    def detectable(low, high):
        return round((1.960 + 0.842) * (float(high) - float(low)) / (2 * 1.960), 3)

    raw = {"best_vs_baseline": best_p, "commercial_vs_open": tier_p,
           **{kind: float(pooled[kind]["p_boot"])
              for kind in ("native toggle", "effort", "prompted CoT")}}
    single = [detectable(row["lo"], row["hi"]) for row in contrasts if row["tier"] != "pooled"]
    return {
        "p": raw,
        "p_holm": dict(zip(raw, (round(p, 3) for p in eh.holm(list(raw.values()))))),
        "detectable": {**{kind: detectable(r["lo"], r["hi"]) for kind, r in pooled.items()},
                       "commercial_vs_open": detectable(low, high),
                       "single_contrast_median": round(median(single), 3),
                       "n_single": len(single)}}


def main():
    s = Study()
    expert_pairs = load_expert_pairs()
    shared = SharedPairs(s, expert_pairs)
    n_single = sum(s.co_cited[k] == 1 for k in shared.experts)
    best = best_versus_baseline(s)
    results = {
        "per_manuscript": per_manuscript(s),
        "median_kappa_full": round(s.median_kappa(s.settled), 3),
        "lomo": leave_one_manuscript_out(s),
        "disputed_2level": disputed_two_level(s, expert_pairs),
        "prevalence_bounds": prevalence_bounds(s),
        "phase_a": phase_a(s),
        "single_several": single_versus_several(s),
        "best_vs_baseline": best,
        "held_out": held_out_comparison(s),
        "confirmatory": confirmatory_tests(best["p_best"]),
        "config_vs_expert": configuration_versus_expert(shared),
        "pabak": adjusted_kappa(shared),
        "shared_single_several": [n_single, len(shared.experts) - n_single],
    }
    text = json.dumps(results, indent=1)
    (BUILD / "sensitivity.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

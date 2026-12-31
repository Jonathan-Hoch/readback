"""Build Tables 1 to 4 as CSV files.

    python analysis/code/paper_tables.py --out output

Every value is read from analysis/build/ or study/. Writes <out>/tables/Table1.csv to Table4.csv.
The _group column holds the subheading a row is printed under.
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import BUILD, LEVELS, PARTIALLY, ROOT
from figure_style import MODEL_NAMES
from results import (N_PAIRS, backend_runs, count_changed, latencies, ledger, load_results,
                     repeat_runs)

JOURNALS = {
    "Ainslie-2012": "J Appl Physiol",
    "Babcock-2024": "J Appl Physiol",
    "Bommarito-2024": "Am J Physiol Heart Circ Physiol",
    "Gando-2018": "Hypertens Res",
    "Greaney-2019": "Circ Res",
    "Miyai-2002": "Hypertens Res",
    "Yousufuddin-2023": "Am J Hypertens",
}
DRAWN_FROM_FRAME = {"Ainslie-2012", "Gando-2018", "Yousufuddin-2023"}


def fixed(x):
    """Two decimals with a true minus sign."""
    return f"{x:.2f}".replace("-", "−")


def with_ci(estimate, low, high):
    return f"{fixed(estimate)} ({fixed(low)} to {fixed(high)})"


def value_range(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low} to {high}"


def read_json(name):
    return json.loads((BUILD / name).read_text(encoding="utf-8"))


def table1():
    """Manuscripts, checkable pairs, sample and reference standard."""
    corpus = pd.read_csv(ROOT / "study/corpus_counts.csv")
    sample = pd.read_csv(ROOT / "study/sample_manifest.csv")
    gold = pd.read_csv(ROOT / "study/gold_labels.csv")
    agreement = read_json("sensitivity.json")["per_manuscript"]

    def columns(counts, sampled, labels):
        n_claims = sampled.groupby("manuscript").claim_id.nunique().sum()
        return {
            "Claims": counts.claims, "Pairs": counts.pairs,
            "Checkable pairs (%)":
                f"{counts.checkable} ({round(100 * counts.checkable / counts.pairs)})",
            "Sampled pairs (claims)": f"{len(sampled)} ({n_claims})",
            "Single-reference pairs": int((sampled.co_cited_n == 1).sum()),
            "Fully / partially / unsubstantiated":
                " / ".join(str(int((labels.verdict == level).sum())) for level in LEVELS),
            "Disputed": len(sampled) - len(labels),
        }

    rows = []
    for counts in corpus.itertuples():
        name = counts.manuscript
        observed = agreement[name]
        rows.append({
            "Manuscript": name.replace("-", " "), "Journal": JOURNALS[name],
            "Selection": "drawn" if name in DRAWN_FROM_FRAME else "investigators",
            **columns(counts, sample[sample.manuscript == name], gold[gold.manuscript == name]),
            "Agreement, median (range)":
                f"{observed['median_acc']:.2f} ({observed['min']:.2f} to {observed['max']:.2f})"})
    total = corpus[["claims", "pairs", "checkable"]].sum()
    rows.append({"Manuscript": "Total", "Journal": "", "Selection": "",
                 **columns(total, sample, gold), "Agreement, median (range)": ""})
    return pd.DataFrame(rows)


def table2(results):
    """Agreement with each expert and with the reference standard, by model.

    The expert columns are unweighted kappas on the 40 shared pairs; the reference-standard columns
    are weighted.
    """
    by_expert = pd.read_csv(BUILD / "model_vs_expert_strict.csv").set_index("cell")
    summary = read_json("model_vs_expert_strict_summary.json")
    experts = read_json("human_agreement.json")["strict"]
    report = (BUILD / "reports/baselines_lancet2strict.md").read_text(encoding="utf-8")
    tier_log = (BUILD / "tier_baseline_strict.log").read_text(encoding="utf-8")

    rater1, rater2 = "κ with Rater 1, median", "κ with Rater 2, median"
    reference = "κ with reference standard, median (range)"
    partial = "F1, partially substantiated"
    columns = ["Model", "Configurations", rater1, rater2, reference, "Best configuration",
               "κ of best configuration (95% CI)", "Macro-F1", partial, "_group"]

    results = results.assign(k_r1=results.cell.map(by_expert.k_r1),
                             k_r2=results.cell.map(by_expert.k_r2))
    rows = []
    for commercial, group in ((True, "Commercial"), (False, "Open-weight")):
        models = [rows_ for _, rows_ in results[results.commercial == commercial].groupby("model")]
        models.sort(key=lambda m: m.ipw_kappa.median(), reverse=True)
        for model in models:
            best = model.loc[model.ipw_kappa.idxmax()]
            kappas = model.ipw_kappa
            rows.append({
                "Model": best["name"], "Configurations": str(len(model)),
                rater1: fixed(model.k_r1.median()), rater2: fixed(model.k_r2.median()),
                reference: with_ci(kappas.median(), kappas.min(), kappas.max()),
                "Best configuration": best.config,
                "κ of best configuration (95% CI)":
                    with_ci(best.ipw_kappa, best.ipw_kappa_lo, best.ipw_kappa_hi),
                "Macro-F1": fixed(best.macro_f1), partial: fixed(best.f1_partial),
                "_group": group})

    q1, median, q3 = results.ipw_kappa.quantile([.25, .5, .75])
    rows.append({"Model": f"All {len(results)} configurations",
                 "Configurations": str(len(results)),
                 rater1: with_ci(*summary["median_r1"]), rater2: with_ci(*summary["median_r2"]),
                 reference: f"{fixed(median)} (IQR {fixed(q1)} to {fixed(q3)})",
                 "Macro-F1": fixed(results.macro_f1.median()),
                 partial: fixed(results.f1_partial.median()), "_group": "Summary"})

    between_experts = with_ci(experts["kappa"], *experts["ci"])
    for name, column in (("Rater 2", rater1), ("Rater 1", rater2)):
        rows.append({"Model": name, column: between_experts,
                     "_group": "Experts, scored against each other"})

    group = "Non-language-model baselines"
    majority = re.search(r"baseline__majority.csv.*?IPW \(pool estimate\):.*?"
                         r"Macro-F1 \*\*([\d.]+)\*\*", report, re.S)
    rows.append({"Model": "Majority class", reference: "0.00",
                 "Macro-F1": fixed(float(majority.group(1))), "_group": group})
    for key, name in (("nli", "Natural-language inference"), ("rerank", "Reranker score"),
                      ("lexical", "Lexical overlap")):
        auroc = re.search(rf"baseline__{key}\.csv \| \d+ \| \*\*([\d.]+)\*\* "
                          r"\| \[([\d.]+), ([\d.]+)\]", report)
        macro_f1 = re.search(rf"{key}: n \d+, best macro-F1 ([\d.]+)", tier_log)
        # The asterisk marks a cutoff fitted on the reference labels.
        rows.append({"Model": name, reference: "AUROC " + with_ci(*map(float, auroc.groups())),
                     "Macro-F1": fixed(float(macro_f1.group(1))) + "*", "_group": group})
    return pd.DataFrame(rows, columns=columns).fillna("")


def table3(results):
    """Completeness, cost and time, by model."""
    costs = ledger()
    seconds, expert_seconds = latencies()
    cost, time = f"Cost per {N_PAIRS} pairs, US$", "Median time per pair, s (IQR)"
    reasoning = "Pairs with reasoning, reasoning on"
    columns = ["Model", "Requests", "Answered", "Refused", cost, time, reasoning, "_group"]

    def median_iqr(values, decimals):
        q1, median, q3 = np.percentile(values.dropna(), [25, 50, 75])
        return f"{median:.{decimals}f} ({q1:.{decimals}f} to {q3:.{decimals}f})"

    rows = []
    for commercial in (True, False):
        models = results[results.commercial == commercial].model.unique()
        for model in sorted(models, key=MODEL_NAMES.get):
            answers = seconds[seconds.model == model]
            row = {"Model": MODEL_NAMES[model], "Requests": len(answers),
                   "Answered": int(answers.verdict.isin(LEVELS).sum()),
                   time: median_iqr(answers.latency_s, 1 if commercial else 0)}
            if commercial:
                spent = costs[costs.model == model]
                on = spent[spent.lever == "think"]
                row.update({
                    "Refused": int(spent.refused.sum()),
                    cost: f"{spent.usd.min():.2f} to {spent.usd.max():.2f}",
                    "_group": "Commercial"})
                if len(on) and on.reasoned.notna().all():
                    row[reasoning] = f"{int(on.reasoned.sum())} of {int(on.n.sum())}"
            else:
                row.update({"Refused": 0, cost: "no marginal cost",
                            "_group": "Open-weight, local workstation"})
            rows.append(row)
    rows.append({"Model": "Experts (Rater 1 and Rater 2)", "Requests": len(expert_seconds),
                 "Answered": len(expert_seconds), "Refused": 0,
                 time: median_iqr(expert_seconds, 0), "_group": "Experts"})
    return pd.DataFrame(rows, columns=columns).fillna("")


def opus_refusals():
    """Pairs Claude Opus 5.5 refused at least once, and how many of those it also answered."""
    paths = sorted((BUILD / "cells").glob("*__run1__claude-opus-5-5__*.csv"))
    runs = pd.concat([pd.read_csv(p, usecols=["manuscript", "pair_id", "verdict", "done_reason"])
                      for p in paths])
    runs["refused"] = runs.done_reason.eq("refusal")
    refused = runs.groupby(["manuscript", "pair_id"]).refused.agg(["any", "all"])
    ever = int(refused["any"].sum())
    return ever, ever - int(refused["all"].sum())


def table4():
    """Reproducibility of verdicts."""
    repeats = repeat_runs()
    cpu, gpu = (list(runs.values()) for runs in backend_runs())
    resubmitted = pd.read_csv(ROOT / "study/opus_resubmission.csv")

    def changed(pairs):
        counts = [count_changed(a, b) for a, b in pairs]
        return f"{value_range([n for n, _ in counts])} of {counts[0][1]}"

    same, different = "Verdicts unchanged", "Verdicts changed"
    group = "Repeat run, same settings (open-weight)"
    rows = [{"Comparison": name, same: f"{n} of {N_PAIRS}", "_group": group}
            for name, n in sorted(repeats, key=lambda item: (-item[1], item[0]))]
    total, compared = sum(n for _, n in repeats), N_PAIRS * len(repeats)
    rows.append({"Comparison": f"All {len(repeats)} models",
                 same: f"{total} of {compared} ({100 * total / compared:.1f}%)", "_group": group})

    group = "Compute backend, Qwen 3.6 35B, reasoning off, zero-shot"
    partial = [value_range([int((run == PARTIALLY).sum()) for run in runs]) for runs in (cpu, gpu)]
    rows += [
        {"Comparison": "CPU replicates with each other",
         different: changed(itertools.combinations(cpu, 2)), "_group": group},
        {"Comparison": "ROCm replicates with each other",
         different: changed(itertools.combinations(gpu, 2)), "_group": group},
        {"Comparison": "CPU compared with ROCm",
         different: changed([(cpu[0], run) for run in gpu]), "_group": group},
        {"Comparison": "Partially substantiated verdicts, CPU and ROCm",
         different: f"{partial[0]} on CPU; {partial[1]} on ROCm", "_group": group}]

    unchanged = int((resubmitted.first_verdict == resubmitted.second_verdict).sum())
    ever_refused, sometimes = opus_refusals()
    rows += [
        {"Comparison": f"Claude Opus 5.5, {len(resubmitted)} pairs re-submitted",
         same: f"{unchanged} of {len(resubmitted)}", "_group": "Commercial"},
        {"Comparison": "Claude Opus 5.5, pairs refused at least once",
         different: f"{sometimes} of {ever_refused} refused in some configurations and answered "
                    "in others", "_group": "Commercial"}]
    return pd.DataFrame(rows, columns=["Comparison", same, "_group", different]).fillna("")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    directory = ap.parse_args().out / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    results = load_results()
    for number, table in enumerate((table1(), table2(results), table3(results), table4()), 1):
        table.to_csv(directory / f"Table{number}.csv", index=False)
    print(f"wrote Tables 1 to 4 to {directory}")


if __name__ == "__main__":
    main()

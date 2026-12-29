"""Paired within-model contrasts in weighted Cohen's kappa.

    python analysis/code/contrasts.py [--map lancet2strict]

Two configurations of one model that differ in a single setting are compared on the pairs both
answered. The bootstrap resamples claims once per replicate for all configurations, which keeps the
pairing. A pooled row for each kind of contrast averages the within-model differences in the same
resample. The pooled rows for the three reasoning controls are pre-registered tests; the few-shot
row and the single contrasts are descriptive.

Kinds of contrast:
    native toggle   reasoning on minus off, or minus the lowest setting for commercial models
                    without an off setting (medium effort minus off for open-weight models
                    with effort levels); DEFAULT_REASONING models are left out. The pooled
                    row "native toggle, full off" also leaves out LOWEST_REASONING models
    effort          high minus low effort
    prompted CoT    step-by-step prompt minus direct answer
    shots           few-shot minus zero-shot, at the same reasoning setting

Writes analysis/build/contrasts_<map>.csv.
"""
import argparse
import collections
import csv
import sys

from common import (BUILD, DEFAULT_REASONING, LOWEST_REASONING, N_BOOT, ROOT, bootstrap_p, eh, group_by_claim,
                    is_number, load_configurations, load_design, load_verdicts, percentile_ci,
                    stratified_resamples)

HEADER = ["kind", "tier", "model", "within", "contrast", "n", "kappa_on", "kappa_off", "diff",
          "lo", "hi", "p_boot"]


def plan(names):
    """List the contrasts available among the configuration names."""
    settings = collections.defaultdict(set)
    for name in names:
        tier, _, model, lever, shot = name.split("__")
        settings[(tier, model)].add((lever, shot))

    contrasts = []
    for (tier, model), available in sorted(settings.items()):
        def add(kind, within, on, off, label):
            if kind == "native toggle" and model in DEFAULT_REASONING:
                return
            if on in available and off in available:
                contrasts.append({
                    "kind": kind, "tier": tier, "model": model, "within": within, "label": label,
                    "on": f"{tier}__run1__{model}__{on[0]}__{on[1]}",
                    "off": f"{tier}__run1__{model}__{off[0]}__{off[1]}"})

        levers = sorted({lever for lever, _ in available})
        reasoning_on = "think" if "think" in levers else "medium"
        for shot in ("zeroshot", "fewshot"):
            for kind, on, off in (("native toggle", reasoning_on, "nothink"),
                                  ("effort", "high", "low"),
                                  ("prompted CoT", "cot", "direct")):
                add(kind, shot, (on, shot), (off, shot), f"{on} - {off}")
        for lever in levers:
            add("shots", lever, (lever, "fewshot"), (lever, "zeroshot"), "fewshot - zeroshot")
    return contrasts


def pooled_kinds(contrast):
    """The pooled rows a contrast contributes to."""
    kinds = [contrast["kind"]]
    if contrast["kind"] == "native toggle" and contrast["model"] not in LOWEST_REASONING:
        kinds.append("native toggle, full off")
    return kinds


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", default="lancet2strict", choices=sorted(eh.TAXONOMY_MAPS))
    ap.add_argument("-B", type=int, default=N_BOOT, help="bootstrap replicates")
    args = ap.parse_args()

    gold = load_verdicts(ROOT / "study/gold_labels.csv", args.map)
    design = load_design().rows
    verdicts = load_configurations(args.map)
    contrasts = plan(verdicts)
    for c in contrasts:
        on, off = verdicts[c["on"]], verdicts[c["off"]]
        c["keys"] = {k for k in gold if k in on and k in off}

    def kappas(contrast, sample):
        keys = [k for k in sample if k in contrast["keys"]]
        weights = [design[k]["w"] for k in keys]
        return [eh.cohen_kappa([(gold[k], verdicts[contrast[side]][k]) for k in keys], weights)
                for side in ("on", "off")]

    all_keys = sorted(set().union(*(c["keys"] for c in contrasts)))
    clusters = group_by_claim(all_keys, {k: design[k]["cluster"] for k in all_keys})
    replicates = [[] for _ in contrasts]
    pooled = collections.defaultdict(list)
    for sample in stratified_resamples(clusters, args.B):
        by_kind = collections.defaultdict(list)
        for i, c in enumerate(contrasts):
            on, off = kappas(c, sample)
            if is_number(on - off):
                replicates[i].append(on - off)
                for kind in pooled_kinds(c):
                    by_kind[kind].append(on - off)
        for kind, differences in by_kind.items():
            pooled[kind].append(sum(differences) / len(differences))

    rows, observed = [], collections.defaultdict(list)
    for c, values in zip(contrasts, replicates):
        on, off = kappas(c, all_keys)
        low, high = percentile_ci(values)
        for kind in pooled_kinds(c):
            observed[kind].append(on - off)
        rows.append([c["kind"], c["tier"], c["model"], c["within"], c["label"], len(c["keys"]),
                     f"{on:.3f}", f"{off:.3f}", f"{on - off:.3f}", f"{low:.3f}", f"{high:.3f}",
                     f"{bootstrap_p(values):.4f}"])
    for kind, differences in sorted(observed.items()):
        low, high = percentile_ci(pooled[kind])
        rows.append([kind, "pooled", f"{len(differences)} contrasts", "", "mean", "", "", "",
                     f"{sum(differences) / len(differences):.3f}", f"{low:.3f}", f"{high:.3f}",
                     f"{bootstrap_p(pooled[kind]):.4f}"])

    with open(BUILD / f"contrasts_{args.map}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)
    for row in [HEADER, *rows]:
        print(",".join(map(str, row)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

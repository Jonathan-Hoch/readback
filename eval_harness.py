"""Compare model verdicts with gold labels and report agreement and accuracy.

Reads one gold CSV (expert labels) and one or more model CSVs from verify_citations.py or
baselines.py, aligns them on the claim-citation pair, and writes a markdown report with:

  - per model: accuracy, Cohen's kappa, precision, recall and F1 per class, macro-F1, a confusion
    matrix, and a split by whether the claim cites one reference or several
  - across models: Fleiss' kappa on the pairs every model labeled
  - with --weights: inverse-probability-weighted estimates, bootstrap confidence intervals, and a
    leave-one-manuscript-out check
  - with --scores: AUROC and average precision for the continuous baselines

--map collapses the labels first: lancet2strict is the primary outcome, lancet2 a sensitivity
analysis, and lancet3 secondary. Uses only the standard library.

Usage:
    python eval_harness.py --gold gold.csv --models model_a.csv model_b.csv \\
        --map lancet2strict [--weights study/sample_manifest.csv] [--scores nli.csv] \\
        [--bootstrap 2000] [--seed 20260801] [--out eval_report.md]

Alignment: pairs are keyed on the manuscript (its column, or else the filename stem) plus pair_id
when every file has one, and otherwise section, citation and claim text. pair_id alone is unique
only within a manuscript.

Weighted estimates: the 117 study pairs are an enriched sample of a pool of 356, so unweighted
figures describe the sample and weighted figures estimate the pool.

  - Every weighted figure is a ratio, sum(w*y)/sum(w), not a total. Selection probabilities are
    defined per claim, and drawn claims carry more pairs than average, so the pair weights sum to
    430 rather than 356. Dividing by the sum of the weights normalizes for this.
  - The bootstrap resamples claims, because pairs from the same claim are correlated. Seven
    manuscripts are too few to resample, so influence of a manuscript is checked by leaving each
    one out in turn.
  - Pairs absent from the manifest had no chance of selection. They are left out of the weighted
    figures and their number is reported.
"""

from __future__ import annotations

import argparse
import collections
import csv
import math
import random
import sys
from pathlib import Path

# Label maps, applied to the gold and to every model. Labels not listed in a map pass through
# unchanged. `lancet2strict` is the primary outcome, fixed in the preregistration before any label
# was scored; `lancet2` is a sensitivity analysis and `lancet3` is secondary.
TAXONOMY_MAPS: dict[str, dict[str, str]] = {
    "lancet3": {
        "Supports": "Fully substantiated",
        "Partially supports": "Partially substantiated",
        "Contradicts": "Unsubstantiated",
        "Insufficient evidence": "Unsubstantiated",
    },
    # Lenient collapse: "partially" describes a minor error that does not invalidate the
    # statement, so it counts as substantiated.
    "lancet2": {
        "Supports": "Substantiated",
        "Partially supports": "Substantiated",
        "Contradicts": "Unsubstantiated",
        "Insufficient evidence": "Unsubstantiated",
        "Fully substantiated": "Substantiated",
        "Partially substantiated": "Substantiated",
        "Unsubstantiated": "Unsubstantiated",
    },
    # Strict collapse: only a fully substantiated citation counts as substantiated.
    "lancet2strict": {
        "Supports": "Substantiated",
        "Partially supports": "Unsubstantiated",
        "Contradicts": "Unsubstantiated",
        "Insufficient evidence": "Unsubstantiated",
        "Fully substantiated": "Substantiated",
        "Partially substantiated": "Unsubstantiated",
        "Unsubstantiated": "Unsubstantiated",
    },
}

# Verdict values that mean the pair was not judged.
_BLANKS = {"", "unparsed", "source not in corpus", "not in corpus"}

# Label for a pair the model was asked about but did not answer, because it refused or its
# response could not be parsed. With --nonresponse drop (the primary analysis) such pairs are
# excluded and N is reported. With --nonresponse score (secondary) they are kept under this label,
# which never matches gold, so they lower recall in the gold class. Both should be reported,
# because refusals need not be spread evenly over the gold classes. A pair whose source is not in
# the corpus is excluded either way, since that does not depend on the model.
NONRESPONSE = "Not answered"
_NOT_ASKED = {"source not in corpus", "not in corpus"}


def _truthy(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "t"}


def manuscript_key(value: str) -> str:
    """Reduce a manuscript name to its lowercase surname: 'Ainslie-2012' -> 'ainslie'.

    Files name the same manuscript in different ways. The surname is common to all of them and is
    unique within the study's manuscripts.
    """
    stem = (value or "").strip()
    if stem.lower().endswith(".csv"):
        stem = stem[:-4]
    return stem.lower().split("-")[0].split("_")[0]


def pair_key(row: dict, use_pair_id: bool = True, manuscript: str = "") -> tuple:
    """Return the key that identifies a claim-citation pair across files.

    The manuscript is always part of the key, because pair_id is unique only within a manuscript.
    It comes from the row, or from the `manuscript` argument if the row has none. Pass
    use_pair_id=False when some file in the comparison lacks pair_id, so that every file uses the
    composite key.
    """
    man = manuscript_key(row.get("manuscript") or manuscript)
    pid = (row.get("pair_id") or "").strip()
    if use_pair_id and pid:
        return ("pid", man, pid)
    cite = (row.get("resolved_citation") or row.get("citation") or "").strip()
    return (man, (row.get("section") or "").strip(), cite, (row.get("claim") or "").strip())


def _file_has_pair_id(path: Path) -> bool:
    """Return True if the CSV has at least one non-empty pair_id."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("pair_id") or "").strip():
                return True
    return False


def files_share_pair_id(paths: list[Path]) -> bool:
    """Return True if every file in the comparison has pair_id."""
    return all(_file_has_pair_id(p) for p in paths)


def load(path: Path, remap: dict[str, str] | None, conf_col: str | None,
         use_pair_id: bool = True, score_mode: bool = False,
         nonresponse: bool = False) -> dict[tuple, dict]:
    """Return {pair key: entry} for the rows that carry a usable label.

    An entry holds the verdict and, where present, the confidence, co-citation count and score.
    Rows whose source is not in the corpus or whose verdict is blank or unparsed are skipped, with
    two exceptions:

    - nonresponse=True keeps unanswered rows and labels them NONRESPONSE. Use it for model files
      only, because the gold file defines which pairs are evaluated.
    - score_mode=True keeps rows that have a score but no verdict, as the continuous baselines do.

    A repeated key raises SystemExit, since one of the rows would otherwise be lost.
    """
    fallback_man = path.stem
    out: dict[tuple, dict] = {}
    dupes: list[tuple] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if ("in_corpus" in row and row.get("in_corpus") not in (None, "")
                    and not _truthy(row["in_corpus"])):
                continue
            verdict = (row.get("verdict") or "").strip()
            has_score = bool((row.get("score") or "").strip())
            if verdict.lower() in _BLANKS and not (score_mode and has_score):
                if not nonresponse or verdict.lower() in _NOT_ASKED:
                    continue
                verdict = NONRESPONSE
            if remap and verdict != NONRESPONSE:
                verdict = remap.get(verdict, verdict)
            entry = {"verdict": verdict}
            if conf_col and row.get(conf_col) not in (None, ""):
                entry["confidence"] = row[conf_col].strip()
            if (row.get("co_cited_n") or "").strip().isdigit():
                entry["co_cited"] = int(row["co_cited_n"])
            score = (row.get("score") or "").strip()
            if score:
                try:
                    entry["score"] = float(score)
                except ValueError:
                    pass
            key = pair_key(row, use_pair_id, fallback_man)
            if key in out:
                dupes.append(key)
            out[key] = entry
    if dupes:
        shown = ", ".join(str(k) for k in dupes[:5])
        raise SystemExit(
            f"{path}: {len(dupes)} duplicate pair key(s) -- rows would be silently dropped at the "
            f"join. First few: {shown}. If this file concatenates manuscripts, it needs a "
            f"`manuscript` column; pair_id is unique only within a manuscript.")
    return out


# Metrics. Each takes an optional list of weights, one per item; None weights every item equally.
def _w(w, n):
    return [1.0] * n if w is None else list(w)


def cohen_kappa(pairs: list[tuple[str, str]], w: list[float] | None = None) -> float:
    """Return Cohen's kappa for a list of (gold, predicted) labels.

    With weights, observed agreement and both marginals are weighted proportions.
    """
    n = len(pairs)
    if n == 0:
        return float("nan")
    w = _w(w, n)
    W = sum(w)
    if W <= 0:
        return float("nan")
    po = sum(wi for wi, (g, p) in zip(w, pairs) if g == p) / W
    labels = {l for gp in pairs for l in gp}
    g_marg: dict = collections.defaultdict(float)
    p_marg: dict = collections.defaultdict(float)
    for wi, (g, p) in zip(w, pairs):
        g_marg[g] += wi
        p_marg[p] += wi
    pe = sum((g_marg[l] / W) * (p_marg[l] / W) for l in labels)
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)


def prf1(pairs: list[tuple[str, str]],
         w: list[float] | None = None) -> dict[str, dict[str, float]]:
    """Return precision, recall, F1 and support for each class, with gold as the truth.

    `support` is the number of pairs and `w_support` the sum of their weights. An undefined ratio
    is returned as 0.
    """
    n = len(pairs)
    w = _w(w, n)
    confusion: dict = collections.defaultdict(lambda: collections.defaultdict(float))
    counts: dict = collections.defaultdict(lambda: collections.Counter())
    for wi, (g, p) in zip(w, pairs):
        confusion[g][p] += wi
        counts[g][p] += 1
    labels = sorted({l for gp in pairs for l in gp})
    res = {}
    for c in labels:
        tp = confusion[c][c]
        pred_c = sum(confusion[g][c] for g in labels)   # column sum: predicted c
        gold_c = sum(confusion[c][p] for p in labels)   # row sum: actually c
        prec = tp / pred_c if pred_c else 0.0
        rec = tp / gold_c if gold_c else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        res[c] = {"precision": prec, "recall": rec, "f1": f1,
                  "support": sum(counts[c].values()), "w_support": gold_c}
    return res


def macro_f1_of(cls: dict[str, dict[str, float]]) -> float:
    """Return the mean F1 over the verdict classes, leaving out NONRESPONSE.

    NONRESPONSE never occurs in the gold labels, so its F1 is always 0 and would lower the mean by
    a fixed amount. An unanswered pair already lowers recall in its gold class.
    """
    real = [c for lab, c in cls.items() if lab != NONRESPONSE]
    return sum(c["f1"] for c in real) / len(real) if real else float("nan")


def fleiss_kappa(items: list[list[str]], w: list[float] | None = None) -> float:
    """Return Fleiss' kappa for a list of items, each a list with one label per rater.

    With weights, both the mean per-item agreement and the category proportions are weighted.
    There is no standard survey-weighted Fleiss' kappa, so the report gives the unweighted value
    as well.
    """
    if not items:
        return float("nan")
    n = len(items[0])
    if n < 2 or any(len(it) != n for it in items):
        return float("nan")
    cats = sorted({l for it in items for l in it})
    wt = _w(w, len(items))
    W = sum(wt)
    if W <= 0:
        return float("nan")
    p_j = {c: 0.0 for c in cats}
    P_bar = 0.0
    for wi, it in zip(wt, items):
        counts = collections.Counter(it)
        for c in cats:
            p_j[c] += wi * counts[c]
        P_bar += wi * (sum(v * v for v in counts.values()) - n) / (n * (n - 1))
    p_j = {c: p_j[c] / (W * n) for c in cats}
    P_bar /= W
    P_e = sum(v * v for v in p_j.values())
    return 1.0 if P_e == 1.0 else (P_bar - P_e) / (1.0 - P_e)


def holm(pvals: list[float]) -> list[float]:
    """Return Holm step-down adjusted P values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def weighted_accuracy(pairs: list[tuple[str, str]], w: list[float] | None = None) -> float:
    w = _w(w, len(pairs))
    W = sum(w)
    if W <= 0:
        return float("nan")
    return sum(wi for wi, (g, p) in zip(w, pairs) if g == p) / W


# Threshold-free metrics for the continuous baselines, which give a score rather than a label.
def roc_auc(items: list[tuple[float, bool]], w: list[float] | None = None) -> float:
    """Return the weighted AUROC: P(positive scores above negative), counting ties as one half.

    Computed over all positive-negative pairs, each weighted by the product of the two weights.
    """
    w = _w(w, len(items))
    pos = [(s, wi) for (s, y), wi in zip(items, w) if y]
    neg = [(s, wi) for (s, y), wi in zip(items, w) if not y]
    if not pos or not neg:
        return float("nan")
    num = sum(wp * wn * (1.0 if sp > sn else 0.5 if sp == sn else 0.0)
              for sp, wp in pos for sn, wn in neg)
    return num / (sum(wp for _, wp in pos) * sum(wn for _, wn in neg))


def average_precision(items: list[tuple[float, bool]], w: list[float] | None = None) -> float:
    """Return the weighted average precision for the positive class, highest score first.

    Average precision depends on which class is positive; the report uses Unsubstantiated, the
    class a reviewer wants ranked first. Items with equal scores are processed together, so their
    order does not matter.
    """
    w = _w(w, len(items))
    rows = sorted(zip(items, w), key=lambda r: -r[0][0])
    P = sum(wi for (_, y), wi in zip(items, w) if y)
    if P <= 0:
        return float("nan")
    tp = fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(rows):
        j = i
        while j < len(rows) and rows[j][0][0] == rows[i][0][0]:   # consume the whole tie group
            (_, y), wi = rows[j]
            tp += wi if y else 0.0
            fp += 0.0 if y else wi
            j += 1
        recall = tp / P
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


# Sampling stratum of each claim, filled by Design. The strata are the depth manuscript, whose
# claims were all taken; phase A, a simple random sample of the other claims; and three phase B
# strata, one per tercile of cosine similarity. A certainty stratum has selection probability 1 and
# adds no sampling variance, so the bootstrap keeps it whole.
STRATUM_OF: dict = {}
CERTAINTY = {"depth"}


def stratified_draw(names: list, rng: random.Random) -> list:
    """Draw one bootstrap replicate of cluster names, resampling within each stratum.

    Clusters with no recorded stratum are resampled as a single stratum.
    """
    by: dict = collections.defaultdict(list)
    for n in names:
        by[STRATUM_OF.get(n, "_pooled")].append(n)
    out = []
    for s in sorted(by):
        members = by[s]
        if s in CERTAINTY:
            out.extend(members)
        else:
            out.extend(members[rng.randrange(len(members))] for _ in range(len(members)))
    return out


class Design:
    """Weight, claim cluster, stratum and manuscript of each drawn pair, from the manifest.

    Rows are keyed with pair_key(), as the label files are. A cluster is (manuscript, claim_id),
    because claim_id is unique only within a manuscript.
    """

    def __init__(self, path: Path, use_pid: bool):
        self.path = path
        self.rows: dict[tuple, dict] = {}
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                man = manuscript_key(r.get("manuscript", ""))
                cluster = (man, (r.get("claim_id") or "").strip())
                ph = (r.get("phase") or "").strip()
                stratum = ("depth" if ph == "D" else
                           ("A" if ph == "A" else f"B-{(r.get('tercile') or '').strip()}"))
                STRATUM_OF[cluster] = stratum
                self.rows[pair_key(r, use_pid, man)] = {
                    "w": float(r["weight"]),
                    "cluster": cluster,
                    "stratum": stratum,
                    "manuscript": (r.get("manuscript") or man).strip(),
                }

    def attach(self, keys: list[tuple]) -> tuple[list[int], list[tuple]]:
        """Return (indices of keys in the design, keys not in the design)."""
        keep = [i for i, k in enumerate(keys) if k in self.rows]
        drop = [k for k in keys if k not in self.rows]
        return keep, drop


def cluster_bootstrap(stat, pairs: list[tuple[str, str]], w: list[float],
                      clusters: list, B: int, seed: int) -> tuple[float, float]:
    """Return the 95% percentile interval of stat(pairs, w), resampling whole clusters.

    Pairs from the same claim are correlated, so resampling single pairs would make the interval
    too narrow. Replicates where the statistic is undefined are discarded; the result is NaN if
    there are fewer than two clusters or fewer than 20 usable replicates.
    """
    by_cluster: dict = collections.defaultdict(list)
    for i, c in enumerate(clusters):
        by_cluster[c].append(i)
    names = list(by_cluster)
    if len(names) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    reps = []
    for _ in range(B):
        idx = []
        for n in stratified_draw(names, rng):
            idx.extend(by_cluster[n])
        v = stat([pairs[i] for i in idx], [w[i] for i in idx])
        if not math.isnan(v):
            reps.append(v)
    if len(reps) < 20:
        return float("nan"), float("nan")
    reps.sort()
    lo = reps[max(0, int(0.025 * len(reps)) - 1)]
    hi = reps[min(len(reps) - 1, int(0.975 * len(reps)))]
    return lo, hi


def leave_one_manuscript_out(stat, pairs, w, manuscripts) -> list[tuple[str, int, float]]:
    """Return (manuscript left out, pairs remaining, stat) for each manuscript in turn.

    This shows whether a single manuscript drives the estimate. The depth manuscript supplies 41%
    of the drawn pairs but 11% of the total weight.
    """
    out = []
    for m in sorted(set(manuscripts)):
        idx = [i for i, mm in enumerate(manuscripts) if mm != m]
        if not idx:
            continue
        out.append((m, len(idx), stat([pairs[i] for i in idx], [w[i] for i in idx])))
    return out


def confusion_table(pairs: list[tuple[str, str]]) -> tuple[list[str], list[str], dict]:
    """Return (gold labels, predicted labels, counts[gold][predicted]).

    The two label lists can differ: NONRESPONSE can be predicted but never occurs in the gold.
    """
    cols = sorted({p for _, p in pairs})
    rows = sorted({g for g, _ in pairs})
    conf: dict = collections.defaultdict(lambda: collections.Counter())
    for g, p in pairs:
        conf[g][p] += 1
    return rows, cols, conf


def kappa_label(k: float) -> str:
    if math.isnan(k):
        return "n/a"
    for thr, name in [(0.0, "poor"), (0.20, "slight"), (0.40, "fair"),
                      (0.60, "moderate"), (0.80, "substantial"), (1.01, "almost perfect")]:
        if k < thr:
            return name
    return "almost perfect"


def evaluate(gold_path: Path, model_paths: list[Path], remap_name: str | None,
             conf_col: str | None, weights_path: Path | None = None,
             B: int = 2000, seed: int = 20260801,
             score_paths: list[Path] | None = None,
             nonresponse: str = "drop") -> str:
    remap = TAXONOMY_MAPS.get(remap_name) if remap_name else None
    if remap_name and remap is None:
        sys.exit(f"Unknown --map '{remap_name}'. Known: {', '.join(TAXONOMY_MAPS)}")

    if nonresponse not in ("drop", "score"):
        sys.exit(f"--nonresponse must be 'drop' or 'score', not {nonresponse!r}")
    keep_nr = nonresponse == "score"

    score_paths = score_paths or []
    use_pid = files_share_pair_id([gold_path, *model_paths, *score_paths])
    gold = load(gold_path, remap, conf_col, use_pid)
    design = Design(weights_path, use_pid) if weights_path else None
    lines: list[str] = []
    lines.append(f"# Citation-verification eval report")
    lines.append("")
    lines.append(f"- **Gold:** `{gold_path.name}` — {len(gold)} adjudicated pairs")
    lines.append(f"- **Taxonomy:** {remap_name or 'native (as-labelled)'}")
    lines.append(f"- **Models:** {len(model_paths)}")
    lines.append(
        "- **Unanswered pairs:** _dropped_ — scored on what each model answered; the `N` column "
        "is the denominator and differs between models (PRIMARY arm)"
        if not keep_nr else
        "- **Unanswered pairs:** _scored as failed checks_ — a refusal or unparseable response is "
        f"predicted as \"{NONRESPONSE}\" and can never match gold (SECONDARY, coverage-penalised "
        "arm). Macro-F1 still averages the three real classes only; the non-response appears as "
        "its own confusion column and costs recall in the gold class it belonged to.")
    lines.append(f"- **Pair alignment:** manuscript + "
                 + ("pair_id" if use_pid else "composite (section, citation, claim)")
                 + ("" if use_pid else " — not every file carries pair_id"))
    if design:
        lines.append(f"- **Design:** IPW from `{weights_path.name}` ({len(design.rows)} drawn "
                     f"pairs) · ratio estimators · cluster bootstrap by **claim**, "
                     f"B={B}, seed={seed}")
        lines.append("  Weighted figures estimate the **checkable pool as it stood at the draw**; "
                     "unweighted figures describe the drawn sample. Both are reported.")
    else:
        lines.append("- **Design:** none — unweighted, describes the drawn sample only "
                     "(pass `--weights study/sample_manifest.csv` for pool estimates)")
    lines.append("")

    per_model_labels: dict[str, dict[tuple, str]] = {}
    summary_rows = []

    for mp in model_paths:
        model = load(mp, remap, conf_col, use_pid, nonresponse=keep_nr)
        shared = [k for k in model if k in gold]
        pairs = [(gold[k]["verdict"], model[k]["verdict"]) for k in shared]
        per_model_labels[mp.name] = {k: model[k]["verdict"] for k in shared}
        if not pairs:
            lines.append(f"## {mp.name}\n\n_No overlapping adjudicated pairs with gold._\n")
            continue

        acc = sum(1 for g, p in pairs if g == p) / len(pairs)
        k = cohen_kappa(pairs)
        cls = prf1(pairs)
        macro_f1 = macro_f1_of(cls)
        answered = sum(1 for _, p in pairs if p != NONRESPONSE)

        w = wpairs = clusters = mans = None
        dropped: list[tuple] = []
        if design:
            keep, dropped = design.attach(shared)
            wpairs = [pairs[i] for i in keep]
            w = [design.rows[shared[i]]["w"] for i in keep]
            clusters = [design.rows[shared[i]]["cluster"] for i in keep]
            mans = [design.rows[shared[i]]["manuscript"] for i in keep]

        summary_rows.append((mp.name, len(pairs), answered, acc, k, macro_f1,
                             weighted_accuracy(wpairs, w) if design and wpairs else None,
                             cohen_kappa(wpairs, w) if design and wpairs else None))

        lines.append(f"## {mp.name}")
        lines.append("")
        lines.append(f"- Pairs vs. gold: **{len(pairs)}**"
                     + (f" (of which **{len(pairs) - answered}** unanswered, scored as failed "
                        f"checks)" if keep_nr and answered < len(pairs) else "")
                     + f"  ·  Accuracy: **{acc:.1%}**  ·  "
                     f"Cohen's κ: **{k:.3f}** ({kappa_label(k)})  ·  Macro-F1: **{macro_f1:.3f}**")
        if design:
            lines.extend(_weighted_block(wpairs, w, clusters, mans, dropped, B, seed))
        lines.append("")
        lines.append("| Verdict | Precision | Recall | F1 | Support |"
                     + (" Weighted F1 | Weighted support |" if design and wpairs else ""))
        lines.append("|---|---|---|---|---|" + ("---|---|" if design and wpairs else ""))
        wcls = prf1(wpairs, w) if design and wpairs else {}
        for c in sorted(cls):
            m = cls[c]
            # Without gold instances (as for NONRESPONSE), recall and F1 are undefined and shown
            # as a dash. Precision is still defined.
            undef = m["support"] == 0
            row = (f"| {c} | {m['precision']:.2f} | "
                   + ("— | — | " if undef else f"{m['recall']:.2f} | {m['f1']:.2f} | ")
                   + f"{m['support']} |")
            if wcls:
                wm = wcls.get(c)
                row += (" — | — |" if (wm is None or undef)
                        else f" {wm['f1']:.2f} | {wm['w_support']:.1f} |")
            lines.append(row)
        lines.append("")
        rowlabels, collabels, conf = confusion_table(pairs)
        lines.extend(_cocited_block(shared, gold, model, design, mp.name))
        lines.append("")
        lines.append("Confusion (rows = gold, cols = model):")
        lines.append("")
        lines.append("| gold ↓ / model → | " + " | ".join(collabels) + " |")
        lines.append("|" + "---|" * (len(collabels) + 1))
        for g in rowlabels:
            lines.append(f"| {g} | " + " | ".join(str(conf[g][p]) for p in collabels) + " |")
        lines.append("")

        if conf_col:
            tiers: dict = collections.defaultdict(list)
            m2 = load(mp, remap, conf_col, use_pid)
            for key in shared:
                c = m2.get(key, {}).get("confidence")
                if c is not None:
                    tiers[c].append(gold[key]["verdict"] == model[key]["verdict"])
            if tiers:
                lines.append(f"Accuracy by `{conf_col}` tier:")
                lines.append("")
                for c in sorted(tiers):
                    v = tiers[c]
                    lines.append(f"- {c}: {sum(v)}/{len(v)} = {sum(v)/len(v):.1%}")
                lines.append("")

    # Agreement across models, on the pairs every model labeled.
    if len(model_paths) >= 2:
        common = sorted(set.intersection(*(set(d) for d in per_model_labels.values()))
                        if per_model_labels else set())
        items = [[per_model_labels[m.name][k] for m in model_paths] for k in common]
        fk = fleiss_kappa(items)
        lines.append("## Panel agreement")
        lines.append("")
        lines.append(f"- Pairs labelled by all {len(model_paths)} models: **{len(common)}**")
        lines.append(f"- Fleiss' κ (models only, excl. gold): **{fk:.3f}** ({kappa_label(fk)})")
        # Fleiss' kappa needs a label from every model on every item, so each added model can
        # only shrink the set of pairs. The report says so when more than a tenth are lost.
        if gold and len(common) < 0.9 * len(gold):
            lost = len(gold) - len(common)
            lines.append(
                f"  <sub>⚠ complete-case: {lost} of {len(gold)} gold pairs "
                f"({lost / len(gold):.0%}) are excluded because at least one of the "
                f"{len(model_paths)} models did not label them. Fleiss requires every rater on "
                f"every item; adding models can only shrink this set. Read it as agreement on "
                f"the pairs the whole panel could answer, not on the sample.</sub>")
        if design and common:
            keep = [i for i, k in enumerate(common) if k in design.rows]
            if keep:
                witems = [items[i] for i in keep]
                ww = [design.rows[common[i]]["w"] for i in keep]
                wclu = [design.rows[common[i]]["cluster"] for i in keep]
                wfk = fleiss_kappa(witems, ww)
                lo, hi = cluster_bootstrap(lambda it, w2: fleiss_kappa(it, w2),
                                           witems, ww, wclu, B, seed)
                lines.append(f"- Fleiss' κ, **IPW-weighted**: **{wfk:.3f}** [{lo:.3f}, {hi:.3f}] "
                             f"({kappa_label(wfk)}) — {len(keep)} drawn pairs in "
                             f"{len(set(wclu))} claim clusters")
                lines.append("  <sub>No canonical survey-weighted Fleiss exists; this weights the "
                             "per-item agreement average. See the `fleiss_kappa` docstring — the "
                             "unweighted value above is reported alongside it, never "
                             "instead.</sub>")
        lines.append("")

    if score_paths:
        lines.extend(_scores_block(score_paths, gold, remap_name, remap, use_pid,
                                   design, B, seed))

    if summary_rows:
        lines.insert(_summary_anchor(lines), "")
        wcols = design is not None
        # With --nonresponse drop, N differs between models, so coverage is shown beside accuracy.
        gold_n = len(gold)
        summary = ["## Summary (vs. gold)", "",
                   "| Model | N | Answered | Accuracy | Cohen's κ | Macro-F1 |"
                   + (" IPW accuracy | IPW κ |" if wcols else ""),
                   "|---|---|---|---|---|---|" + ("---|---|" if wcols else "")]
        for name, n, ans, acc, k, f1, wacc, wk in sorted(summary_rows, key=lambda r: -r[3]):
            cov = f"{ans}/{gold_n} ({ans / gold_n:.0%})" if gold_n else f"{ans}"
            row = f"| {name} | {n} | {cov} | {acc:.1%} | {k:.3f} | {f1:.3f} |"
            if wcols:
                row += (f" {wacc:.1%} | {wk:.3f} |" if wacc is not None else " — | — |")
            summary.append(row)
        summary.append("")
        # The summary goes directly after the header block.
        head_end = next(i for i, l in enumerate(lines) if l.startswith("## "))
        lines[head_end:head_end] = summary

    return "\n".join(lines)


def _weighted_block(wpairs, w, clusters, mans, dropped, B, seed) -> list[str]:
    """Return the report lines with weighted estimates for one model."""
    out: list[str] = []
    if dropped:
        out.append(f"- ⚠️ **{len(dropped)} pair(s) dropped from the weighted figures** — "
                   f"not in the "
                   f"manifest, so π = 0 and they are outside the estimand. They remain in the "
                   f"unweighted row above.")
    if not wpairs:
        out.append("- _No drawn pairs overlap this file; weighted figures unavailable._")
        return out
    wacc = weighted_accuracy(wpairs, w)
    wk = cohen_kappa(wpairs, w)
    wcls = prf1(wpairs, w)
    wmacro = macro_f1_of(wcls)
    alo, ahi = cluster_bootstrap(weighted_accuracy, wpairs, w, clusters, B, seed)
    klo, khi = cluster_bootstrap(cohen_kappa, wpairs, w, clusters, B, seed)
    nclu = len(set(clusters))
    out.append(f"- **IPW (pool estimate):** accuracy **{wacc:.1%}** "
               f"[{alo:.1%}, {ahi:.1%}]  ·  Cohen's κ **{wk:.3f}** [{klo:.3f}, {khi:.3f}]  ·  "
               f"Macro-F1 **{wmacro:.3f}**")
    out.append(f"  <sub>{len(wpairs)} pairs in {nclu} claim clusters · 95% percentile CI from "
               f"{B} cluster-bootstrap resamples, seed {seed}</sub>")
    loo = leave_one_manuscript_out(weighted_accuracy, wpairs, w, mans)
    if len(loo) > 1:
        worst = max(loo, key=lambda r: abs(r[2] - wacc))
        out.append(f"- **Leave-one-manuscript-out:** largest shift **{worst[2] - wacc:+.3f}** "
                   f"(dropping {worst[0]}); full sample {wacc:.3f}, range "
                   f"{min(r[2] for r in loo):.3f}–{max(r[2] for r in loo):.3f} across "
                   f"{len(loo)} manuscripts")
    return out


def _cocited_block(shared, gold, model, design, name) -> list[str]:
    """Return accuracy and kappa split by whether the claim cites one reference or several.

    Co-cited references are judged one at a time, so a claim supported only by its references
    jointly can look unsubstantiated for each of them. The split shows how results differ for
    such claims.
    """
    groups: dict = {"single reference": [], "multiple references": []}
    for k in shared:
        n = model[k].get("co_cited") or (
            design.rows[k].get("co_cited") if design and k in design.rows else None)
        if n is None:
            continue
        g = "single reference" if n == 1 else "multiple references"
        w = design.rows[k]["w"] if (design and k in design.rows) else 1.0
        groups[g].append(((gold[k]["verdict"], model[k]["verdict"]), w))
    if not any(groups.values()):
        return []
    out = ["", "Split by co-citation:", "",
           "| claims citing | n | accuracy | Cohen's κ |"
           + (" IPW accuracy |" if design else ""),
           "|---|---|---|---|" + ("---|" if design else "")]
    for g, rows in groups.items():
        if not rows:
            out.append(f"| {g} | 0 | — | — |" + (" — |" if design else ""))
            continue
        prs = [r[0] for r in rows]
        ws = [r[1] for r in rows]
        acc = sum(1 for a, b in prs if a == b) / len(prs)
        row = f"| {g} | {len(prs)} | {acc:.1%} | {cohen_kappa(prs):.3f} |"
        if design:
            row += f" {weighted_accuracy(prs, ws):.1%} |"
        out.append(row)
    return out


def _scores_block(score_paths, gold, remap_name, remap, use_pid, design, B, seed) -> list[str]:
    """Return AUROC and average precision for the continuous baselines.

    A two-label gold is required, so use --map lancet2strict or lancet2. With three labels there
    is no single positive class and the block is skipped.
    """
    lines = ["## Continuous baselines — threshold-free", ""]
    labels = {e["verdict"] for e in gold.values()}
    if len(labels) != 2:
        lines += [f"_Skipped: gold has {len(labels)} labels ({', '.join(sorted(labels))}). "
                  f"AUROC/AP need a binary gold — re-run with `--map lancet2` or "
                  f"`--map lancet2strict`._", ""]
        return lines
    pos_label = "Unsubstantiated"
    if pos_label not in labels:
        lines += [f"_Skipped: no '{pos_label}' class in gold._", ""]
        return lines
    lines += [f"Positive class = **{pos_label}** (the thing a reviewer wants ranked to the top). "
              f"Scores are ranked so that HIGH = more likely substantiated, so the flagging score "
              f"is the negated similarity. AUROC is symmetric; AP is not, and is reported for the "
              f"positive class under `{remap_name}`.", "",
              "| baseline | n | AUROC | AUROC 95% CI | AP (unsubstantiated) | base rate |",
              "|---|---|---|---|---|---|"]
    for sp in score_paths:
        s = load(sp, remap, None, use_pid, score_mode=True)
        shared = [k for k in s if k in gold and "score" in s[k]]
        if not shared:
            lines.append(f"| {sp.name} | 0 | — | — | — | — |")
            continue
        if design:
            shared = [k for k in shared if k in design.rows]
        w = [design.rows[k]["w"] if design else 1.0 for k in shared]
        clusters = [design.rows[k]["cluster"] if design else k for k in shared]
        items = [(-s[k]["score"], gold[k]["verdict"] == pos_label) for k in shared]
        auc = roc_auc(items, w)
        ap = average_precision(items, w)
        lo, hi = cluster_bootstrap(roc_auc, items, w, clusters, B, seed)
        base = sum(wi for (_, y), wi in zip(items, w) if y) / sum(w)
        lines.append(f"| {sp.name} | {len(shared)} | **{auc:.3f}** | [{lo:.3f}, {hi:.3f}] | "
                     f"{ap:.3f} | {base:.1%} |")
    lines += ["", "<sub>AP is only interpretable against the base rate in the last column — an AP "
              "equal to the base rate is what random ranking achieves.</sub>", ""]
    if any("cosine" in p.name.lower() for p in score_paths):
        lines += ["> ⚠️ **`cosine` is not a scored arm.** Cosine similarity defined the strata used "
                  "to enrich the sample, so evaluating it as a competitor on that sample would be "
                  "circular. Read its value only as a check on the sampling design, not as part of "
                  "the comparison between language models and baselines.", ""]
    return lines


def _summary_anchor(lines: list[str]) -> int:
    return next((i for i, l in enumerate(lines) if l.startswith("## ")), len(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True, type=Path, help="CSV of gold labels.")
    ap.add_argument("--models", required=True, nargs="+", type=Path,
                    help="One or more model result CSVs.")
    ap.add_argument("--map", dest="remap", default=None,
                    help=f"Label map: {', '.join(TAXONOMY_MAPS)}. lancet2strict is the primary "
                         f"outcome. Default: labels as they are.")
    ap.add_argument("--confidence-col", default=None,
                    help="Column of the model CSVs to stratify accuracy by.")
    ap.add_argument("--out", type=Path, default=None,
                    help="Write the markdown report here (default: stdout).")
    ap.add_argument("--weights", type=Path, default=None,
                    help="Sampling manifest (study/sample_manifest.csv). Switches on IPW ratio "
                         "estimates, cluster-bootstrap CIs by claim, and leave-one-manuscript-out.")
    ap.add_argument("--bootstrap", type=int, default=2000, metavar="B",
                    help="Cluster-bootstrap resamples (default 2000).")
    ap.add_argument("--seed", type=int, default=20260801,
                    help="Bootstrap seed, fixed so that the intervals are reproducible and "
                         "printed in the report.")
    ap.add_argument("--nonresponse", choices=("drop", "score"), default="drop",
                    help="How to treat a pair the model did not answer (a refusal, or a response "
                         "that could not be parsed). 'drop' (default, primary) excludes it and "
                         "reduces N; 'score' (secondary) counts it as a failed check. Report both.")
    ap.add_argument("--scores", nargs="+", type=Path, default=None,
                    help="Continuous-baseline CSVs (a `score` column). Adds threshold-free "
                         "AUROC / average precision. Needs --map lancet2 or lancet2strict.")
    args = ap.parse_args()
    if args.weights and not args.weights.exists():
        sys.exit(f"--weights {args.weights} not found")

    try:  # Windows consoles default to cp1252, which cannot encode some report characters.
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    report = evaluate(args.gold, args.models, args.remap, args.confidence_col,
                      args.weights, args.bootstrap, args.seed, args.scores,
                      args.nonresponse)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote {args.out} ({len(args.models)} model(s) vs {args.gold.name}).")
    else:
        print(report)


if __name__ == "__main__":
    main()

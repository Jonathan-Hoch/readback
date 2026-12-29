"""Draw the claim-citation pairs that the experts rate, with inverse-probability weights.

    python study/draw_sample.py                # dry run: report the draw, write nothing
    python study/draw_sample.py --apply        # write study/sample_manifest.csv

Inputs are study/<name>_report.csv (from scout.py) and study/baseline_cosine/<name>_cosine.csv
(from run_baseline.py cosine). The study draw took 117 pairs from a pool of 356.

The sampling unit is the claim. A drawn claim brings all of its checkable pairs, so a phase can
exceed its pair budget and the draw exceeds its nominal target of 110 pairs.

  Phase D  every claim in one manuscript (certainty stratum, pi = 1)
  Phase A  simple random sample of the remaining claims
  Phase B  random sample within cosine-score terciles, weighted toward low scores
  Phase C  selects the pairs that both raters judge; it changes no selection probability

For a claim outside Phase D in tercile s, with N claims in the population, a taken in Phase A, and
n_s of the N_s claims left in tercile s taken in Phase B:

    pi(claim) = a/N + (1 - a/N) * (n_s / N_s)
    weight    = 1 / pi(claim)

Every pair inherits its claim's weight. Claims are sorted before shuffling, so the same inputs and
SEED give the same draw.
"""
import argparse
import csv
import os
import random
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import FRAME  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

SEED = 20260801           # preregistered

# The manuscript rated in full, for the whole-manuscript analysis. Its topic is within the expertise
# of both raters.
DEPTH_MANUSCRIPT = "Ainslie-2012"
DISTINCT_TARGET = 110     # nominal number of distinct pairs
ALLOCATION = {"T1": 0.50, "T2": 0.30, "T3": 0.20}   # preregistered tercile shares
LOOKUPS_PER_RATER = 75    # nominal; reported, not enforced
# Pairs rated by both experts: the top of the preregistered 30 to 40 range, for a more precise
# estimate of agreement between the raters.
OVERLAP = 40
COSINE_DIR = "study/baseline_cosine"
OUT = "study/sample_manifest.csv"
RARE = {"Contradicts", "Insufficient evidence"}


def load_pool():
    """Map (manuscript, claim_id) to its checkable pairs, each with its cosine score."""
    pairs = defaultdict(list)
    for man in FRAME:
        short = man.lower().split("-")[0]
        score = {}
        cpath = os.path.join(COSINE_DIR, f"{short}_cosine.csv")
        if not os.path.exists(cpath):
            sys.exit(f"missing {cpath}; run: python study/run_baseline.py cosine")
        for r in csv.DictReader(open(cpath, encoding="utf-8")):
            if (r.get("score") or "").strip():
                score[r["pair_id"]] = float(r["score"])

        rpath = f"study/{short}_report.csv"
        if not os.path.exists(rpath):
            sys.exit(f"missing {rpath}; run: python study/scout.py")
        for r in csv.DictReader(open(rpath, encoding="utf-8")):
            if r["in_corpus"].strip().lower() not in ("true", "yes", "1"):
                continue
            pid = r["pair_id"]
            if pid not in score:
                sys.exit(f"{short}: pair {pid} is checkable but has no cosine score, "
                         f"so the report and the baseline cover different pools")
            pairs[(man, r["claim_id"])].append({
                "manuscript": man, "claim_id": r["claim_id"], "pair_id": pid,
                "section": r.get("section", ""), "citation": r.get("citation", ""),
                "resolved_citation": r.get("resolved_citation", ""),
                "matched_source": r.get("matched_source", ""),
                "co_cited_n": r.get("co_cited_n", ""),
                "scout_verdict": r.get("verdict", ""), "cosine": score[pid],
                "claim": r.get("claim", ""),
            })
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write study/sample_manifest.csv")
    ap.add_argument("--depth", default=DEPTH_MANUSCRIPT,
                    help="manuscript to take in full, or 'none' for no certainty stratum")
    args = ap.parse_args()
    depth_manuscript = None if args.depth.lower() == "none" else args.depth

    pool = load_pool()
    # Sort first, so that the seeded shuffles are the only source of randomness.
    all_claims = sorted(pool)
    total_pairs = sum(len(pool[c]) for c in all_claims)
    print(f"Pool: {total_pairs} checkable pairs across {len(all_claims)} claims "
          f"({total_pairs / len(all_claims):.2f} pairs/claim)\n")

    # Phase D: a take-all stratum, so pi = 1. Its claims are removed from the population that the
    # other phases sample; leaving them in would understate every other pi.
    depth = [c for c in all_claims if c[0] == depth_manuscript]
    claims = [c for c in all_claims if c[0] != depth_manuscript]
    N = len(claims)
    d_pairs = sum(len(pool[c]) for c in depth)
    if depth:
        print(f"Phase D (depth, take-all): {depth_manuscript}, {len(depth)} claims / {d_pairs} "
              f"lookups, pi=1")
    else:
        print("Phase D: none (no certainty stratum)")
    # Phase D is paid for first. The remaining budget is split between Phases A and B in the
    # nominal 30:80 ratio.
    breadth_budget = DISTINCT_TARGET - d_pairs
    phase_a_lookups = max(1, round(breadth_budget * 30 / 110))
    phase_b_lookups = breadth_budget - phase_a_lookups
    print(f"Breadth population: {sum(len(pool[c]) for c in claims)} pairs across {N} claims"
          f"  (budget {breadth_budget} = A {phase_a_lookups} + B {phase_b_lookups})\n")

    # A claim's score is the minimum cosine over its pairs, that is, its weakest-supported
    # reference. The tercile cut points use only the claims that Phases A and B can draw.
    cscore = {c: min(p["cosine"] for p in pool[c]) for c in all_claims}
    q = st.quantiles(sorted(cscore[c] for c in claims), n=3)
    def tercile(c):
        v = cscore[c]
        return "T1" if v <= q[0] else ("T2" if v <= q[1] else "T3")

    rng = random.Random(SEED)

    # Phase A: simple random sample of claims, ignoring the score.
    order = claims[:]
    rng.shuffle(order)
    phase_a, spent = [], 0
    for c in order:
        if spent >= phase_a_lookups:
            break
        phase_a.append(c)
        spent += len(pool[c])          # the final claim is included in full
    a = len(phase_a)
    print(f"Phase A (plain random): {a} claims / {spent} lookups "
          f"(budget {phase_a_lookups}; claims are never split)")

    # Phase B: random draw within terciles of the claims Phase A left.
    taken = set(phase_a)
    remaining = defaultdict(list)
    for c in claims:
        if c not in taken:
            remaining[tercile(c)].append(c)

    phase_b, b_spent = [], 0
    for t in ("T1", "T2", "T3"):
        budget = phase_b_lookups * ALLOCATION[t]
        avail = remaining[t][:]
        rng.shuffle(avail)
        got, used = [], 0
        for c in avail:
            if used >= budget:
                break
            got.append(c)
            used += len(pool[c])
        phase_b.extend(got)
        b_spent += used
        print(f"  {t}: {len(got):3d} of {len(remaining[t]):3d} claims / {used:3.0f} lookups "
              f"(budget {budget:.0f})")
    print(f"Phase B (enriched):     {len(phase_b)} claims / {b_spent} lookups "
          f"(budget {phase_b_lookups})")

    # Selection probabilities. Phase A can reach every claim, Phase B only its own tercile.
    n_s = defaultdict(int)
    for c in phase_b:
        n_s[tercile(c)] += 1
    N_s = {t: len(remaining[t]) for t in ("T1", "T2", "T3")}

    drawn = depth + phase_a + phase_b
    set_a, set_depth = set(phase_a), set(depth)
    rows, weights = [], {}
    for c in drawn:
        if c in set_depth:
            t, pi = "depth", 1.0
        else:
            t = tercile(c)
            p_b = (n_s[t] / N_s[t]) if N_s[t] else 0.0
            pi = a / N + (1 - a / N) * p_b
        weights[c] = 1.0 / pi
        phase = "D" if c in set_depth else ("A" if c in set_a else "B")
        for p in pool[c]:
            rows.append({**p, "phase": phase, "tercile": t,
                         "min_cosine": round(cscore[c], 6), "pi": round(pi, 6),
                         "weight": round(1.0 / pi, 6)})

    # Phase C: choose the pairs that both raters judge. pair_id is unique only within a manuscript,
    # so pairs are keyed on (manuscript, pair_id).
    #
    # One rater takes every Phase D pair and the other takes every remaining pair; the shared block
    # adds to both. With A Phase D pairs and n_breadth others:
    #     first rater = A + breadth_in_block      second rater = n_breadth + depth_in_block
    depth_rows = [r for r in rows if r["manuscript"] == depth_manuscript]
    breadth_rows = [r for r in rows if r["manuscript"] != depth_manuscript]
    A, n_breadth = len(depth_rows), len(breadth_rows)

    # Rating every drawn pair once and the block twice costs A + n_breadth + OVERLAP lookups. The block
    # is fixed, so the raters absorb any excess over the nominal budget. Truncating claims to
    # recover the excess would invalidate the selection probabilities.
    if OVERLAP > A + n_breadth:
        sys.exit(f"overlap block of {OVERLAP} exceeds the {A + n_breadth} pairs drawn.")
    # Choose the split that gives the two raters the most equal load. On a tie take more Phase D
    # pairs, which the block otherwise under-represents.
    best = None
    for n_dep in range(0, min(OVERLAP, A) + 1):
        n_bre = OVERLAP - n_dep
        if n_bre > n_breadth:
            continue
        imbalance = abs((A + n_bre) - (n_breadth + n_dep))
        key = (imbalance, -n_dep)
        if best is None or key < best[0]:
            best = (key, n_dep, n_bre)
    if best is None:
        sys.exit(f"cannot place a {OVERLAP}-pair block across {A} depth / {n_breadth} breadth pairs.")
    _, n_dep_block, n_bre_block = best
    if not 30 <= OVERLAP <= 40:
        print(f"  WARNING: block of {OVERLAP} is outside the preregistered range of "
              f"30 to 40. Agreement between the raters is estimated on this block.")

    overlap = set()
    for group_rows, n_take in ((depth_rows, n_dep_block), (breadth_rows, n_bre_block)):
        by_rare = defaultdict(list)
        for r in group_rows:
            by_rare[r["scout_verdict"] in RARE].append((r["manuscript"], r["pair_id"]))
        # Allocate between rare and common verdicts by largest remainder, so that the strata sum to
        # exactly n_take.
        exact = {k: n_take * len(v) / max(1, len(group_rows)) for k, v in by_rare.items()}
        alloc = {k: int(v) for k, v in exact.items()}
        for k in sorted(exact, key=lambda k: exact[k] - alloc[k], reverse=True):
            if sum(alloc.values()) >= n_take:
                break
            alloc[k] += 1
        for is_rare, keys in by_rare.items():
            keys = sorted(keys)
            rng.shuffle(keys)
            overlap.update(keys[:alloc[is_rare]])
    for r in rows:
        r["overlap"] = (r["manuscript"], r["pair_id"]) in overlap

    n_pairs = len(rows)
    print(f"\nDraw: {len(drawn)} claims / {n_pairs} pairs "
          f"({n_pairs} distinct + {OVERLAP} double-rated; nominal budget "
          f"{2 * LOOKUPS_PER_RATER})")
    print(f"  Phase C overlap block: {sum(r['overlap'] for r in rows)} pairs")
    print(f"  total rater lookups:   {n_pairs + sum(r['overlap'] for r in rows)}")

    rare_drawn = sum(1 for r in rows if r["scout_verdict"] in RARE)
    pool_rare = sum(1 for c in all_claims for p in pool[c] if p["scout_verdict"] in RARE)
    depth_rare = sum(1 for c in depth for p in pool[c] if p["scout_verdict"] in RARE)
    print(f"\nRare class in the draw: {rare_drawn} of {n_pairs} pairs "
          f"({100 * rare_drawn / n_pairs:.1f}%); pool rate is "
          f"{100 * pool_rare / total_pairs:.1f}% ({pool_rare} of {total_pairs})")
    if d_pairs:
        print(f"  of which the depth stratum contributes {depth_rare} of {d_pairs} "
              f"({100 * depth_rare / d_pairs:.1f}%)")
    print("  (descriptive only; the tercile allocation was not tuned on these counts)")

    ws = [weights[c] for c in drawn]
    print(f"\nWeights: min {min(ws):.2f}  median {st.median(ws):.2f}  max {max(ws):.2f}  "
          f"CV {st.pstdev(ws) / st.mean(ws):.2f}")
    print(f"  design effect ~ 1 + CV^2 = {1 + (st.pstdev(ws) / st.mean(ws)) ** 2:.2f}")
    # Horvitz-Thompson check: the sum of 1/pi over drawn claims estimates the number of claims in
    # the pool. A large miss means that pi is wrong.
    est = sum(weights[c] for c in drawn)
    print(f"  sum of weights = {est:.1f}  (pool = {len(all_claims)} claims: "
          f"{len(depth)} depth at w=1 + {n_breadth} breadth pairs weighted)")

    if not args.apply:
        print(f"\nDry run: nothing written. Re-run with --apply to write {OUT}.")
        return 0

    cols = ["manuscript", "claim_id", "pair_id", "phase", "tercile", "min_cosine", "pi", "weight",
            "overlap", "section", "citation", "resolved_citation", "matched_source", "co_cited_n",
            "scout_verdict", "cosine", "claim"]
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["manuscript"], r["pair_id"])))
    print(f"\nWrote {len(rows)} rows -> {OUT}  (seed {SEED})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

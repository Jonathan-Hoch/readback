"""Check whether evidence was missing from the passages on the pairs most configurations got wrong.

    python analysis/code/retrieval_check.py

Every model judged a pair from the same six passages, the top 6 of 20 retrieved for the claim
after reranking, while the experts read the whole source. This asks how often a model error
traces to retrieval rather than to judgment.

Hard pairs are the settled pairs that at least half of the answering run-1 configurations got
wrong on the primary two-level scheme. Control pairs are drawn at random from the settled pairs
that at most a fifth got wrong, in the same number per reference class as the hard pairs.

For each selected pair the six passages are rebuilt with the panel's own retrieval call
(verify_citations.py: n_results=20, mmr_k=6) on the study index. The rebuild is checked against
the run files: every quote a run-1 model gave is matched against the six passages and against
the whole source, and nearly all quotes found in the source are found in the passages.

Whether the content an expert relied on sat in the six passages is a reading of the expert's
note, the claim, the passages and the source. Those classifications are data, kept in
study/retrieval_check_judgments.csv:

    a  the content the expert relied on, or its absence, is in the six passages
    b  that content is in the source but not in the six passages
    c  nothing specific to locate; the dispute is how much support is enough

Needs the claim, evidence and matched_source columns and the source index, which are not in the
public release because they contain copyrighted text; the embedding model served by Ollama; and the
packages in requirements-pipeline.txt. Writes analysis/build/retrieval_check.csv.
"""
import csv
import sys
from collections import Counter, defaultdict

import numpy as np

from common import BUILD, LEVELS, ROOT, eh
from quote_fidelity import INDEX, pieces, require_source_text, shingles, words

CELLS = BUILD / "cells"
GOLD = ROOT / "study/gold_labels.csv"
JUDGMENTS = ROOT / "study/retrieval_check_judgments.csv"
OUT = BUILD / "retrieval_check.csv"

SCHEME = eh.TAXONOMY_MAPS["lancet2strict"]
HARD_AT_LEAST = 0.5
CONTROL_AT_MOST = 0.2
SEED = 1  # reset for each reference class
FOUND = 0.9  # share of a quote's four-word sequences that must appear in the text


def load_gold():
    with open(GOLD, encoding="utf-8") as f:
        return {(r["manuscript"], r["pair_id"]): r["verdict"] for r in csv.DictReader(f)}


def load_run1():
    """Return {pair: [verdict per answering configuration]} and {pair: row} for claim lookup."""
    csv.field_size_limit(10**9)
    verdicts, rows = defaultdict(list), {}
    for path in sorted(CELLS.glob("*__run1__*.csv")):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["manuscript"], r["pair_id"])
                rows.setdefault(key, r)
                if r["verdict"] in LEVELS:
                    verdicts[key].append(r)
    return verdicts, rows


def share_wrong(gold, verdicts):
    """Share of answering configurations whose two-level verdict differs from the reference."""
    out = {}
    for key, ref in gold.items():
        answered = verdicts.get(key, [])
        if answered:
            wrong = sum(SCHEME[r["verdict"]] != SCHEME[ref] for r in answered)
            out[key] = wrong / len(answered)
    return out


def select_pairs(gold, wrong):
    """Hard pairs, and control pairs matched to them by reference class, in gold-file order."""
    hard = [k for k in gold if wrong.get(k, 0) >= HARD_AT_LEAST]
    easy = [k for k in gold if k in wrong and wrong[k] <= CONTROL_AT_MOST]
    need = Counter(SCHEME[gold[k]] for k in hard)
    control = []
    for level in ("Substantiated", "Unsubstantiated"):
        pool = [k for k in easy if SCHEME[gold[k]] == level]
        picks = np.random.RandomState(SEED).choice(len(pool), need[level], replace=False)
        control += [pool[i] for i in sorted(picks)]
    return hard, control


def passages(row):
    """The six passages the panel retrieved for this pair, and the whole source as chunks."""
    import chromadb  # only needed when the source index is available
    import query

    query.CHROMA_DIR = INDEX
    query.COLLECTION_NAME = row["manuscript"].split("-")[0].lower() + "_scout"
    six = [c["text"] for c in query.retrieve(row["claim"], source_filter=row["matched_source"],
                                              n_results=20, mmr_k=6)]
    collection = chromadb.PersistentClient(path=str(INDEX)).get_collection(query.COLLECTION_NAME)
    source = query.resolve_source(collection, row["matched_source"])
    whole = collection.get(where={"source": source}, include=["documents"])["documents"]
    return six, whole


def quote_found(quote_shingles, text_shingles):
    share = len(quote_shingles & text_shingles) / len(quote_shingles) if quote_shingles else 0
    return share >= FOUND


def quote_check(answered, six, whole):
    """Count run-1 quotes found in the six passages and in the whole source."""
    six_sh = set().union(*(shingles(words(t)) for t in six))
    whole_sh = set().union(*(shingles(words(t)) for t in whole))
    in_six = in_whole = 0
    for r in answered:
        for ws in pieces(r.get("evidence") or ""):
            q = shingles(ws)
            in_six += quote_found(q, six_sh)
            in_whole += quote_found(q, whole_sh)
    return in_six, in_whole


def load_judgments(selected):
    with open(JUDGMENTS, encoding="utf-8") as f:
        judged = {(r["manuscript"], r["pair_id"]): r for r in csv.DictReader(f)}
    missing = set(selected) - set(judged)
    extra = set(judged) - set(selected)
    if missing or extra:
        sys.exit(f"judgments do not match the selected pairs: missing {sorted(missing)}, "
                 f"extra {sorted(extra)}")
    return judged


def main():
    gold = load_gold()
    verdicts, rows = load_run1()
    require_source_text(next(iter(rows.values())), "claim", "evidence", "matched_source")
    wrong = share_wrong(gold, verdicts)
    hard, control = select_pairs(gold, wrong)
    judged = load_judgments(hard + control)

    table = []
    for group, keys in (("hard", hard), ("control", control)):
        for key in keys:
            six, whole = passages(rows[key])
            in_six, in_whole = quote_check(verdicts[key], six, whole)
            ref = SCHEME[gold[key]]
            direction = ""
            if group == "hard":
                direction = "models stricter" if ref == "Substantiated" else "models more lenient"
            table.append({
                "group": group, "manuscript": key[0], "pair_id": key[1],
                "reference": gold[key], "reference_two_level": ref,
                "share_wrong": round(wrong[key], 3), "direction": direction,
                "quotes_in_passages": in_six, "quotes_in_source": in_whole,
                "evidence_class": judged[key]["evidence_class"],
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    print(f"{len(hard)} hard pairs, {len(control)} control pairs -> {OUT.relative_to(ROOT)}")
    counts = Counter((r["group"], r["direction"], r["evidence_class"]) for r in table)
    for (group, direction, cls), n in sorted(counts.items()):
        print(f"  {group:8} {direction or '-':20} {cls}  {n}")
    q6 = sum(r["quotes_in_passages"] for r in table)
    qs = sum(r["quotes_in_source"] for r in table)
    print(f"  quotes found in the six passages: {q6}; anywhere in the source: {qs}")


if __name__ == "__main__":
    main()

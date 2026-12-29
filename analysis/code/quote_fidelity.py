"""Check whether each model's quoted evidence appears in the cited source.

    python analysis/code/quote_fidelity.py

Every verdict carries an evidence field that the prompt asks the model to quote from the source.
Each quote is compared with the full text of that source as ingested, so the check tests whether the
words exist in the paper, not whether the model chose the right passage. A quote is split at
ellipses, and pieces shorter than six words are skipped. The score is the share of the quote's
four-word sequences found in the source, ignoring case, punctuation and line-break hyphens, because
PDF extraction breaks exact matches. A share of at least 0.9 counts as verbatim and at least 0.5 as
broken.

Needs the evidence column and the index of source texts, neither of which is in the public release
(they contain copyrighted text), and the packages in requirements-pipeline.txt.
Writes analysis/build/quote_fidelity.csv.
"""
import collections
import csv
import re
import sys
import unicodedata

from common import BUILD, ROOT, read_csv

INDEX = ROOT / "study/chroma_scout"
SEQUENCE_LENGTH = 4
MIN_WORDS = 6
VERBATIM, BROKEN = 0.9, 0.5
NO_EVIDENCE = ("", "none found", "none", "n/a")


def require_source_text(columns, *needed):
    """Exit with an explanation if the withheld text is not available."""
    missing = [c for c in needed if c not in columns]
    if missing or not INDEX.exists():
        sys.exit("This analysis needs the source index (study/chroma_scout) and the run columns "
                 f"{', '.join(needed)}, which are withheld from the public release because they "
                 "contain copyrighted text.")


def words(text):
    """Lower-case words, with words hyphenated across a line break rejoined."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return re.findall(r"[a-z0-9]+", text)


def shingles(tokens):
    """The set of four-word sequences in a list of words."""
    return {tuple(tokens[i:i + SEQUENCE_LENGTH])
            for i in range(len(tokens) - SEQUENCE_LENGTH + 1)}


def pieces(evidence):
    """The quoted pieces of an evidence field long enough to check, as lists of words."""
    quoted = re.findall(r'["\u201c]([^"\u201d]{8,})["\u201d]', evidence) or [evidence]
    parts = [words(part) for quote in quoted
             for part in re.split(r"\.\.\.|\u2026|\[\s*\.\.\.\s*\]", quote)]
    return [part for part in parts if len(part) >= MIN_WORDS]


class SourceTexts:
    """Four-word sequences of each source, read from the index once."""

    def __init__(self):
        import chromadb  # only needed when the source index is available

        self.client = chromadb.PersistentClient(path=str(INDEX))
        self.cache = {}

    def get(self, manuscript, source):
        name = manuscript.split("-")[0].lower() + "_scout"
        if (name, source) not in self.cache:
            chunks = self.client.get_collection(name).get(where={"source": source},
                                                          include=["documents"])["documents"]
            self.cache[name, source] = set().union(*(shingles(words(c)) for c in chunks))
        return self.cache[name, source]


def check_quote(row, sources):
    """Return (status, share of the quote found, number of pieces) for one verdict."""
    evidence = (row["evidence"] or "").strip()
    parts = [] if evidence.lower() in NO_EVIDENCE else pieces(evidence)
    if not parts or not row["matched_source"]:
        return "no quote", 0, len(parts)
    quote = set().union(*(shingles(p) for p in parts))
    share = len(quote & sources.get(row["manuscript"], row["matched_source"])) / len(quote)
    status = "verbatim" if share >= VERBATIM else "broken" if share >= BROKEN else "not found"
    return status, round(share, 3), len(parts)


def main():
    csv.field_size_limit(10**9)
    paths = sorted((BUILD / "cells").glob("*.csv"))
    require_source_text(read_csv(paths[0])[0], "evidence", "matched_source")
    sources = SourceTexts()
    rows, counts = [], collections.defaultdict(collections.Counter)
    for path in paths:
        tier, run, model = path.stem.split("__")[:3]
        for row in read_csv(path):
            status, share, n_pieces = check_quote(row, sources)
            rows.append({"cell": path.stem, "tier": tier, "run": run, "model": model,
                         "manuscript": row["manuscript"], "pair_id": row["pair_id"],
                         "verdict": row["verdict"], "n_pieces": n_pieces, "coverage": share,
                         "status": status})
            if run == "run1":
                counts[tier, model][status] += 1

    out = BUILD / "quote_fidelity.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'model':<50} {'quoted':>7} {'verbatim':>9} {'broken':>7} {'not found':>10}")
    for (tier, model), count in sorted(counts.items()):
        quoted = sum(count.values()) - count["no quote"]
        shares = [count[s] / quoted if quoted else 0 for s in ("verbatim", "broken", "not found")]
        print(f"{tier + ' ' + model:<50} {quoted:>7} {shares[0]:>9.1%} {shares[1]:>7.1%} "
              f"{shares[2]:>10.1%}")
    print("wrote", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

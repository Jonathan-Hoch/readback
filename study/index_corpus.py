"""Index the corpus PDFs by the DOIs printed on their first pages.

    python study/index_corpus.py

Reads every PDF in study/corpus_pdfs. File names are not reliable keys, because they depend on where
a file came from. Writes two maps and prints source coverage for each manuscript:

  study/corpus_doi_index.csv    pdf, doi: every DOI found in every PDF. prep_manuscript.py uses
                                this one; it is unfiltered so that it also serves manuscripts added
                                after the index was built.
  study/corpus_index.csv        pdf, doi, manuscripts: only the DOIs that a manuscript cites, with
                                one UNMATCHED row for each PDF that matches none.
"""
import csv
import os
import re
import sys
from collections import defaultdict

import fitz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import DEV, doi_to_manuscripts  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

CORPUS = "study/corpus_pdfs"
GENERAL_OUT = "study/corpus_doi_index.csv"
ASSOC_OUT = "study/corpus_index.csv"
DROP = set(DEV)  # reported separately and left out of the total
PAGES = 2  # the paper's own DOI is front matter; later pages add DOIs from the bibliography
DOI_RE = re.compile(r"10\.\d{4,}/[^\s\"'<>)\]}]+", re.I)
SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def doi_filename(doi):
    """Return the file name used for a PDF downloaded by DOI; must match prep_manuscript.py."""
    cleaned = SAFE.sub("_", doi.replace("/", "_")).strip("._")
    return (cleaned[:180] or "downloaded_paper") + ".pdf"


def pdf_dois(path):
    """Return the lowercased DOIs on the first PAGES pages, empty if the PDF is unreadable."""
    try:
        doc = fitz.open(path)
        text = "".join(doc[i].get_text() for i in range(min(PAGES, doc.page_count)))
        doc.close()
    except Exception as exc:
        print(f"  unreadable: {os.path.basename(path)} ({str(exc)[:60]})")
        return set()
    return {m.rstrip(".,;").lower() for m in DOI_RE.findall(text)}


def main():
    files = sorted(f for f in os.listdir(CORPUS) if f.lower().endswith(".pdf"))
    target = doi_to_manuscripts()

    general, assoc = [], []
    matched_targets, no_doi, stray = set(), 0, 0

    for i, name in enumerate(files, 1):
        if i % 50 == 0:
            print(f"  {i}/{len(files)}", flush=True)
        dois = pdf_dois(os.path.join(CORPUS, name))
        if not dois:
            no_doi += 1
        for d in sorted(dois):
            general.append({"pdf": name, "doi": d})

        hits = dois & set(target)
        if hits:
            for d in sorted(hits):
                matched_targets.add(d)
                assoc.append({"pdf": name, "doi": d,
                              "manuscripts": ";".join(sorted(target[d]))})
        else:
            stray += 1
            assoc.append({"pdf": name, "doi": "", "manuscripts": "UNMATCHED"})

    with open(GENERAL_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["pdf", "doi"])
        w.writeheader()
        w.writerows(general)
    with open(ASSOC_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["pdf", "doi", "manuscripts"])
        w.writeheader()
        w.writerows(assoc)

    print(f"\n{len(files)} PDFs -> {len(general)} (pdf, doi) rows in {GENERAL_OUT}")
    print(f"  {no_doi} PDF(s) had no extractable DOI (findable by filename only)")
    print(f"  {len(matched_targets)} distinct cited DOIs matched; {stray} file(s) match no "
          f"cited DOI -> {ASSOC_OUT}\n")

    # A cited paper counts as available if either lookup in prep_manuscript.py can find it: by the
    # DOI printed inside a PDF or by a file named after the DOI. Some PDFs have no extractable DOI,
    # so the first lookup alone undercounts.
    on_disk = {f.lower() for f in files}
    have, tot = defaultdict(int), defaultdict(int)
    for doi, mans in target.items():
        reachable = doi in matched_targets or doi_filename(doi).lower() in on_disk
        for m in mans:
            tot[m] += 1
            if reachable:
                have[m] += 1

    print(f"{'manuscript':20s} have/cited")
    th = tt = 0
    for m in sorted(tot):
        if m in DROP:
            print(f"{m:20s}  {have[m]:3d}/{tot[m]:<3d}  (dev set)")
            continue
        th += have[m]
        tt += tot[m]
        print(f"{m:20s}  {have[m]:3d}/{tot[m]:<3d}")
    if tt:
        print(f"{'TOTAL (frame)':20s}  {th:3d}/{tt:<3d}  ({th / tt * 100:.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

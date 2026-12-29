"""Copy a manuscript's cited PDFs into study/ingest/<name>/ as 'Surname-Year-rNN.pdf'.

    python study/prep_manuscript.py Gando-2018 study/newman/doi_reports_gando/resolved_dois.csv \
        --claims study/gando_claims.json

Inputs are a resolved-DOI CSV (ref_number, doi, ref_text), the PDFs in study/corpus_pdfs, and the
DOI index written by study/index_corpus.py. Any files already in the destination are deleted first.

The file name is the matching key: verify_citations.py links an in-text citation number to the file
whose name ends in that reference number. Surname and year come from the manuscript's own reference
map when --claims is given, then from Crossref, then from the printed reference text. A PDF is found
by its DOI-derived name or, failing that, by the DOI printed inside it. References with no PDF are
listed and left out.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
import unicodedata

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import MANUSCRIPT_DOI  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

CORPUS = "study/corpus_pdfs"
CONTENT_INDEX = "study/corpus_doi_index.csv"
CACHE = "study/crossref_authoryear_cache.json"
SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def doi_filename(doi):
    cleaned = SAFE.sub("_", doi.replace("/", "_")).strip("._")
    return (cleaned[:180] or "downloaded_paper") + ".pdf"


def ascii_surname(family):
    """Fold accents to their base letters (Å to A, ö to o), then keep only letters and hyphens."""
    folded = unicodedata.normalize("NFKD", family or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z-]", "", folded)


def load_cache():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    return {}


session = requests.Session()
session.headers.update(
    {"User-Agent": "readback/1.0 (mailto:" + os.environ.get("READBACK_MAILTO", "anonymous@example.org") + ")"})


def crossref_author_year(doi, cache, attempts=4):
    """Return [surname, year] from Crossref, or None.

    Transient failures are retried and only successes are cached, because a miss drops the source
    from the corpus and lowers the reported source coverage.
    """
    if doi in cache and cache[doi]:
        return cache[doi]
    for attempt in range(attempts):
        try:
            r = session.get(f"https://api.crossref.org/works/{doi}", timeout=30)
            if r.status_code == 200:
                m = r.json()["message"]
                authors = m.get("author") or []
                family = (authors[0].get("family") if authors else "") or ""
                parts = (m.get("issued") or m.get("published") or {}).get("date-parts") or [[None]]
                year = str(parts[0][0]) if parts and parts[0] and parts[0][0] else ""
                if family and year:
                    cache[doi] = [ascii_surname(family), year]
                    time.sleep(0.6)
                    return cache[doi]
                break  # the record has no usable author or year, so a retry cannot help
            if r.status_code == 404:
                break
        except Exception:
            pass
        time.sleep(2 ** attempt)
    time.sleep(0.6)
    return None


# A surname followed by initials, as in "Astrand PO, Rodahl K, ...". The pattern accepts only a
# Vancouver author list, so a reference that starts with its title is not named after its first
# word.
LEADING_AUTHOR = re.compile(r"^\s*([A-Z][a-zA-Z-]{2,})\s+[A-Z]{1,3}[,.]")


def crossref_year(doi, cache_years):
    """Return the publication year only, for works that Crossref lists without authors."""
    if doi in cache_years:
        return cache_years[doi]
    year = None
    try:
        r = session.get(f"https://api.crossref.org/works/{doi}", timeout=30)
        if r.status_code == 200:
            m = r.json()["message"]
            parts = (m.get("issued") or m.get("published") or {}).get("date-parts") or [[None]]
            if parts and parts[0] and parts[0][0]:
                year = str(parts[0][0])
    except Exception:
        pass
    time.sleep(0.6)
    cache_years[doi] = year
    return year


REF_MAP_ENTRY = re.compile(r"^\s*(.+?)\s+((?:19|20)\d{2})\s*$")


def load_reference_map(claims_path):
    """Map ref_number to (surname, year) from the reference_map that parse_claims.py writes."""
    if not claims_path or not os.path.exists(claims_path):
        return {}
    data = json.load(open(claims_path, encoding="utf-8"))
    out = {}
    for ref_no, author_year in (data.get("reference_map") or {}).items():
        m = REF_MAP_ENTRY.match(author_year or "")
        if not m:
            continue
        # verify_citations.py takes the first word as the surname, so "van Dijk 2010" becomes "van".
        surname = ascii_surname(m.group(1).split()[0])
        if surname:
            out[str(ref_no).strip()] = (surname, m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="Manuscript folder name, e.g. Gando-2018")
    ap.add_argument("resolved_csv", help="resolved-DOI CSV (ref_number, doi, ref_text)")
    ap.add_argument("--claims", default=None,
                    help="parse_claims.py output; its reference_map supplies the file names")
    args = ap.parse_args()
    name, resolved_csv = args.name, args.resolved_csv

    ref_map = load_reference_map(args.claims)
    if args.claims:
        print(f"  reference map: {len(ref_map)} usable entr(ies) from {args.claims}")

    dest = f"study/ingest/{name}"
    if os.path.isdir(dest):
        for f in os.listdir(dest):
            os.remove(os.path.join(dest, f))
    os.makedirs(dest, exist_ok=True)

    by_content = {}
    if os.path.exists(CONTENT_INDEX):
        for r in csv.DictReader(open(CONTENT_INDEX, encoding="utf-8")):
            by_content.setdefault(r["doi"].strip().lower(), r["pdf"])

    cache = load_cache()
    year_cache = {}
    rows = list(csv.DictReader(open(resolved_csv, encoding="utf-8")))
    copied, no_pdf, no_meta, seen = 0, [], [], set()
    self_cited, dup_ref = [], []
    from_map = 0

    self_doi = (MANUSCRIPT_DOI.get(name) or "").lower()
    seen_ref = set()
    for row in rows:
        doi = (row.get("doi") or "").strip().lower()
        ref_no = (row.get("ref_number") or "").strip() or "?"
        if not doi:
            continue
        # A manuscript cannot cite itself; see MANUSCRIPT_DOI in frame.py.
        if self_doi and doi == self_doi:
            self_cited.append((ref_no, doi))
            continue
        # A second row for the same reference number is a resolution disagreement. Keeping it could
        # file the wrong paper under this reference, so the first row wins.
        if ref_no in seen_ref:
            dup_ref.append((ref_no, doi))
            continue
        # DOIs are not deduplicated. A manuscript can cite one paper under two reference numbers,
        # and matching is by reference number, so each number needs its own file.
        seen.add(doi)
        seen_ref.add(ref_no)

        src = os.path.join(CORPUS, doi_filename(doi))
        if not os.path.exists(src):
            hit = by_content.get(doi)
            src = os.path.join(CORPUS, hit) if hit else None
        if not src or not os.path.exists(src):
            no_pdf.append((ref_no, doi))
            continue

        # First choice: the manuscript's own reference map.
        meta = ref_map.get(ref_no)
        if meta:
            from_map += 1
        else:
            meta = crossref_author_year(doi, cache)
        if not meta:
            # Crossref lists some works without authors (textbooks, society guidelines,
            # group-authored studies). Use the surname printed in the reference.
            m = LEADING_AUTHOR.match(row.get("ref_text") or "")
            year = crossref_year(doi, year_cache)
            if not (m and year):
                no_meta.append((ref_no, doi))
                continue
            meta = [ascii_surname(m.group(1)), year]
            print(f"    [r{ref_no}] no Crossref author -> using "
                  f"'{meta[0]} {meta[1]}' from ref text")
        family, year = meta[0], meta[1]   # cached entries may carry a third field
        shutil.copy2(src, os.path.join(dest, f"{family}-{year}-r{ref_no}.pdf"))
        copied += 1

    json.dump(cache, open(CACHE, "w", encoding="utf-8"))
    print(f"{name}: {len(seen)} unique resolved DOIs -> copied {copied} to {dest}")
    print(f"  named from reference map: {from_map}   from Crossref/ref text: {copied - from_map}")
    print(f"  no PDF in corpus: {len(no_pdf)}   no author/year at all: {len(no_meta)}")
    if self_cited:
        print(f"  dropped {len(self_cited)} ref(s) that resolved to the manuscript's own DOI:")
        for rn, d in self_cited:
            print(f"    [r{rn}] SELF-CITATION {d}")
    if dup_ref:
        print(f"  dropped {len(dup_ref)} duplicate ref_number row(s) (resolution disagreement):")
        for rn, d in dup_ref:
            print(f"    [r{rn}] duplicate  {d}")
    for ref_no, doi in no_pdf:
        print(f"    [r{ref_no}] no pdf   {doi}")
    for ref_no, doi in no_meta:
        print(f"    [r{ref_no}] no meta  {doi}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

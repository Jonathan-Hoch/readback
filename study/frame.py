"""The study frame: the manuscripts in the study and the file holding each one's cited DOIs.

Every script that needs to know which DOIs a manuscript cites imports it from here, so that all
coverage counts share one definition. Import only; there is no command line.

FRAME holds the seven study manuscripts. DEV holds the development manuscript, which is reported
separately and never enters the sample. Two screened manuscripts are absent by design:
Linder-2023 was excluded under the authorship rule and Metoki-2006 for having too few references.
"""
import csv
import os

# manuscript -> resolved-DOI CSV (columns: ref_number, doi, source, ref_text)
FRAME = {
    "Gando-2018":       "study/newman/doi_reports_gando/resolved_dois.csv",
    "Ainslie-2012":     "study/newman/doi_reports_ainslie/resolved_dois.csv",
    "Yousufuddin-2023": "study/newman/doi_reports_yousuf/resolved_dois.csv",
    "Babcock-2024":     "study/newman/reresolved/Babcock-2024_merged.csv",
    "Bommarito-2024":   "study/newman/reresolved/Bommarito-2024_merged.csv",
    "Greaney-2019":     "study/newman/reresolved/Greaney-2019_merged.csv",
    "Miyai-2002":       "study/newman/reresolved/Miyai-2002_merged.csv",
}

# Development manuscript: exercised by the pipeline, excluded from the sample.
DEV = {
    "Foster-2025": "study/newman/reresolved/Foster-2025/resolved_dois.csv",
}

# Each manuscript's own DOI. A reference must never resolve to it: text extracted from two-column
# PDFs can splice the running DOI into a reference string, and the verifier would then judge a claim
# against the paper that makes it.
MANUSCRIPT_DOI = {
    "Babcock-2024":     "10.1152/japplphysiol.00412.2024",
    "Bommarito-2024":   "10.1152/ajpheart.00441.2023",
    "Greaney-2019":     "10.1161/circresaha.118.313764",
    "Miyai-2002":       "",   # no DOI is printed on the article
    "Gando-2018":       "10.1038/s41440-018-0117-2",
    "Ainslie-2012":     "10.1152/japplphysiol.00463.2012",
    "Yousufuddin-2023": "10.1093/ajh/hpac106",
}


def cited_dois(resolved_csv):
    """Return the set of lowercased DOIs in a resolved-DOI CSV, empty if the file is absent."""
    if not os.path.exists(resolved_csv):
        return set()
    out = set()
    for r in csv.DictReader(open(resolved_csv, encoding="utf-8")):
        doi = (r.get("doi") or "").strip().lower()
        if doi:
            out.add(doi)
    return out


def doi_to_manuscripts(include_dev=True):
    """Map each cited DOI to the set of manuscripts that cite it."""
    mapping = {}
    sources = dict(FRAME)
    if include_dev:
        sources.update(DEV)
    for manuscript, path in sources.items():
        for doi in cited_dois(path):
            mapping.setdefault(doi, set()).add(manuscript)
    return mapping

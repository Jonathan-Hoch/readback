"""Tests of the rules by which prep_manuscript.py names and copies source PDFs.

The file name is the key that links a citation to its source, so a naming error is a wrong-source
error. The rules are in main(), so most tests run the script on a small temporary corpus.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "study"))

import prep_manuscript as pm  # noqa: E402
from frame import MANUSCRIPT_DOI  # noqa: E402

MANUSCRIPT = "Ainslie-2012"
SELF_DOI = MANUSCRIPT_DOI[MANUSCRIPT]


def _build(tmp_path, rows, ref_map, corpus_dois):
    """Set up a corpus, resolved-DOI CSV and claims file, run the script, return (names, stdout)."""
    (tmp_path / "study" / "corpus_pdfs").mkdir(parents=True)
    for doi in corpus_dois:
        (tmp_path / "study" / "corpus_pdfs" / pm.doi_filename(doi)).write_bytes(b"%PDF-1.4 test")

    csv_path = tmp_path / "study" / "res.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("ref_number,doi,ref_text\n")
        for ref, doi, text in rows:
            fh.write(f'{ref},{doi},"{text}"\n')

    claims = tmp_path / "study" / "claims.json"
    claims.write_text(json.dumps({"reference_map": ref_map, "claims": []}), encoding="utf-8")

    r = subprocess.run([sys.executable, str(REPO / "study" / "prep_manuscript.py"),
                        MANUSCRIPT, "study/res.csv", "--claims", "study/claims.json"],
                       cwd=tmp_path, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr
    dest = tmp_path / "study" / "ingest" / MANUSCRIPT
    return sorted(p.name for p in dest.glob("*.pdf")), r.stdout


def test_same_surname_year_get_distinct_files(tmp_path):
    """Papers with the same surname and year are told apart by reference number."""
    names, _ = _build(
        tmp_path,
        [("2", "10.1000/aaa", "Ainslie PN. Paper A."),
         ("5", "10.1000/bbb", "Ainslie PN. Paper B.")],
        {"2": "Ainslie 2008", "5": "Ainslie 2008"},
        ["10.1000/aaa", "10.1000/bbb"])
    assert names == ["Ainslie-2008-r2.pdf", "Ainslie-2008-r5.pdf"]


def test_one_paper_cited_twice_gets_a_file_per_reference(tmp_path):
    """One DOI under two reference numbers must give two files, because matching is by number."""
    names, _ = _build(
        tmp_path,
        [("11", "10.1000/ccc", "Manning WJ. Same paper."),
         ("51", "10.1000/ccc", "Manning WJ. Same paper.")],
        {"11": "Manning 2015", "51": "Manning 2015"},
        ["10.1000/ccc"])
    assert names == ["Manning-2015-r11.pdf", "Manning-2015-r51.pdf"]


def test_self_citation_is_dropped(tmp_path):
    """A reference that resolves to the manuscript itself would make verification circular."""
    names, out = _build(
        tmp_path,
        [("2", "10.1000/aaa", "Ainslie PN. Real reference."),
         ("41", SELF_DOI, "garbled self reference")],
        {"2": "Ainslie 2008", "41": "Ainslie 2012"},
        ["10.1000/aaa", SELF_DOI])
    assert names == ["Ainslie-2008-r2.pdf"]
    assert "SELF-CITATION" in out


def test_duplicate_reference_number_keeps_the_first_only(tmp_path):
    """A second DOI for one reference is a disagreement and must not replace the first."""
    names, out = _build(
        tmp_path,
        [("7", "10.1000/aaa", "Real reference."), ("7", "10.1000/bbb", "Garbled re-extraction.")],
        {"7": "Alpha 2001"},
        ["10.1000/aaa", "10.1000/bbb"])
    assert names == ["Alpha-2001-r7.pdf"]
    assert "duplicate" in out


def test_non_ascii_surname_is_transliterated_not_stripped(tmp_path):
    """Accented letters become their base letters, so that 'Åstrand' gives 'Astrand'."""
    names, _ = _build(tmp_path, [("16", "10.1000/aaa", "Astrand PO, Rodahl K.")],
                      {"16": "Åstrand 1954"}, ["10.1000/aaa"])
    assert names == ["Astrand-1954-r16.pdf"]


def test_missing_pdf_is_reported_not_substituted(tmp_path):
    """A reference with no PDF is reported and gets no file."""
    names, out = _build(tmp_path, [("9", "10.1000/zzz", "Nobody N. Missing paper.")],
                        {"9": "Nobody 2020"}, [])
    assert names == []
    assert "no pdf" in out


def test_reference_map_is_the_naming_authority(tmp_path):
    """Names come from the manuscript's reference map, so no Crossref lookup is needed."""
    _, out = _build(tmp_path, [("2", "10.1000/aaa", "Ainslie PN.")],
                    {"2": "Ainslie 2008"}, ["10.1000/aaa"])
    assert "named from reference map: 1" in out
    assert "from Crossref/ref text: 0" in out


def test_multiword_surname_uses_first_word_only(tmp_path):
    """verify_citations.py takes the first word as the surname, so the file name must too."""
    names, _ = _build(tmp_path, [("3", "10.1000/aaa", "van Dijk N.")],
                      {"3": "van Dijk 2010"}, ["10.1000/aaa"])
    assert names == ["van-2010-r3.pdf"]


def test_ascii_surname_folds_accents():
    assert pm.ascii_surname("Åstrand") == "Astrand"
    assert pm.ascii_surname("Ekelund") == "Ekelund"
    assert pm.ascii_surname("Muñoz") == "Munoz"


def test_load_reference_map_parses_author_year(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"reference_map": {
        "1": "Vallbo 1994", "2": "van Dijk 2010", "3": "not parseable"}}), encoding="utf-8")
    got = pm.load_reference_map(str(p))
    assert got["1"] == ("Vallbo", "1994")
    assert got["2"] == ("van", "2010")
    assert "3" not in got


def test_every_frame_manuscript_declares_its_own_doi():
    """A manuscript missing from MANUSCRIPT_DOI would lose the self-citation check."""
    from frame import FRAME
    assert set(FRAME) == set(MANUSCRIPT_DOI), "frame and MANUSCRIPT_DOI disagree"

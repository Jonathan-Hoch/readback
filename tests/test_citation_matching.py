"""Tests of the link from an in-text citation to its source file.

A numeric citation is the reference number, and source file names end in '-rNN', so matching is
exact. A wrong link gives a plausible verdict on the wrong paper, so there is no fallback to surname
and year. The source lists below are taken from the study's manuscripts.
"""
import pytest

import verify_citations as vc


# Two Tzeng 2011 papers and two Ainslie 2008 papers in one reference list.
AINSLIE = ["Ainslie-2008-r2", "Ainslie-2008-r5", "Cassaglia-2009-r10", "Fan-2010-r12",
           "Giller-1990-r17", "Tzeng-2011-r43", "Tzeng-2011-r44"]
# Two Brooks 2018 papers with adjacent DOIs.
GREANEY = ["Brooks-2018-r17", "Brooks-2018-r45"]
# 'de' is a substring of many surnames, and r11 and r51 are one paper cited twice.
YOUSUF = ["Manning-2015-r11", "Manning-2015-r51", "Toyoda-2006-r30", "Toyoda-2006-r31",
          "Yousufuddin-2017-r23", "Yousufuddin-2017-r24", "de-2019-r57"]


def test_numeric_citation_picks_its_own_reference():
    """Citations 43 and 44 share a surname and year and must resolve to different files."""
    assert vc.match_citation_to_source("Tzeng 2011", AINSLIE, ref_no="44") == ["Tzeng-2011-r44"]
    assert vc.match_citation_to_source("Tzeng 2011", AINSLIE, ref_no="43") == ["Tzeng-2011-r43"]


def test_same_surname_and_year_never_collapses():
    assert vc.match_citation_to_source("Ainslie 2008", AINSLIE, ref_no="5") == ["Ainslie-2008-r5"]
    assert vc.match_citation_to_source("Ainslie 2008", AINSLIE, ref_no="2") == ["Ainslie-2008-r2"]


def test_adjacent_doi_papers_stay_separate():
    assert vc.match_citation_to_source("Brooks 2018", GREANEY, ref_no="45") == ["Brooks-2018-r45"]


def test_unresolved_reference_returns_nothing_not_a_neighbour():
    """A reference with no file must match nothing, even if surname and year match another file.

    A substitute would be judged as the cited source and would raise the reported source coverage.
    """
    assert vc.match_citation_to_source("Vlachopoulos 2010", ["Vlachopoulos-2010-r16"],
                                       ref_no="14") == []
    assert vc.match_citation_to_source("Nobody 2020", AINSLIE, ref_no="99") == []


def test_substring_surname_does_not_match():
    """Only the reference number decides, whatever the surname."""
    assert vc.match_citation_to_source("de Havenon 2019", YOUSUF, ref_no="10") == []
    assert vc.match_citation_to_source("de Havenon 2019", YOUSUF, ref_no="57") == ["de-2019-r57"]


def test_garbled_reference_number_is_unreachable():
    """Numbers misread from a DOI string, such as r1999, must not match a real citation."""
    sources = ["MacDonald-1999-r1999", "Zhai-2021-r2021"]
    assert vc.match_citation_to_source("MacDonald 1999", sources, ref_no="55") == []


def test_one_paper_cited_under_two_numbers_resolves_both():
    """prep_manuscript.py writes one file per reference number, so both citations find a source."""
    assert vc.match_citation_to_source("Manning 2015", YOUSUF, ref_no="11") == ["Manning-2015-r11"]
    assert vc.match_citation_to_source("Manning 2015", YOUSUF, ref_no="51") == ["Manning-2015-r51"]


def test_non_numeric_citation_is_refused_not_guessed():
    """Only Vancouver-numbered references are supported; other styles must raise an error."""
    with pytest.raises(ValueError, match="Vancouver"):
        vc.match_citation_to_source("Tzeng 2011", AINSLIE, ref_no="")


def test_matching_is_never_ambiguous_for_a_numeric_citation():
    """Each reference number in a source list must match exactly one file."""
    for src in (AINSLIE, GREANEY, YOUSUF):
        for ref in {s.rsplit("-r", 1)[1] for s in src}:
            assert len(vc.match_citation_to_source("Any 2000", src, ref_no=ref)) == 1


def test_citation_is_stripped_of_brackets():
    assert vc.match_citation_to_source("Tzeng 2011", AINSLIE, ref_no="(44)") == ["Tzeng-2011-r44"]
    assert vc.match_citation_to_source("Tzeng 2011", AINSLIE, ref_no="[44]") == ["Tzeng-2011-r44"]


def test_reference_number_is_not_a_prefix_match():
    """Reference 4 must not match r43 or r44."""
    assert vc.match_citation_to_source("Any 2000", AINSLIE, ref_no="4") == []


def test_resolve_citation_maps_number_to_author_year():
    ref_map = {"44": "Tzeng 2011", "5": "Ainslie 2008"}
    assert vc.resolve_citation("44", ref_map) == "Tzeng 2011"
    assert vc.resolve_citation("(5)", ref_map) == "Ainslie 2008"
    assert vc.resolve_citation("99", ref_map) == "99"      # unknown numbers pass through


def test_normalize_author_year():
    assert vc.normalize_author_year("Vallbo 1994") == ("vallbo", "1994")
    assert vc.normalize_author_year("Vallbo et al. 1994") == ("vallbo", "1994")
    assert vc.normalize_author_year("no year here") is None


def test_write_gate_refuses_a_wrong_linkage():
    """Results that link a citation to the wrong source must not be written."""
    good = [{"claim_id": "int001", "citation": "44", "matched_source": "Tzeng-2011-r44"}]
    vc._assert_linkage(good)          # must not raise

    bad = [{"claim_id": "int001", "citation": "44", "matched_source": "Tzeng-2011-r43"}]
    with pytest.raises(RuntimeError, match="REFUSING TO WRITE"):
        vc._assert_linkage(bad)


def test_write_gate_ignores_unscored_rows():
    """Rows that are out of scope or not in the corpus have no source and must pass."""
    vc._assert_linkage([
        {"claim_id": "a", "citation": "Fig. 1", "matched_source": ""},
        {"claim_id": "b", "citation": "12", "matched_source": ""},
    ])


def test_matcher_version_is_part_of_the_run_signature():
    """A checkpoint made under a different matching rule must not be resumed.

    Otherwise one report could mix sources chosen by two rules.
    """
    assert vc.MATCHER_VERSION >= 2
    assert vc._run_signature().get("matcher") == vc.MATCHER_VERSION

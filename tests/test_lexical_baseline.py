"""Tests of the lexical baseline in baselines.py.

This baseline scores a pair from word overlap, numbers and direction words, with no model, so its
output must be a pure function of its input text.
"""
import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import baselines as B  # noqa: E402


def ch(*texts):
    """Return chunks in the shape that query.retrieve returns."""
    return [{"text": t} for t in texts]


# A passage that reports an increase and also contains an unrelated negated direction word.
PASSAGE_WITH_STRAY_NEGATION = (
    "Muscle sympathetic nerve activity increased markedly during the cold pressor test "
    "in every participant. Heart rate did not increase in the older group, and no "
    "reduction in stroke volume was observed at any time point."
)


# Determinism

def test_identical_input_gives_identical_score():
    claim = "Sympathetic nerve activity increased during the cold pressor test."
    chunks = ch(PASSAGE_WITH_STRAY_NEGATION)
    seen = {B.score_lexical(claim, chunks, "atoms") for _ in range(200)}
    assert len(seen) == 1, f"not deterministic: {seen}"


def test_score_is_invariant_to_passage_order():
    """The passages are treated as one bag of words, so retrieval order must not matter."""
    claim = "Blood pressure fell by 12 mmHg after 8 weeks of training."
    a = ch("After 8 weeks, systolic pressure fell by 12 mmHg.", "Participants trained.",
           "No adverse events occurred.")
    b = ch(a[2]["text"], a[0]["text"], a[1]["text"])
    assert B.score_lexical(claim, a, "atoms")[0] == B.score_lexical(claim, b, "atoms")[0]


def test_score_is_bounded():
    cases = [
        ("Blood pressure increased.", ch("Blood pressure increased.")),
        ("Nothing in common here.", ch("Entirely unrelated text about geology.")),
        ("", ch("Some passage.")),
    ]
    for claim, chunks in cases:
        s, _ = B.score_lexical(claim, chunks, "atoms")
        assert 0.0 <= s <= 1.0, f"{s} out of range for {claim!r}"


# The stemmer

@pytest.mark.parametrize("group", [
    ("nerve", "nerves"),
    ("increase", "increased", "increases", "increasing"),
    ("decrease", "decreased", "decreases", "decreasing"),
    ("reduce", "reduced", "reduces", "reduction", "reductions"),
    ("attenuate", "attenuated", "attenuation"),
    ("elevate", "elevated", "elevation"),
    ("augment", "augmented", "augmentation"),
    ("impair", "impaired", "impairment"),
    ("artery", "arteries"),
    ("activity", "activities"),
    ("measure", "measured", "measurement", "measurements"),
    ("frequency", "frequencies"),
    ("vasodilation", "vasodilate", "vasodilated"),
])
def test_inflections_of_one_word_share_a_stem(group):
    stems = {B._stem(w) for w in group}
    assert len(stems) == 1, f"{group} split into {sorted(stems)}"


@pytest.mark.parametrize("word", ["act", "fact", "test", "flat", "data", "mean", "use"])
def test_short_words_survive_stemming(word):
    """The minimum stem length must protect short words from the 'at' and 'ct' rules."""
    assert B._stem(word) == word


def test_stem_takes_raw_tokens_only_and_is_not_idempotent():
    """_stem must be applied once to each raw token, because a second pass can change the result.

    The plural rule cannot tell a stem-final "s" from a plural "s", so a stem that ends in "s" would
    lose it. Stems with other endings are stable.
    """
    assert B._stem("increases") == "increas"
    assert B._stem("increas") == "increa"
    for w in ("elevation", "arteries", "measurements", "attenuated"):
        once = B._stem(w)
        assert B._stem(once) == once, f"{w} -> {once} -> {B._stem(once)}"


# Direction words and negation

def test_matching_direction_beats_reversed_direction():
    claim = "Muscle sympathetic nerve activity increased after the intervention."
    agrees = ch("Muscle sympathetic nerve activity increased after the intervention.")
    opposes = ch("Muscle sympathetic nerve activity decreased markedly after the "
                 "intervention, falling in every participant.")
    hi, ev_hi = B.score_lexical(claim, agrees, "atoms")
    lo, ev_lo = B.score_lexical(claim, opposes, "atoms")
    assert hi > lo, f"{ev_hi} did not beat {ev_lo}"
    assert "dir=up:match" in ev_hi
    assert "dir=up:opposite" in ev_lo


def test_passage_negation_does_not_zero_a_match():
    """A negated direction word about another variable must not cancel a match.

    Passages are long and often contain one somewhere, so negation is not judged over the whole
    text.
    """
    claim = "Sympathetic nerve activity increased during the cold pressor test."
    _, ev = B.score_lexical(claim, ch(PASSAGE_WITH_STRAY_NEGATION), "atoms")
    assert "dir=up:match" in ev, ev
    assert "negation-mismatch" not in ev, ev


def test_negated_claim_against_asserting_passage_is_a_mismatch():
    """A claim that denies what the passage reports must lose the direction component."""
    claim = "Cerebral blood flow did not increase during hypercapnia."
    chunks = ch("Cerebral blood flow increased substantially during hypercapnia in all "
                "subjects.")
    s, ev = B.score_lexical(claim, chunks, "atoms")
    assert "dir=not-up:negation-mismatch" in ev, ev
    assert s < 1.0, "a contradicted claim must not score a perfect 1.0"
    # Every content word matches, so overlap alone cannot detect the contradiction.
    assert B.score_lexical(claim, chunks, "overlap")[0] == 1.0


def test_negation_never_creates_a_match():
    """A denied increase must not be reported as the opposite of a decrease in the passage."""
    claim = "Blood pressure did not increase during the trial."
    chunks = ch("Blood pressure decreased during the trial.")
    _, ev = B.score_lexical(claim, chunks, "atoms")
    assert "dir=not-up:match" in ev  # no passage reports the denied increase
    assert "opposite" not in ev


# Numeric atoms

@pytest.mark.parametrize("text,expected", [
    ("the summit at 5,050 m", {"5050"}),
    ("a fall of 1.50 mmHg", {"1.5"}),
    ("8 weeks, 12 mmHg", {"8", "12"}),
])
def test_number_normalisation(text, expected):
    assert B._numbers(text) == expected


def test_absent_number_is_flagged_and_lowers_the_score():
    claim = "Training reduced systolic pressure by 12 mmHg over 8 weeks."
    present = ch("After 8 weeks of training, systolic pressure fell by 12 mmHg.")
    absent = ch("Training reduced systolic pressure over the intervention period.")
    hi, ev_hi = B.score_lexical(claim, present, "atoms")
    lo, ev_lo = B.score_lexical(claim, absent, "atoms")
    assert "num=2/2" in ev_hi
    assert "num_absent=" in ev_lo
    assert hi > lo


# Known limitation

def test_topical_overlap_overrates_an_unsupported_citation():
    """Word overlap rates an on-topic source highly even if it does not show the claimed result.

    The number and direction components must lower that score.
    """
    claim = ("Inspiratory muscle strength training lowers blood pressure in type 1 "
             "diabetes.")
    chunks = ch("Inspiratory muscle strength training is a time-efficient intervention. "
                "Blood pressure was measured in all participants with type 1 diabetes. "
                "Blood pressure responses to inspiratory muscle strength training in "
                "type 1 diabetes remain unstudied.")
    overlap, _ = B.score_lexical(claim, chunks, "overlap")
    atoms, ev = B.score_lexical(claim, chunks, "atoms")
    assert overlap > 0.8, "this example should have high overlap"
    assert atoms < overlap, f"atoms did not discount it: {ev}"


# Scores on disk

LEXICAL_DIR = REPO / "study" / "baseline_lexical"


@pytest.mark.skipif(not LEXICAL_DIR.is_dir(), reason="study/baseline_lexical not present")
def test_written_scores_are_in_range_and_carry_evidence():
    seen = 0
    for path in sorted(LEXICAL_DIR.glob("*_lexical.csv")):
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                assert row["model"] == "baseline:lexical"
                if row["score"] == "":
                    continue
                seen += 1
                v = float(row["score"])
                assert 0.0 <= v <= 1.0, f"{path.name}: score {v}"
                assert row["evidence"].startswith("lex="), \
                    f"{path.name}: evidence not written: {row['evidence']!r}"
    assert seen > 0, "no scored rows found"


@pytest.mark.skipif(not LEXICAL_DIR.is_dir(), reason="study/baseline_lexical not present")
def test_verdict_column_is_blank_without_a_threshold():
    """A run without a threshold must leave the verdict blank.

    eval_harness.load() skips blank verdicts, which keeps such a run out of the label-based metrics.
    """
    for path in sorted(LEXICAL_DIR.glob("*_lexical.csv")):
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if "THRESHOLD" in row["notes"] or "threshold" in row["notes"]:
                    pytest.skip(f"{path.name} was written with a threshold")
                assert row["verdict"] == "", f"{path.name} carries a verdict"

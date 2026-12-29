"""Tests of the pair keys and non-response handling in eval_harness.py.

pair_id is unique only within a manuscript: the 117 sampled pairs have 108 distinct ids. The
manuscript must therefore be part of every key, and a repeated key must be an error, because a
silent merge would also combine pairs with different sampling weights.
"""
import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import eval_harness as eh  # noqa: E402


# manuscript_key

@pytest.mark.parametrize("value,expected", [
    ("Ainslie-2012", "ainslie"),
    ("ainslie", "ainslie"),
    ("ainslie.csv", "ainslie"),
    ("Miyai-2002", "miyai"),
    ("yousufuddin_cosine", "yousufuddin"),   # stem of a baseline file name
    ("  Greaney-2019  ", "greaney"),
    ("", ""),
])
def test_manuscript_key_normalises_every_spelling(value, expected):
    """The files spell a manuscript in several ways, and all must give one key."""
    assert eh.manuscript_key(value) == expected


def test_frame_surnames_are_distinct():
    """manuscript_key keeps only the surname, so surnames must be unique in the frame."""
    sys.path.insert(0, str(REPO / "study"))
    from frame import FRAME

    keys = [eh.manuscript_key(m) for m in FRAME]
    assert len(keys) == len(set(keys)), f"surname collision in the frame: {sorted(keys)}"


# pair_key

def test_same_pair_id_in_two_manuscripts_gets_two_keys():
    a = {"manuscript": "Ainslie-2012", "pair_id": "dis017.1", "citation": "39"}
    b = {"manuscript": "Miyai-2002", "pair_id": "dis017.1", "citation": "20"}
    assert eh.pair_key(a) != eh.pair_key(b)


def test_same_pair_in_two_files_gets_one_key():
    """The manuscript may come from a column or from the file name."""
    gold = {"manuscript": "Ainslie-2012", "pair_id": "dis017.1", "verdict": "Fully"}
    model = {"pair_id": "dis017.1", "verdict": "Fully"}          # no manuscript column
    assert eh.pair_key(gold) == eh.pair_key(model, manuscript="ainslie.csv")


def test_row_manuscript_beats_the_fallback():
    """A row's own manuscript takes precedence over the file name."""
    row = {"manuscript": "Miyai-2002", "pair_id": "dis017.1"}
    assert eh.pair_key(row, manuscript="ainslie") == eh.pair_key(row)


def test_composite_key_also_carries_the_manuscript():
    """Section and citation number repeat across manuscripts, so the fallback key needs it too."""
    a = {"manuscript": "Ainslie-2012", "section": "Discussion", "citation": "12", "claim": "X."}
    b = {"manuscript": "Gando-2018", "section": "Discussion", "citation": "12", "claim": "X."}
    assert eh.pair_key(a, use_pair_id=False) != eh.pair_key(b, use_pair_id=False)


# load()

def _write(path, rows, cols):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def test_load_rejects_a_concatenated_file_with_colliding_pair_ids(tmp_path):
    """Repeated ids with no manuscript column must stop the run."""
    p = tmp_path / "all_panel.csv"
    _write(p, [
        {"pair_id": "dis017.1", "verdict": "Fully substantiated"},
        {"pair_id": "dis017.1", "verdict": "Unsubstantiated"},
    ], ["pair_id", "verdict"])
    with pytest.raises(SystemExit) as exc:
        eh.load(p, None, None)
    assert "duplicate pair key" in str(exc.value)


def test_load_keeps_colliding_pair_ids_apart_when_the_manuscript_is_present(tmp_path):
    p = tmp_path / "all_panel.csv"
    _write(p, [
        {"manuscript": "Ainslie-2012", "pair_id": "dis017.1", "verdict": "Fully substantiated"},
        {"manuscript": "Miyai-2002", "pair_id": "dis017.1", "verdict": "Unsubstantiated"},
    ], ["manuscript", "pair_id", "verdict"])
    assert len(eh.load(p, None, None)) == 2


def test_load_still_skips_unadjudicated_rows(tmp_path):
    """Blank and Unparsed rows are dropped before the duplicate check."""
    p = tmp_path / "ainslie.csv"
    _write(p, [
        {"pair_id": "dis017.1", "verdict": "Unparsed"},
        {"pair_id": "dis017.1", "verdict": "Fully substantiated"},
    ], ["pair_id", "verdict"])
    assert len(eh.load(p, None, None)) == 1


# Non-response
#
# --nonresponse drop is primary and --nonresponse score is secondary. The choice was fixed before
# any expert label was scored.

def test_drop_arm_excludes_an_unanswered_pair(tmp_path):
    """By default a refusal is missing data and reduces N."""
    p = tmp_path / "ainslie.csv"
    _write(p, [
        {"pair_id": "dis017.1", "verdict": "Fully substantiated", "done_reason": "stop"},
        {"pair_id": "dis017.2", "verdict": "Unparsed", "done_reason": "refusal"},
    ], ["pair_id", "verdict", "done_reason"])
    loaded = eh.load(p, None, None)
    assert len(loaded) == 1
    assert eh.NONRESPONSE not in {v["verdict"] for v in loaded.values()}


def test_score_arm_keeps_an_unanswered_pair_as_a_failed_check(tmp_path):
    """The secondary analysis keeps the row with a label that cannot match an expert verdict."""
    p = tmp_path / "ainslie.csv"
    _write(p, [
        {"pair_id": "dis017.1", "verdict": "Fully substantiated", "done_reason": "stop"},
        {"pair_id": "dis017.2", "verdict": "Unparsed", "done_reason": "refusal"},
        {"pair_id": "dis017.3", "verdict": "", "done_reason": "length"},
    ], ["pair_id", "verdict", "done_reason"])
    loaded = eh.load(p, None, None, nonresponse=True)
    assert len(loaded) == 3
    assert sum(1 for v in loaded.values() if v["verdict"] == eh.NONRESPONSE) == 2
    # The label must differ from every label in the taxonomies.
    for name, m in eh.TAXONOMY_MAPS.items():
        assert eh.NONRESPONSE not in set(m.values()), name


def test_score_arm_still_drops_a_source_that_is_not_in_the_corpus(tmp_path):
    """A missing source is the same for every model, so it is not a model failure."""
    p = tmp_path / "ainslie.csv"
    _write(p, [
        {"pair_id": "dis017.1", "verdict": "Source not in corpus", "in_corpus": "False"},
        {"pair_id": "dis017.2", "verdict": "Unparsed", "in_corpus": "True"},
    ], ["pair_id", "verdict", "in_corpus"])
    loaded = eh.load(p, None, None, nonresponse=True)
    assert len(loaded) == 1
    assert next(iter(loaded.values()))["verdict"] == eh.NONRESPONSE


def test_macro_f1_ignores_the_nonresponse_class():
    """A class with no expert labels would otherwise lower macro-F1 for every model."""
    real = {
        "Fully substantiated": {"f1": 0.8, "support": 10},
        "Unsubstantiated": {"f1": 0.6, "support": 10},
    }
    with_nr = dict(real, **{eh.NONRESPONSE: {"f1": 0.0, "support": 0}})
    assert eh.macro_f1_of(real) == pytest.approx(0.7)
    assert eh.macro_f1_of(with_nr) == pytest.approx(0.7)


def test_the_two_arms_can_rank_two_models_differently(tmp_path):
    """The treatment of non-response can reverse the ranking of two models.

    Model A answers every pair and gets 6 of 10 right. Model B answers 5 and gets all of them right.
    B is better if its refusals are dropped (100% against 60%) and worse if they count as failures
    (50% against 60%).
    """
    cols = ["manuscript", "pair_id", "verdict"]
    ids = [f"dis{i:03d}.1" for i in range(10)]
    gold = tmp_path / "gold.csv"
    _write(gold, [{"manuscript": "Ainslie-2012", "pair_id": i,
                   "verdict": "Fully substantiated"} for i in ids], cols)
    a = tmp_path / "model_a.csv"
    _write(a, [{"manuscript": "Ainslie-2012", "pair_id": i,
                "verdict": "Fully substantiated" if n < 6 else "Unsubstantiated"}
               for n, i in enumerate(ids)], cols)
    b = tmp_path / "model_b.csv"
    _write(b, [{"manuscript": "Ainslie-2012", "pair_id": i,
                "verdict": "Fully substantiated" if n < 5 else "Unparsed"}
               for n, i in enumerate(ids)], cols)

    def acc(path, arm):
        g = eh.load(gold, None, None)
        m = eh.load(path, None, None, nonresponse=(arm == "score"))
        shared = [k for k in m if k in g]
        return sum(1 for k in shared if g[k]["verdict"] == m[k]["verdict"]) / len(shared)

    assert acc(b, "drop") > acc(a, "drop")      # refusals dropped
    assert acc(b, "score") < acc(a, "score")    # refusals counted as failures

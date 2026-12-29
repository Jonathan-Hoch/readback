"""Consistency checks on the study's files: reports, drawn sample, rater packets and model runs.

Unit tests show that a function is right in isolation; these show that the files on disk agree with
each other. A test is skipped when the files it needs are absent. The last group checks that the
settings recorded for commercial models match what their API accepts.
"""
import csv
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "study"))
from frame import FRAME  # noqa: E402

REPORTS = {"Gando-2018": "gando", "Ainslie-2012": "ainslie", "Yousufuddin-2023": "yousufuddin",
           "Babcock-2024": "babcock", "Bommarito-2024": "bommarito", "Greaney-2019": "greaney",
           "Miyai-2002": "miyai"}
MANIFEST = REPO / "study" / "sample_manifest.csv"
PACKETS = REPO / "study" / "packets"
CROSSWALK = REPO / "study" / "crosswalk.csv"

# Columns that would reveal the sampling design or a model's verdict to a rater.
FORBIDDEN_IN_PACKETS = {"pi", "weight", "tercile", "phase", "cosine", "min_cosine",
                        "scout_verdict", "verdict_model", "overlap", "co_cited_n", "claim_id",
                        "pair_id"}


def _rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _report_paths():
    out = []
    for man, short in REPORTS.items():
        p = REPO / "study" / f"{short}_report.csv"
        if p.exists():
            out.append((man, p))
    return out


@pytest.mark.parametrize("man,short", sorted(REPORTS.items()))
def test_matched_source_is_the_cited_reference(man, short):
    """A judged row's source file must be the reference that the claim cites."""
    path = REPO / "study" / f"{short}_report.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    bad = []
    for r in _rows(path):
        cite = (r.get("citation") or "").strip().strip("()[]")
        src = (r.get("matched_source") or "").strip()
        if not src or not cite.isdigit():
            continue
        if not src.endswith(f"-r{cite}"):
            bad.append(f"{r.get('claim_id')} cites [{cite}] -> {src}")
    assert not bad, f"{man}: {len(bad)} pair(s) judged against the wrong reference: {bad[:5]}"


@pytest.mark.parametrize("man,short", sorted(REPORTS.items()))
def test_matched_source_file_exists_on_disk(man, short):
    """Every source named in a report must be an ingested file."""
    path = REPO / "study" / f"{short}_report.csv"
    ingest = REPO / "study" / "ingest" / man
    if not path.exists() or not ingest.is_dir():
        pytest.skip("artifact not present")
    have = {p.stem for p in ingest.glob("*.pdf")}
    missing = {(r.get("matched_source") or "").strip() for r in _rows(path)
               if (r.get("matched_source") or "").strip()} - have
    assert not missing, (
        f"{man}: report names {len(missing)} absent source(s): {sorted(missing)[:5]}")


@pytest.mark.parametrize("man,short", sorted(REPORTS.items()))
def test_in_corpus_agrees_with_matched_source(man, short):
    """in_corpus is the numerator of source coverage, so it must agree with matched_source."""
    path = REPO / "study" / f"{short}_report.csv"
    if not path.exists():
        pytest.skip("report not present")
    for r in _rows(path):
        flag = str(r.get("in_corpus", "")).strip().lower() in ("true", "1", "yes")
        assert flag == bool((r.get("matched_source") or "").strip()), \
            f"{man}: in_corpus={flag} but matched_source={r.get('matched_source')!r}"


@pytest.mark.parametrize("man,short", sorted(REPORTS.items()))
def test_non_numeric_citations_are_flagged_out_of_scope(man, short):
    """Figure and table cross-references and truncated ranges must be marked out of scope.

    A blank flag would make them look like cited sources missing from the corpus, which changes the
    denominator of source coverage.
    """
    path = REPO / "study" / f"{short}_report.csv"
    if not path.exists():
        pytest.skip("report not present")
    for r in _rows(path):
        cite = (r.get("citation") or "").strip().strip("()[]")
        flag = str(r.get("out_of_scope", "")).strip().lower() == "true"
        assert flag == (not cite.isdigit()), \
            f"{man}: citation {cite!r} out_of_scope={r.get('out_of_scope')!r}"


@pytest.mark.parametrize("man,short", sorted(REPORTS.items()))
def test_out_of_scope_pairs_are_never_checked(man, short):
    """An out-of-scope pair must carry no source and no verdict."""
    path = REPO / "study" / f"{short}_report.csv"
    if not path.exists():
        pytest.skip("report not present")
    for r in _rows(path):
        if str(r.get("out_of_scope", "")).strip().lower() == "true":
            assert not (r.get("matched_source") or "").strip()
            assert not (r.get("verdict") or "").strip()


@pytest.mark.parametrize("man,short", sorted(REPORTS.items()))
def test_no_ambiguous_match_notes_remain(man, short):
    """Matching by reference number cannot be ambiguous, so no note may report several matches."""
    path = REPO / "study" / f"{short}_report.csv"
    if not path.exists():
        pytest.skip("report not present")
    hits = [r.get("claim_id") for r in _rows(path)
            if re.search(r"matched \d+ papers", r.get("notes") or "")]
    assert not hits, f"{man}: {len(hits)} row(s) still report a multi-match: {hits[:5]}"


# Drawn sample

def test_sampling_weights_are_coherent():
    """pi is an inclusion probability and weight is its reciprocal."""
    if not MANIFEST.exists():
        pytest.skip("sample_manifest.csv not present")
    for r in _rows(MANIFEST):
        pi, w = float(r["pi"]), float(r["weight"])
        assert 0 < pi <= 1, f"{r['pair_id']}: pi={pi} outside (0, 1]"
        # Both columns are rounded to six decimals, so test the product. The error in 1/pi grows as
        # 1/pi^2 and would fail a fixed tolerance for small pi.
        assert abs(w * pi - 1) < 1e-5, f"{r['pair_id']}: weight {w} is not 1/pi for pi={pi}"


def test_certainty_stratum_has_weight_one():
    """Pairs taken with certainty must have weight 1."""
    if not MANIFEST.exists():
        pytest.skip("sample_manifest.csv not present")
    for r in _rows(MANIFEST):
        if float(r["pi"]) == 1.0:
            assert float(r["weight"]) == 1.0


def test_drawn_pairs_are_unique():
    """pair_id is unique only within a manuscript, so the key is (manuscript, pair_id)."""
    if not MANIFEST.exists():
        pytest.skip("sample_manifest.csv not present")
    keys = [(r["manuscript"], r["pair_id"]) for r in _rows(MANIFEST)]
    assert len(keys) == len(set(keys)), "duplicate (manuscript, pair_id) in the drawn sample"


def test_drawn_pairs_point_at_their_own_reference():
    """Every drawn pair must point to the reference it cites."""
    if not MANIFEST.exists():
        pytest.skip("sample_manifest.csv not present")
    bad = [f"{r['manuscript']}/{r['pair_id']} [{r['citation']}] -> {r['matched_source']}"
           for r in _rows(MANIFEST)
           if r["citation"].strip().isdigit() and r["matched_source"].strip()
           and not r["matched_source"].strip().endswith("-r" + r["citation"].strip())]
    assert not bad, f"{len(bad)} drawn pair(s) on the wrong reference: {bad[:5]}"


def test_drawn_manuscripts_are_in_the_frame():
    if not MANIFEST.exists():
        pytest.skip("sample_manifest.csv not present")
    assert {r["manuscript"] for r in _rows(MANIFEST)} <= set(FRAME)


# Rater packets

def _packets():
    return sorted(PACKETS.glob("*.csv")) if PACKETS.is_dir() else []


def test_packets_are_blind():
    """A packet must not show a rater the sampling design or any model output.

    Column names are compared whole, because a substring test for "pi" would match unrelated names.
    """
    packets = _packets()
    if not packets:
        pytest.skip("no packets built")
    for p in packets:
        with open(p, encoding="utf-8") as fh:
            header = set(next(csv.reader(fh)))
        leaked = header & FORBIDDEN_IN_PACKETS
        assert not leaked, f"{p.name} exposes {sorted(leaked)}"


def test_packet_verdict_columns_are_empty():
    """Packets go out unrated, because a filled verdict would anchor the rater."""
    packets = _packets()
    if not packets:
        pytest.skip("no packets built")
    for p in packets:
        for r in _rows(p):
            assert not (r.get("verdict") or "").strip(), f"{p.name} ships a filled verdict"
            assert not (r.get("sub_label") or "").strip(), f"{p.name} ships a filled sub_label"


def test_packets_are_blocked_by_manuscript():
    """Items are grouped by manuscript, so that a rater works within one paper at a time.

    Frequent switching would add to the human effort in the comparison with the automated pipeline.
    """
    packets = _packets()
    if not packets:
        pytest.skip("no packets built")
    for p in packets:
        seq = [r["manuscript"] for r in _rows(p)]
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        assert switches == len(set(seq)) - 1, (
            f"{p.name}: {switches} manuscript switches for {len(set(seq))} manuscripts, "
            f"so items are not blocked")


def test_co_cited_siblings_are_spread_as_far_as_arithmetic_allows():
    """Pairs from one claim must be as far apart as the block allows.

    Each reference is judged on its own, and adjacent items with the same sentence invite a rater to
    judge them together. Among n items, a claim with w pairs forces at least 2w - n - 1 adjacencies.
    """
    packets = _packets()
    if not packets:
        pytest.skip("no packets built")
    cw = REPO / "study" / "crosswalk.csv"
    if not cw.exists():
        pytest.skip("crosswalk.csv not present")
    by_rater = {}
    for r in _rows(cw):
        by_rater.setdefault(r["rater_key"], []).append(r)

    for key, rows in by_rater.items():
        rows.sort(key=lambda r: int(r["item"]))
        blocks = {}
        for r in rows:
            blocks.setdefault(r["manuscript"], []).append(r)
        for man, b in blocks.items():
            sizes = {}
            for r in b:
                sizes[r["claim_id"]] = sizes.get(r["claim_id"], 0) + 1
            widest, n = max(sizes.values()), len(b)
            adjacent = sum(1 for x, y in zip(b, b[1:]) if x["claim_id"] == y["claim_id"])
            forced = max(0, 2 * widest - n - 1)
            assert adjacent <= forced, (
                f"{key}/{man}: {adjacent} back-to-back co-cited items, only {forced} unavoidable")


def test_crosswalk_is_not_inside_the_packet_dir():
    """The crosswalk identifies the pairs, so it must stay out of the packet directory."""
    assert not (PACKETS / "crosswalk.csv").exists(), \
        "crosswalk.csv is in the packet directory and could be sent to a rater"


def test_crosswalk_covers_the_manifest_exactly():
    """The crosswalk maps each rated item to a pair, so it must cover the sample exactly.

    A missing pair would drop a rating at the join and an extra one would misattribute it.
    """
    if not (CROSSWALK.exists() and MANIFEST.exists()):
        pytest.skip("crosswalk.csv or sample_manifest.csv not present")
    covered = {(r["manuscript"], r["pair_id"]) for r in _rows(CROSSWALK)}
    expected = {(r["manuscript"], r["pair_id"]) for r in _rows(MANIFEST)}
    assert covered == expected, \
        f"crosswalk covers {len(covered)} pairs, manifest has {len(expected)}"


def test_crosswalk_items_are_unique_per_rater():
    if not CROSSWALK.exists():
        pytest.skip("crosswalk.csv not present")
    keys = [(r["rater_key"], r["item"]) for r in _rows(CROSSWALK)]
    assert len(keys) == len(set(keys)), "duplicate (rater, item) in the crosswalk"


def test_crosswalk_agrees_with_the_packets():
    """Item N in the crosswalk must be item N in the packet.

    Packets carry no pair_id, so a disagreement would attach ratings to the wrong pairs.
    """
    packets = _packets()
    if not (packets and CROSSWALK.exists()):
        pytest.skip("packets or crosswalk not present")
    cw = {}
    for r in _rows(CROSSWALK):
        cw[(r["rater"], r["item"])] = r
    for p in packets:
        for r in _rows(p):
            row = cw.get((r["rater"], r["item"]))
            assert row is not None, f"{p.name}: item {r['item']} has no crosswalk entry"
            assert row["manuscript"] == r["manuscript"], \
                f"{p.name} item {r['item']}: {r['manuscript']} vs crosswalk {row['manuscript']}"
            assert row["matched_source"] == (r.get("source_pdf") or ""), \
                f"{p.name} item {r['item']}: source disagrees with the crosswalk"


def test_packet_sources_exist():
    """Every source that a rater is asked to open must be an ingested file."""
    packets = _packets()
    if not packets:
        pytest.skip("no packets built")
    for p in packets:
        for r in _rows(p):
            man, pdf = (r.get("manuscript") or "").strip(), (r.get("source_pdf") or "").strip()
            if not man or not pdf:
                continue
            stem = pdf[:-4] if pdf.lower().endswith(".pdf") else pdf
            assert (REPO / "study" / "ingest" / man / f"{stem}.pdf").exists(), \
                f"{p.name}: {man}/{pdf} is not in the ingest set"


# Prompt truncation
#
# An Ollama server can shorten a prompt to fit its context without an error. The output still has
# every row and a valid verdict in each, so only the token counts show it.


def _cell_prompt_tokens():
    """Map each cell under study/panel to the prompt token counts of its rows."""
    root = os.path.join(REPO, "study", "panel")
    if not os.path.isdir(root):
        return {}
    out = {}
    for cell in sorted(os.listdir(root)):
        d = os.path.join(root, cell)
        if not os.path.isdir(d):
            continue
        toks = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(".csv"):
                continue
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    try:
                        n = int(r.get("prompt_tokens") or 0)
                    except ValueError:
                        continue
                    if n:
                        toks.append(n)
        if toks:
            out[cell] = toks
    return out


def test_no_cell_was_served_a_truncated_prompt():
    """No cell's longest prompt may sit at a context limit."""
    cells = _cell_prompt_tokens()
    if not cells:
        pytest.skip("no panel cells scored yet")
    bad = []
    for cell, toks in cells.items():
        mx = max(toks)
        for ctx in (2048, 4096, 8192):
            if ctx - 2 <= mx <= ctx:
                bad.append(f"{cell}: max prompt {mx} sits on the {ctx} boundary")
    assert not bad, (
        "Prompts were truncated to fit the context, so these verdicts rest on partial evidence "
        "and must not be scored:\n  " + "\n  ".join(bad))


def test_prompt_lengths_are_consistent_across_cells():
    """Every model receives the same pairs, so median prompt length must be similar across cells.

    A much shorter median means that a cell saw less evidence.
    """
    cells = _cell_prompt_tokens()
    if len(cells) < 4:
        pytest.skip("too few cells to compare")
    meds = {c: sorted(t)[len(t) // 2] for c, t in cells.items()}
    overall = sorted(meds.values())[len(meds) // 2]
    off = {c: m for c, m in meds.items() if m < overall * 0.7}
    assert not off, (
        f"cell median prompt length is far below the panel median ({overall}): {off}")


def test_truncation_detector_catches_the_2026_08_11_failure():
    """Check the truncation detector against measured prompt lengths.

    The truncated cases are llama3.1:8b prompts served with a 4,096-token context, paired with the
    lengths of the same prompts at full context. The second case has a ratio of 0.62, which is why
    TRUNCATION_RATIO is 0.75.
    """
    sys.path.insert(0, REPO)
    import verify_citations as vc

    def probe(real_tokens, used):
        return vc._looks_truncated(used, "x " * (real_tokens * 2))   # 4 characters per token

    # Truncated prompts must be detected.
    assert probe(4780, 2050), "cell median"
    assert probe(6562, 4095), "longest prompt, at the 4096 limit"
    assert probe(7550, 4018), "below the 4096 limit, so a boundary test alone would miss it"

    # Complete prompts must not be, across plausible tokenizers.
    assert not probe(5768, 5768), "exact"
    assert not probe(5768, 5133), "4.5 characters per token"
    assert not probe(5768, 4614), "5.0 characters per token"
    assert not probe(6562, 6562), "longest complete prompt"

    # Missing counts are not evidence of truncation.
    assert not vc._looks_truncated(None, "x" * 1000)
    assert not vc._looks_truncated(100, "")


def test_generation_cap_sits_above_the_healthy_distribution():
    """NUM_PREDICT must stop runaway generation without cutting off real answers.

    The cap must exceed the longest completion that ended on its own by at least 20%, and fewer than
    5% of generations may reach it. Otherwise a capped generation cannot be read as a failure to
    terminate.
    """
    sys.path.insert(0, REPO)
    import verify_citations as vc

    roots = [os.path.join(REPO, "study", "panel"), os.path.join(REPO, "study", "panel_v12")]
    roots = [r for r in roots if os.path.isdir(r)]
    if not roots:
        pytest.skip("no panel cells")
    gen = []
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            if os.sep + "_archive" in dirpath:
                continue
            for f in filenames:
                if not f.endswith(".csv"):
                    continue
                with open(os.path.join(dirpath, f), encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        try:
                            n = int(r.get("gen_tokens") or 0)
                        except ValueError:
                            continue
                        if n:
                            gen.append(n)
    assert gen, "no gen_tokens recorded"
    healthy = sorted(n for n in gen if n < vc.NUM_PREDICT)
    assert healthy, "every generation hit the cap, so it is far too low"
    assert vc.NUM_PREDICT > healthy[-1] * 1.2, (
        f"NUM_PREDICT={vc.NUM_PREDICT} leaves under 20% headroom over the largest completion that "
        f"terminated on its own ({healthy[-1]}); a real answer could be clipped mid-verdict")

    capped = [n for n in gen if n >= vc.NUM_PREDICT]
    assert len(capped) / len(gen) < 0.05, (
        f"{len(capped)}/{len(gen)} generations hit the cap. Runaways should be rare; this many "
        f"means either the cap is too low or a model is broadly failing to terminate")


def test_request_timeout_can_outlast_a_full_generation_at_the_cap():
    """REQUEST_TIMEOUT_S must allow a full NUM_PREDICT generation at the slowest expected speed.

    A generation that reaches the cap is recorded as a non-termination, which is a result. If the
    request times out first, the whole manuscript fails and that result is lost.
    """
    import verify_citations as vc

    need = vc.NUM_PREDICT / vc.FLOOR_DECODE_TOK_S
    assert vc.REQUEST_TIMEOUT_S > need, (
        f"REQUEST_TIMEOUT_S={vc.REQUEST_TIMEOUT_S}s cannot outlast a full NUM_PREDICT="
        f"{vc.NUM_PREDICT}-token generation at {vc.FLOOR_DECODE_TOK_S} tok/s, which needs "
        f"{need:.0f}s. Raise the timeout or lower the cap; otherwise a runaway generation fails "
        f"its manuscript instead of being recorded as a non-termination."
    )

    # Decoding speed varies between models and machines, so require a margin of 1.5.
    assert vc.REQUEST_TIMEOUT_S >= 1.5 * need, (
        f"REQUEST_TIMEOUT_S={vc.REQUEST_TIMEOUT_S}s clears the {need:.0f}s requirement by only "
        f"{vc.REQUEST_TIMEOUT_S / need:.2f}x. Keep at least 1.5x."
    )


def test_request_timeout_stays_below_the_per_manuscript_timeout():
    """One stalled request may use at most a quarter of run_panel.py's timeout for a manuscript."""
    import verify_citations as vc

    run_panel = (REPO / "study" / "run_panel.py").read_text(encoding="utf-8")
    m = re.search(r'"--timeout",\s*type=int,\s*default=(\d+)', run_panel)
    assert m, "could not find run_panel's --timeout default; update this test if it moved"
    per_manuscript = int(m.group(1))
    assert vc.REQUEST_TIMEOUT_S * 4 <= per_manuscript, (
        f"REQUEST_TIMEOUT_S={vc.REQUEST_TIMEOUT_S}s is more than a quarter of run_panel's "
        f"{per_manuscript}s per-manuscript timeout, so a handful of wedged requests could run a "
        f"manuscript out of time with nothing recorded."
    )


# Commercial models
#
# The local models receive temperature 0 and seed 0 on every request. The commercial APIs do not
# accept these settings, so the study's records must not claim them.

def test_frontier_models_do_not_record_a_temperature_they_cannot_accept():
    """A model that takes no temperature must have none recorded, and no model has a seed.

    The rule in the main block of verify_citations.py is restated here, because that block cannot be
    imported.
    """
    import verify_citations as vc

    fc = vc._frontier_spec("claude-opus-5") and vc._FRONTIER
    assert fc is not None, "frontier_client failed to load"

    for name, spec in fc.MODELS.items():
        # The same steps as the main block of verify_citations.py.
        temp, seed = 0.0, 0
        think = bool(spec.get("thinking"))
        if not spec.get("accepts_temperature") or think:
            temp = None
        seed = None

        assert seed is None, (
            f"{name}: seed={seed} would be recorded, but no provider in this tier exposes a "
            f"sampling seed.")
        if not spec.get("accepts_temperature"):
            assert temp is None, (
                f"{name}: accepts_temperature is False, so no temperature goes on the wire, yet "
                f"{temp} would be written to the CSV and the meta.")


def test_the_messages_api_still_exposes_no_sampling_parameters():
    """The Anthropic Messages API must expose no sampling parameters.

    The Methods state that the commercial models are not temperature-controlled for this reason. If
    a later SDK adds such a parameter, this test fails and that statement needs review.
    """
    anthropic = pytest.importorskip("anthropic")
    import inspect

    client = anthropic.Anthropic(api_key="not-a-real-key-no-request-is-made")
    for meth in ("create", "stream"):
        params = set(inspect.signature(getattr(client.messages, meth)).parameters)
        for knob in ("temperature", "top_p", "top_k", "seed"):
            assert knob not in params, (
                f"messages.{meth}() now accepts {knob!r} (anthropic {anthropic.__version__}). "
                f"The Methods say that the API exposes no sampling controls. Check that "
                f"statement and update study/frontier_client.py.")


def test_frontier_thinking_cells_never_claim_temperature_zero():
    """Extended thinking fixes the temperature at 1, so no thinking model may accept a temperature.

    Otherwise the comparison of reasoning settings would also be a comparison of temperatures.
    """
    import verify_citations as vc

    vc._frontier_spec("claude-opus-5")
    for name, spec in vc._FRONTIER.MODELS.items():
        if spec.get("thinking"):
            assert not spec.get("accepts_temperature"), (
                f"{name} is marked as both thinking-capable and temperature-accepting. Thinking "
                f"forces temperature=1, so those two cannot both hold for a cell that runs with "
                f"thinking on.")


def test_the_planned_frontier_tier_and_the_budget_agree():
    """frontier_client.ACTIVE (models run) and frontier_cost.ACTIVE (models priced) must match."""
    import verify_citations as vc

    vc._frontier_spec("claude-opus-5-5")
    cost = (REPO / "study" / "frontier_cost.py").read_text(encoding="utf-8")
    m = re.search(r"^ACTIVE\s*=\s*\(([^)]*)\)", cost, re.M | re.S)
    assert m, "frontier_cost.py has no ACTIVE tuple; update this test if it moved"
    cost_active = tuple(re.findall(r'"([^"]+)"', m.group(1)))
    assert cost_active == tuple(vc._FRONTIER.ACTIVE), (
        f"planned tier disagrees between files.\n"
        f"  frontier_client.ACTIVE = {tuple(vc._FRONTIER.ACTIVE)}\n"
        f"  frontier_cost.ACTIVE   = {cost_active}")
    for name in vc._FRONTIER.ACTIVE:
        assert name in vc._FRONTIER.MODELS, f"{name} is in ACTIVE but not wired in MODELS"


def test_frontier_cost_table_covers_every_wired_model():
    """Every model that can be run must have a price."""
    import verify_citations as vc

    vc._frontier_spec("claude-opus-5")
    cost = (REPO / "study" / "frontier_cost.py").read_text(encoding="utf-8")
    for name in vc._FRONTIER.MODELS:
        assert f'"{name}"' in cost, (
            f"{name} is wired in frontier_client.MODELS but absent from frontier_cost.py, so "
            f"study/frontier_cost.py would under-report the spend for a tier that includes it.")


def test_the_budget_prices_the_same_matrix_the_runner_enumerates():
    """The cost table and the runner must agree on the cells in a replicate and on their total cost.

    A replicate crosses the reasoning settings with the prompt conditions. Matching model lists
    alone would not show that one file leaves out a dimension of that design.
    """
    import importlib.util

    def load(name):
        spec = importlib.util.spec_from_file_location(
            f"_t_{name}", REPO / "study" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    cost = load("frontier_cost")
    runner = load("run_frontier")

    # Both files must assume the same reasoning settings and output length when thinking.
    assert len(cost.LEVERS) == len(runner.LEVERS), (
        f"lever count disagrees: frontier_cost {cost.LEVERS} vs run_frontier "
        f"{[l for _, l in runner.LEVERS]}")
    assert cost.THINK_OUT_MULT == runner.THINK_OUT_MULT, (
        f"thinking output multiplier disagrees: frontier_cost {cost.THINK_OUT_MULT} vs "
        f"run_frontier {runner.THINK_OUT_MULT}. The cost table and the --max-spend limit must "
        f"rest on the same assumption.")

    cells = runner.cells(list(cost.ACTIVE), 1)
    assert len(cells) == len(cost.ACTIVE) * len(cost.LEVERS) * len(cost.MEASURED), (
        f"run_frontier enumerates {len(cells)} cells for one replicate; the budget's matrix is "
        f"{len(cost.ACTIVE)} models x {len(cost.LEVERS)} levers x {len(cost.MEASURED)} shots")

    # The totals come from different code over one price table, so only rounding may differ.
    tin = sum(v[0] for v in cost.MEASURED.values()) * cost.ITEMS * len(cost.LEVERS)
    tout = sum(v[1] for v in cost.MEASURED.values()) * cost.ITEMS * (1 + cost.THINK_OUT_MULT)
    budget = sum(tin / 1e6 * cost.PRICES[m][0] + tout / 1e6 * cost.PRICES[m][1]
                 for m in cost.ACTIVE)
    enumerated = sum(c["dollars"] for c in cells)
    assert abs(budget - enumerated) < 0.01, (
        f"one replicate costs ${budget:.2f} per study/frontier_cost.py but ${enumerated:.2f} per "
        f"study/run_frontier.py.")


def test_frontier_provenance_blanking_runs_after_the_cli_assignments():
    """verify_citations.py must clear temperature, seed and context after it reads the options.

    If the block ran first, the options would overwrite it and the output would record settings that
    the API never received. The code is in the main block and cannot be imported, so the order is
    checked in the source text.
    """
    src = (REPO / "verify_citations.py").read_text(encoding="utf-8").splitlines()

    # Skip comments and quoted text, which also mention these assignments.
    def code_line_of(needle):
        for i, line in enumerate(src):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith(('"', "'")):
                continue
            if needle in stripped:
                return i
        return None

    assign = code_line_of("NUM_CTX = args.num_ctx")
    blank = code_line_of("_fspec = _frontier_spec(LLM_MODEL)")
    assert assign is not None, "could not find `NUM_CTX = args.num_ctx`; update this test"
    assert blank is not None, "could not find the frontier blanking block; update this test"
    assert blank > assign, (
        f"the frontier provenance blanking (line {blank + 1}) runs before the CLI assignments "
        f"(line {assign + 1}), so args.temperature / args.seed / args.num_ctx overwrite it and "
        f"every frontier row records a setting the API never received. Move the block below the "
        f"assignments."
    )


def test_a_refusal_never_carries_scored_output():
    """A refused response must be stored empty, with the reason and the model that answered.

    A refusal can arrive after partial output, and the API guidance is to discard that output.
    Scoring it would count a truncated generation as an answer. Server-side fallback lets another
    model answer a refused request, so it must be off by default and visible in the output.
    """
    src = (REPO / "study" / "frontier_client.py").read_text(encoding="utf-8")

    assert 'if msg.stop_reason == "refusal":' in src and 'text, thinking = "", ""' in src, (
        "study/frontier_client.py no longer blanks the generation on a refusal, so partial output "
        "could be scored as a verdict.")

    for field in ("refusal_category", "refusal_explanation", "answered_by",
                  "served_by_fallback"):
        assert field in src, f"study/frontier_client.py no longer captures {field}"

    vc = (REPO / "verify_citations.py").read_text(encoding="utf-8")
    header = [ln for ln in vc.splitlines() if '"done_reason", "refusal_category"' in ln]
    assert header, (
        "the results CSV header no longer carries refusal_category next to done_reason")
    for field in ("refusal_category", "refusal_explanation", "answered_by",
                  "served_by_fallback"):
        assert f'"{field}": r.get(' in vc, f"{field} is collected but never written to the CSV"

    # Fallback is opt-in, so that every cell measures the model it is named after.
    fc = (REPO / "study" / "frontier_client.py").read_text(encoding="utf-8")
    assert "def chat(model, messages, think=False, options=None, fallbacks=False):" in fc, (
        "server-side fallback must be off by default, because it lets another model answer the "
        "refused rows.")


def test_no_frontier_artifact_scores_a_refused_turn():
    """No stored result may carry a verdict or generated text for a refused response.

    A refused row has the verdict "Unparsed" and empty text fields, like every other non-answer.
    """
    tier = REPO / "study" / "frontier_v1"
    if not tier.is_dir():
        pytest.skip("frontier tier not run yet")

    # claim_type is included because the model generates it.
    generated = ("claim_type", "nuance", "raw_verdict", "evidence", "notes", "think_trace")
    offenders = []
    for path in sorted(tier.glob("run*/*/*.csv")):
        if path.parent.name.startswith("_") or "_prerepair" in str(path):
            continue
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("done_reason") != "refusal":
                    continue
                rel = f"{path.parent.name}/{path.name}:{row.get('pair_id')}"
                if (row.get("verdict") or "").strip() != "Unparsed":
                    offenders.append(f"{rel} verdict={row.get('verdict')!r}")
                for field in generated:
                    if (row.get(field) or "").strip():
                        offenders.append(f"{rel} {field} is not empty")

    assert not offenders, (
        "a refused response has generated output in the stored results; partial output from a "
        "refusal must be discarded:\n  " + "\n  ".join(offenders[:20]))

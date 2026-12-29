"""Score claim-citation pairs with non-LLM baselines.

Reads a claims.json from parse_claims.py and writes a results CSV that eval_harness.py reads like
any model's. Citation matching and passage retrieval are the same calls verify_citations.py makes,
so a baseline sees the passages the language model saw and only the judging step differs.

Baselines:
    majority  Constant label; reads nothing.
    lexical   Share of the claim's content words found in the passages, averaged with agreement on
              its numbers and stated direction. Uses no model.
    cosine    Highest cosine similarity between the claim and a passage embedding.
    rerank    Highest cross-encoder relevance score over the passages.
    nli       Highest P(entailment) over the passages, from an MNLI classifier. Needs transformers
              and torch.

All but majority produce a continuous score. By default the verdict column is left blank and the
scores are evaluated without a threshold (AUROC and average precision). --threshold X applies a
fixed cutoff. --threshold oracle:<gold.csv> picks the cutoff that maximizes macro-F1 against the
gold labels themselves; the result is an optimistic upper bound and is marked as such in the
notes column.

Usage:
    python baselines.py claims.json --baseline cosine \\
        --chroma-dir data/chroma_db --collection my_corpus --output cosine.csv

    python baselines.py claims.json --baseline rerank \\
        --chroma-dir data/chroma_db --collection my_corpus \\
        --threshold oracle:gold.csv --output rerank.csv

    python baselines.py claims.json --baseline lexical --lexical-mode overlap \\
        --chroma-dir data/chroma_db --collection my_corpus --output lexical.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import chromadb
import ollama

sys.path.insert(0, str(Path(__file__).parent))

import config
import query
import rerank as rerank_mod
import verify_citations as vc
from config import EMBED_MODEL

# Labels of the two-level scheme, which the baselines assign directly.
SUBSTANTIATED = "Substantiated"
UNSUBSTANTIATED = "Unsubstantiated"

BASELINES = ("majority", "lexical", "cosine", "rerank", "nli")

# Default NLI checkpoint. On a 16-thread CPU, one batch of six 512-token passages takes about
# 2.3 s with roberta-large-mnli and 17 s with MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, which
# has similar MNLI accuracy. The faster cross-encoder/nli-distilroberta-base (0.4 s) is less
# accurate, and the comparison calls for a strong classical baseline.
DEFAULT_NLI_MODEL = "roberta-large-mnli"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def score_cosine(claim: str, chunks: list[dict]) -> float:
    """Return the highest cosine similarity between the claim and any retrieved passage.

    query.retrieve() returns the stored passage embeddings, so only the claim is embedded here.
    """
    claim_emb = ollama.embed(model=EMBED_MODEL, input=claim).embeddings[0]
    return max(cosine(claim_emb, c["embedding"]) for c in chunks)


def score_rerank(claim: str, chunks: list[dict]) -> float | None:
    """Return the highest cross-encoder relevance, or None if the reranker is unavailable."""
    scores = rerank_mod.score(claim, [c["text"] for c in chunks])
    return max(scores) if scores else None


_NLI = {}


def _nli_model(model_name: str):
    """Load the MNLI classifier once and cache it.

    torch and transformers are imported here so that the other baselines run without them.
    """
    if "mdl" not in _NLI:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            sys.exit("The nli baseline needs transformers + torch:\n"
                     "    pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                     "    pip install transformers sentencepiece\n"
                     "The CPU build is sufficient and leaves GPU memory to Ollama.\n"
                     "The other baselines need neither package.")

        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
        mdl.eval()
        # Label order differs between MNLI checkpoints, so read it from the model configuration.
        id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
        ent_idx = next((i for i, l in id2label.items() if "entail" in l), 0)
        _NLI.update({"tok": tok, "mdl": mdl, "ent": ent_idx})
    return _NLI


def score_nli(claim: str, chunks: list[dict], model_name: str) -> float:
    """Return the highest P(entailment), with each passage as premise and the claim as hypothesis.

    All passages are scored in one padded batch.
    """
    import torch

    n = _nli_model(model_name)
    tok, mdl, ent = n["tok"], n["mdl"], n["ent"]
    enc = tok([c["text"] for c in chunks], [claim] * len(chunks),
              return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        probs = torch.softmax(mdl(**enc).logits, dim=-1)
    return float(probs[:, ent].max())


def load_gold_labels(path: Path) -> tuple[dict[tuple, str], bool]:
    """Return ({pair key: gold verdict}, whether keys use pair_id).

    Keys are built with eval_harness.pair_key so that they match the later comparison.
    """
    import eval_harness

    use_pid = eval_harness._file_has_pair_id(path)
    gold = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            v = (row.get("verdict") or "").strip()
            if v.lower() in eval_harness._BLANKS:
                continue
            gold[eval_harness.pair_key(row, use_pid, path.stem)] = v
    return gold, use_pid


def _macro_f1(pairs: list[tuple[str, str]]) -> float:
    import eval_harness

    cls = eval_harness.prf1(pairs)
    return sum(c["f1"] for c in cls.values()) / len(cls) if cls else 0.0


def oracle_threshold(rows: list[dict], gold: dict[tuple, str],
                     use_pid: bool, manuscript: str = "") -> tuple[float, float, int]:
    """Return (threshold, macro_f1, n_matched) for the cutoff that maximizes macro-F1 on gold.

    The cutoff is fitted to the labels it is scored on, so the result is an upper bound. The rows
    have no manuscript column, so `manuscript` must name it for the keys to match the gold file.
    """
    import eval_harness

    scored = []
    for r in rows:
        if r["score"] is None:
            continue
        key = eval_harness.pair_key(r, use_pid, manuscript)
        if key in gold:
            scored.append((r["score"], _collapse(gold[key])))
    if not scored:
        return (float("nan"), float("nan"), 0)

    best = (float("nan"), -1.0)
    for cut, _ in scored:
        preds = [(g, SUBSTANTIATED if s >= cut else UNSUBSTANTIATED) for s, g in scored]
        f1 = _macro_f1(preds)
        if f1 > best[1]:
            best = (cut, f1)
    return (best[0], best[1], len(scored))


def _collapse(verdict: str) -> str:
    """Map a label from any scheme onto the two-level scheme, using the lenient collapse.

    Partially substantiated counts as substantiated here, as in TAXONOMY_MAPS["lancet2"], the
    sensitivity analysis. The primary outcome is the strict collapse, "lancet2strict".
    """
    import eval_harness

    return eval_harness.TAXONOMY_MAPS["lancet2"].get(verdict, verdict)


# Lexical baseline. The score is a pure function of the claim and the retrieved passages, so it
# can be reproduced exactly on any machine. Retrieval itself still depends on an embedding model.
# Words are not weighted by inverse document frequency, because the weights would depend on which
# other pairs are in the run.

_STOP = frozenset("""
a an the and or but if then else than that this these those of in on at to for with by from
as is are was were be been being am has have had do does did doing done not no nor none only
also both each all any some such own same so very we our us you your they them their it its
he him his she her who whom which what when where while how why can could may might shall
should will would must there here between during after before above below over under again
further other others one two three i ii iii however therefore thus hence although though
because since whether within without via per vs versus et al fig figure table ref present
study studies shown show showed observed found reported suggest suggests using used
""".split())

# Light stemmer: the plural rules apply once, then the suffix and vowel rules repeat until nothing
# changes. It is less aggressive than a Porter stemmer because a false match would count as
# evidence of support. The `at` rule joins forms such as elevation and elevated, and `ct` joins
# reduction and reduced. Some unrelated words are shortened too, but the same way on both sides of
# the comparison. The minimum stem length leaves short words such as `act` and `fact` intact.
_PLURAL = (("ies", "y"), ("es", ""), ("s", ""))
_SUFFIX = (("ingly", ""), ("ively", ""), ("ments", ""), ("ance", ""), ("ence", ""),
           ("ions", ""), ("ment", ""), ("edly", ""), ("ion", ""), ("ity", ""),
           ("ive", ""), ("ing", ""), ("ied", "y"), ("ed", ""), ("at", ""),
           ("ly", ""), ("ct", "c"))
_VOWEL = (("e", ""), ("y", ""))
_MIN_STEM = 4
_MAX_STEM_PASSES = 5

_WORD = re.compile(r"[a-z][a-z\-]*")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _apply(word: str, rules: tuple[tuple[str, str], ...]) -> str:
    """Apply the first rule that matches and leaves at least _MIN_STEM letters before the suffix."""
    for suf, repl in rules:
        if word.endswith(suf) and len(word) - len(suf) >= _MIN_STEM:
            return word[: -len(suf)] + repl
    return word


def _stem(word: str) -> str:
    """Stem one unstemmed token.

    The function is not idempotent: a stem-final `s` looks like a plural, so stemming a stem can
    shorten it again. Apply it once per token.
    """
    word = _apply(word, _PLURAL)
    for _ in range(_MAX_STEM_PASSES):
        after = _apply(word, _SUFFIX)
        if after == word:
            # The vowel rules are inside the loop because `attenuate` must lose its `e` before
            # the `at` rule can reduce it to the stem of `attenuated`.
            after = _apply(word, _VOWEL)
            if after == word:
                break
        word = after
    return word


def _toks(text: str) -> set[str]:
    """Return every stemmed word in the text, stopwords included."""
    return {_stem(w.strip("-")) for w in _WORD.findall(text.lower())}


def _content(text: str) -> set[str]:
    out = set()
    for w in _WORD.findall(text.lower()):
        w = w.strip("-")
        if len(w) < 3 or w in _STOP:
            continue
        s = _stem(w)
        if s and s not in _STOP:
            out.add(s)
    return out


def _numbers(text: str) -> set[str]:
    """Return the numbers in the text, without thousands separators or trailing decimal zeros."""
    out = set()
    for m in _NUMBER.findall(text.replace(",", "")):
        if "." in m:
            m = m.rstrip("0").rstrip(".")
        out.add(m or "0")
    return out


# Direction and negation cues, stemmed at import so that they match stemmed text.
_UP = frozenset(_stem(w) for w in """increase increased increases increasing higher greater
    larger rise rises rose risen elevate elevated elevation augment augmented augmentation
    enhance enhanced enhancement improve improved improvement upward potentiate potentiated
    exaggerate exaggerated exaggeration gain gained more""".split())
_DOWN = frozenset(_stem(w) for w in """decrease decreased decreases decreasing lower reduce
    reduced reduces reduction fall falls fell fallen decline declined attenuate attenuated
    attenuation blunt blunted diminish diminished impair impaired impairment suppress
    suppressed abolish abolished smaller downward loss lost less""".split())
_FLAT = frozenset(_stem(w) for w in """unchanged unaltered unaffected similar comparable
    preserved maintained stable constant equivalent indistinguishable""".split())
_NEG = frozenset(_stem(w) for w in """not no nor never without fail failed fails absent
    unable neither lack lacked lacking lacks nonsignificant insignificant""".split())


def _direction_hits(text: str, group: frozenset[str]) -> tuple[int, int]:
    """Return (plain, negated) counts of the words in `group` found in the text.

    An occurrence is negated when a negation cue is among the three tokens before it. Counts are
    used rather than a yes/no flag because the passages are long enough that some negated direction
    word is nearly always present.
    """
    toks = [_stem(w.strip("-")) for w in _WORD.findall(text.lower())]
    plain = negated = 0
    for i, tok in enumerate(toks):
        if tok in group:
            if any(x in _NEG for x in toks[max(0, i - 3):i]):
                negated += 1
            else:
                plain += 1
    return plain, negated


def _claim_direction(claim: str) -> tuple[str, bool]:
    """Return (direction, negated), where direction is "up", "down", "flat" or "".

    A plain direction word takes precedence over a negated one. The claim is read as denying a
    direction only when every up or down word in it is negated.
    """
    up, up_n = _direction_hits(claim, _UP)
    dn, dn_n = _direction_hits(claim, _DOWN)
    fl, _ = _direction_hits(claim, _FLAT)
    if up:
        return "up", False
    if dn:
        return "down", False
    if up_n:
        return "up", True
    if dn_n:
        return "down", True
    if fl:
        return "flat", False
    return "", False


def score_lexical(claim: str, chunks: list[dict], mode: str = "atoms") -> tuple[float, str]:
    """Return (score, evidence string) for the word-level agreement of claim and passages.

    mode="overlap" gives the share of the claim's content words that appear in the passages.
    mode="atoms" gives the unweighted mean of that share, the share of the claim's numbers that
    appear, and whether the passages report the claimed direction. A component is included only
    when the claim contains that kind of atom. There are no weights to tune, since fitting them
    would need the gold labels.

    The direction component is 0 when the claim denies an effect that the passages plainly report.
    A negated claim is not read as asserting the opposite direction, because "did not increase"
    is not evidence of a decrease.

    Word overlap mainly measures whether the source is on topic, so a source on the right topic
    that does not show the claimed result can still score high.
    """
    passages = "\n".join(c["text"] for c in chunks)

    cw_claim = _content(claim)
    cw_pass = _content(passages)
    shared = cw_claim & cw_pass
    lex = len(shared) / len(cw_claim) if cw_claim else 0.0
    ev = ["lex=%.3f(%d/%d)" % (lex, len(shared), len(cw_claim))]
    if mode == "overlap":
        return lex, " ".join(ev)

    parts = [lex]

    n_claim = _numbers(claim)
    if n_claim:
        n_pass = _numbers(passages)
        hit = n_claim & n_pass
        parts.append(len(hit) / len(n_claim))
        ev.append("num=%d/%d" % (len(hit), len(n_claim)))
        absent = sorted(n_claim - n_pass)
        if absent:
            # Numbers the claim states that appear nowhere in the passages.
            ev.append("num_absent=" + ",".join(absent[:5]))

    tag, claim_neg = _claim_direction(claim)
    if tag:
        p_up, _ = _direction_hits(passages, _UP)
        p_dn, _ = _direction_hits(passages, _DOWN)
        p_fl, _ = _direction_hits(passages, _FLAT)
        asserted = {"up": p_up, "down": p_dn, "flat": p_fl}[tag]
        contrary = {"up": p_dn, "down": p_up, "flat": 0}[tag]
        if claim_neg:
            # The claim denies the effect, so passages that plainly report it disagree with it.
            state = "negation-mismatch" if asserted else "match"
        elif asserted:
            state = "match"
        elif contrary:
            state = "opposite"
        else:
            state = "absent"
        parts.append(1.0 if state == "match" else 0.0)
        ev.append("dir=%s%s:%s" % ("not-" if claim_neg else "", tag, state))

    return sum(parts) / len(parts), " ".join(ev)


def run(claims: list[dict], reference_map: dict, sources: list[str], baseline: str,
        nli_model: str, majority_label: str, limit: int | None,
        lexical_mode: str = "atoms") -> list[dict]:
    rows: list[dict] = []
    todo = claims[:limit] if limit else claims

    for i, claim in enumerate(todo, start=1):
        author_year = vc.resolve_citation(claim["citation"], reference_map)
        # The same matching rule as in verify_citations.verify_claim().
        cite = str(claim["citation"]).strip().strip("()[]")
        matches = vc.match_citation_to_source(author_year, sources, ref_no=cite) \
            if cite.isdigit() else []

        row = {
            "pair_id": claim.get("pair_id", ""),
            "claim_id": claim.get("claim_id", ""),
            "co_cited_n": claim.get("co_cited_n", ""),
            "section": claim.get("section", ""),
            "citation": claim.get("citation", ""),
            "resolved_citation": author_year,
            "claim": claim.get("claim", ""),
            "in_corpus": bool(matches),
            "matched_source": "",
            "n_chunks": 0,
            "score": None,
            "verdict": "",
            "latency_s": 0.0,
            "evidence": "",
            "notes": "",
        }

        if not matches:
            row["notes"] = "out of scope" if not cite.isdigit() else "not in corpus"
            rows.append(row)
            continue

        t0 = time.perf_counter()
        matched_source = matches[0]
        row["matched_source"] = matched_source

        if baseline == "majority":
            row["verdict"] = majority_label
            row["latency_s"] = round(time.perf_counter() - t0, 3)
            rows.append(row)
            print(f"  [{i}/{len(todo)}] {author_year}: {majority_label} (majority)", flush=True)
            continue

        # The same retrieval settings as in verify_citations.verify_claim().
        chunks = query.retrieve(claim["claim"], source_filter=matched_source,
                                n_results=20, mmr_k=6)
        row["n_chunks"] = len(chunks)
        if not chunks:
            row["notes"] = "no passages retrieved"
            rows.append(row)
            continue

        if baseline == "lexical":
            row["score"], row["evidence"] = score_lexical(
                claim["claim"], chunks, lexical_mode)
        elif baseline == "cosine":
            row["score"] = score_cosine(claim["claim"], chunks)
        elif baseline == "rerank":
            s = score_rerank(claim["claim"], chunks)
            if s is None:
                sys.exit("rerank baseline unavailable (fastembed/model missing) — see stderr.")
            row["score"] = s
        elif baseline == "nli":
            row["score"] = score_nli(claim["claim"], chunks, nli_model)

        row["latency_s"] = round(time.perf_counter() - t0, 3)
        rows.append(row)
        print(f"  [{i}/{len(todo)}] {author_year}: score={row['score']:.4f} "
              f"({row['n_chunks']} chunks, {row['latency_s']}s)", flush=True)

    return rows


def write_csv(rows: list[dict], path: Path, model_label: str, threshold: float | None,
              threshold_note: str, manuscript: str = "") -> None:
    """Write the columns shared with verify_citations.write_results_csv, plus `score`.

    Columns that do not apply to a baseline are left blank. `manuscript` is written to every row
    because pair_id is unique only within a manuscript.
    """
    fields = ["model", "think", "temperature", "seed", "manuscript", "pair_id", "claim_id",
              "co_cited_n",
              "section", "citation", "resolved_citation", "claim_type", "verdict", "nuance",
              "in_corpus", "matched_source", "n_chunks", "score", "latency_s", "prefill_s",
              "decode_s", "gen_tokens", "prompt_tokens", "raw_verdict", "parsed",
              "evidence", "notes", "claim"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            verdict = r["verdict"]
            if threshold is not None and r["score"] is not None:
                verdict = SUBSTANTIATED if r["score"] >= threshold else UNSUBSTANTIATED
            notes = "; ".join(x for x in (r["notes"], threshold_note) if x)
            w.writerow({
                "model": model_label,
                "think": "",
                "temperature": "",
                "seed": "",
                "manuscript": manuscript,
                "pair_id": r["pair_id"],
                "claim_id": r["claim_id"],
                "co_cited_n": r["co_cited_n"],
                "section": r["section"],
                "citation": r["citation"],
                "resolved_citation": r["resolved_citation"],
                "claim_type": "",
                "verdict": verdict,
                "nuance": "",
                "in_corpus": r["in_corpus"],
                "matched_source": r["matched_source"],
                "n_chunks": r["n_chunks"],
                "score": "" if r["score"] is None else f"{r['score']:.6f}",
                "latency_s": r["latency_s"],
                "prefill_s": "", "decode_s": "", "gen_tokens": "", "prompt_tokens": "",
                "raw_verdict": "", "parsed": "",
                "evidence": r.get("evidence", ""),
                "notes": notes,
                "claim": r["claim"],
            })


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("claims", type=Path, help="claims.json from parse_claims.py")
    ap.add_argument("--baseline", required=True, choices=BASELINES)
    ap.add_argument("--output", type=Path, required=True, help="Results CSV.")
    ap.add_argument("--chroma-dir", type=Path, default=None,
                    help="Vector store (default: config.CHROMA_DIR). Use the same value as for "
                         "ingest.py.")
    ap.add_argument("--collection", default=None, help="Collection name.")
    ap.add_argument("--manuscript", default="",
                    help="Manuscript this claims file belongs to ('Ainslie-2012'). Stamped on "
                         "every row so results can be keyed on (manuscript, pair_id).")
    ap.add_argument("--threshold", default=None,
                    help="Numeric cutoff, or 'oracle:<gold.csv>' to use the cutoff that maximizes "
                         "macro-F1 against the gold labels (an optimistic upper bound, marked in "
                         "the notes column). Omit to write scores only.")
    ap.add_argument("--majority-label", default=SUBSTANTIATED,
                    help=f"Constant label for --baseline majority (default: {SUBSTANTIATED}).")
    ap.add_argument("--lexical-mode", choices=("overlap", "atoms"), default="atoms",
                    help="For --baseline lexical: 'overlap' is content-word recall alone; 'atoms' "
                         "(default) averages it with the claim's numbers and stated direction.")
    ap.add_argument("--nli-model", default=DEFAULT_NLI_MODEL,
                    help=f"HuggingFace MNLI checkpoint for --baseline nli "
                         f"(default: {DEFAULT_NLI_MODEL}).")
    ap.add_argument("--limit", type=int, default=None, help="First N pairs only (smoke test).")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if args.chroma_dir:
        config.CHROMA_DIR = args.chroma_dir
        query.CHROMA_DIR = args.chroma_dir
        vc.CHROMA_DIR = args.chroma_dir
    if args.collection:
        config.COLLECTION_NAME = args.collection
        query.COLLECTION_NAME = args.collection
        vc.COLLECTION_NAME = args.collection

    data = json.loads(args.claims.read_text(encoding="utf-8"))
    claims = data["claims"]
    reference_map = data.get("reference_map", {})

    client = chromadb.PersistentClient(path=str(query.CHROMA_DIR))
    collection = client.get_collection(query.COLLECTION_NAME)
    sources = vc.list_sources(collection)

    print(f"Baseline: {args.baseline} · {len(claims)} pairs · {len(sources)} corpus papers")
    t0 = time.perf_counter()
    rows = run(claims, reference_map, sources, args.baseline, args.nli_model,
               args.majority_label, args.limit, args.lexical_mode)
    wall = time.perf_counter() - t0

    threshold, note = None, ""
    if args.threshold and args.threshold.startswith("oracle:"):
        gold_path = Path(args.threshold.split(":", 1)[1])
        gold, use_pid = load_gold_labels(gold_path)
        threshold, f1, n = oracle_threshold(rows, gold, use_pid, args.manuscript)
        note = (f"ORACLE THRESHOLD {threshold:.6f} fitted on {gold_path.name} "
                f"(n={n}, macro-F1={f1:.3f}) — optimistic upper bound, not a held-out result")
        print(f"\n{note}")
        if n == 0:
            sys.exit("Oracle threshold matched 0 gold rows -- the two sides are not keyed "
                     "alike. Pass --manuscript if the gold sheet carries one.")
    elif args.threshold:
        threshold = float(args.threshold)
        note = f"fixed threshold {threshold}"

    write_csv(rows, args.output, f"baseline:{args.baseline}", threshold, note, args.manuscript)

    scored = [r for r in rows if r["score"] is not None]
    in_corpus = sum(1 for r in rows if r["in_corpus"])
    print(f"\nWrote {args.output}")
    print(f"  {len(rows)} pairs · {in_corpus} in corpus · {len(scored)} scored · {wall:.1f}s")
    if scored:
        ss = sorted(r["score"] for r in scored)
        print(f"  score: min {ss[0]:.4f} · median {ss[len(ss)//2]:.4f} · max {ss[-1]:.4f}")
    if threshold is None and args.baseline != "majority":
        print("  verdict column left blank (scores only) — pass --threshold to label.")


if __name__ == "__main__":
    main()

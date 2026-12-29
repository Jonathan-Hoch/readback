"""Judge whether each cited source supports the claim it is cited for.

Reads the claims.json written by parse_claims.py, matches each citation to an ingested paper,
retrieves the most relevant passages from that paper, and asks a language model for a verdict.
Local models run through Ollama; API models run through study/frontier_client.py.

Writes four files next to --output: a markdown report grouped by claim (most concerning first),
a CSV with one row per claim-citation pair, a JSON file of run metadata, and a checkpoint that
--resume can continue from. Citations whose paper is not in the corpus are reported as not
checked.

Usage:
    python verify_citations.py                  # reads claims.json, writes citation_report.md
    python verify_citations.py my_claims.json --output my_report.md
    python verify_citations.py --limit 5        # first 5 claim-citation pairs only
"""
import os
import sys
import re
import json
import csv
import time
import hashlib
import argparse
import collections
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import ollama
import chromadb

# Text extracted from PDFs can contain any Unicode character. Redirected stdout on Windows
# defaults to cp1252, which cannot encode all of them.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))
from config import CHROMA_DIR, COLLECTION_NAME, LLM_MODEL
from query import retrieve, format_context, list_sources
import prompts

# First four-verdict prompt (--scheme legacy4 --prompt-version 1).
PROMPT_V1 = """You are fact-checking a citation in a scientific manuscript.

CLAIM: "{claim}"

This claim is attributed to: {source}

Below are excerpts from that paper, retrieved by semantic search. Based ONLY on these excerpts, judge whether the paper supports the claim.

EXCERPTS:
{context}

First classify the CLAIM TYPE:
- "empirical finding" — a specific result or relationship attributed to the paper
- "statistic" — a specific number or value
- "mechanism" — a causal or physiological mechanism
- "methods" — a protocol/technique citation: the manuscript is describing its own
  methods and cites this paper as the source of the technique

Judging rules:
- For a "methods" citation, judge whether the cited paper describes the SAME technique.
  Minor wording or numeric differences (e.g. "1-3 cm" vs "2-3 cm", "through the skin"
  vs "subcutaneously") are NOT contradictions — only say Contradicts if the cited paper
  describes a genuinely different method.
- If the claim is broadly right but the paper states something weaker, more conditional,
  or context-dependent, use "Partially supports".
- Reserve "Contradicts" for a real conflict, and say HOW it conflicts in NUANCE.

Respond in EXACTLY this format (no extra commentary, no markdown):
CLAIM_TYPE: <empirical finding | statistic | mechanism | methods>
VERDICT: <Supports | Partially supports | Contradicts | Insufficient evidence>
NUANCE: <direct contradiction | overstated | conditional/context mismatch | wording-or-value mismatch | none>
EVIDENCE: <a direct quote from the excerpts most relevant to the claim, or "none found">
EXPLANATION: <1-2 sentences>"""

# Four-verdict prompt with an ordered decision procedure (--scheme legacy4 --prompt-version 2).
PROMPT_V2 = """You are fact-checking a citation in a scientific manuscript.

CLAIM: "{claim}"

This claim is attributed to: {source}

Below are excerpts from that paper, retrieved by semantic search. Based ONLY on these excerpts, judge whether the paper supports the claim.

EXCERPTS:
{context}

First classify the CLAIM TYPE:
- "empirical finding" — a specific result or relationship attributed to the paper
- "statistic" — a specific number or value
- "mechanism" — a causal or physiological mechanism
- "methods" — a protocol/technique citation: the manuscript is describing its own
  methods and cites this paper as the source of the technique

Then pick a VERDICT by working through these checks IN ORDER and stopping at the first
one that fires:

1. INSUFFICIENT EVIDENCE — the excerpts don't speak to the claim at all: wrong topic,
   wrong population/outcome, or too thin to confirm OR deny it. This is a coverage gap,
   not a hedge. If the excerpts are on-topic but only partly address the claim, that's
   "Partially supports" (case 4 below), not this.

2. CONTRADICTS — something in the excerpts conflicts with the claim's DIRECTION or core
   finding (increase vs. decrease, present vs. absent, opposite causal direction). For a
   "methods" citation, this means the cited paper describes a GENUINELY DIFFERENT
   technique — minor wording or numeric differences (e.g. "1-3 cm" vs "2-3 cm",
   "through the skin" vs "subcutaneously") are NOT contradictions. Say HOW it conflicts
   in NUANCE.

3. SUPPORTS — the excerpts state the same finding/relationship as the claim. Paraphrase,
   rounding, and minor numeric or wording differences are FINE as long as the substance
   and direction match. This is the default verdict when the excerpts back up the
   claim's point, even if not word-for-word or even if the excerpts are more specific/
   narrower than the claim's framing.

4. PARTIALLY SUPPORTS — the excerpts are on-topic and don't conflict, but there is a
   real, namable gap between them and the claim:
   - the claim has multiple parts/clauses and the excerpts back only some of them, or
   - the excerpts support the same direction but under different conditions, a
     different population/subgroup, or a substantially different magnitude than the
     claim states.
   Name the gap in NUANCE/EXPLANATION. Do NOT use this verdict just because the wording
   differs or because the topic is "more complicated than that" in general — if the
   substance matches, that's "Supports" (case 3); if the excerpts don't actually address
   the claim, that's "Insufficient evidence" (case 1).

Respond in EXACTLY this format (no extra commentary, no markdown):
CLAIM_TYPE: <empirical finding | statistic | mechanism | methods>
VERDICT: <Supports | Partially supports | Contradicts | Insufficient evidence>
NUANCE: <direct contradiction | overstated | conditional/context mismatch | wording-or-value mismatch | none>
EVIDENCE: <a direct quote from the excerpts most relevant to the claim, or "none found">
EXPLANATION: <1-2 sentences>"""

# Prompt in use. The command line replaces both values according to --scheme, --condition and
# --prompt-version.
VERDICT_PROMPT = PROMPT_V2
PROMPT_VERSION = 2

# Native reasoning setting passed to the model: False, True (--think), or an effort level
# (--reasoning). The answer arrives in message.content and the reasoning trace in
# message.thinking; the trace is saved as think_trace.
THINK = False

# Replicate number. Greedy decoding is not guaranteed to reproduce a run exactly, so cells are
# run several times. The number is stored in every row and in the resume signature, so one
# replicate cannot continue another's checkpoint.
REPLICATE = 1

# Filled by _runtime() on its first call for a local model, so the version is probed once per run.
_RUNTIME_CACHE = {}

# Sampling controls for local models. Temperature 0 is greedy decoding, so disagreement between
# models does not come from sampling.
TEMPERATURE = 0.0
SEED = 0

# Manuscript the claims came from, set from --only-manuscript and stored in every results row.
# pair_id is unique only within a manuscript, so files that combine manuscripts need this column.
# When it is blank, eval_harness falls back to the filename stem.
MANUSCRIPT = ""

# Context window (Ollama num_ctx), set by --num-ctx. None uses the server's default for the model.
# An explicit value avoids both a default too small for the prompt and one so large that the
# model fails to load.
NUM_CTX = None

# Smallest context, in tokens, that fits the study prompts (the longest is 8,427 tokens). It is
# quoted in the truncation error message; the check itself is _looks_truncated().
MIN_SAFE_CTX = 8704

# Maximum generated tokens per verdict, reasoning included. The longest completion observed to
# finish on its own is 8,070 tokens, so this leaves about twice that. A generation that reaches
# the cap is recorded with done_reason "length": either the model is looping or its reasoning was
# cut off before the answer.
NUM_PREDICT = 16384

# Time limit, in seconds, for one request to a local model. It must exceed
# NUM_PREDICT / FLOOR_DECODE_TOK_S. Otherwise a generation that would reach the token cap raises a
# timeout and stops the run instead of being recorded as a capped response. Models that decode
# more slowly than FLOOR_DECODE_TOK_S need a larger --request-timeout. The value is stored in the
# run metadata but not in the resume signature, because it cannot change a verdict.
REQUEST_TIMEOUT_S = 5400

# Slowest decode rate, in tokens per second, that REQUEST_TIMEOUT_S must accommodate over a full
# NUM_PREDICT generation. Decoding slows as the sequence grows, so this is the rate over a whole
# generation: the slowest observed was 5.4, for llama3.1:8b on a CPU.
FLOOR_DECODE_TOK_S = 5.0

CANON_VERDICTS = ["Supports", "Partially supports", "Contradicts", "Insufficient evidence"]

# Lower is more concerning.
VERDICT_SEVERITY = {
    "Contradicts": 0,
    "Unparsed": 1,
    "Insufficient evidence": 2,
    "Partially supports": 3,
    "Supports": 4,
}


def _grab(text: str, label_pat: str) -> str:
    """Return the value of a labeled field, up to the next label line or the end of the text.

    Callers pass loosened patterns such as r'VERD\\w*:' to tolerate misspelled labels.
    """
    m = re.search(label_pat + r"\s*(.+?)(?=\n\s*[A-Z][A-Z_ ]{2,}:|\Z)", text, re.S | re.I)
    return m.group(1).strip() if m else ""


def _canon_verdict(raw: str) -> str:
    """Map verdict text to a legacy4 label, or '' if it is not recognized."""
    low = raw.lower()
    if "contradict" in low:
        return "Contradicts"
    if "partial" in low:
        return "Partially supports"
    if "insufficient" in low or "no evidence" in low:
        return "Insufficient evidence"
    if "support" in low:
        return "Supports"
    return ""


def _canon_verdict_lancet3(raw: str) -> str:
    """Map verdict text to a lancet3 label, or '' if it is not recognized.

    The order of the tests matters because 'unsubstantiated' contains 'substantiat'.
    """
    low = raw.lower()
    if "fully" in low:
        return "Fully substantiated"
    if "partial" in low:
        return "Partially substantiated"
    if "unsubstantiated" in low or "not substantiat" in low or "no part" in low:
        return "Unsubstantiated"
    if "substantiat" in low:  # bare "substantiated" with no qualifier
        return "Fully substantiated"
    return ""


def _canon_nuance_legacy(raw: str) -> str:
    v = raw.strip()
    return "" if v.lower() in ("none", "n/a", "") else v


def _canon_reason_lancet3(raw: str) -> str:
    low = raw.lower()
    for r in ("contradictory", "unrelated", "missing"):
        if r in low:
            return r
    return ""  # 'none'/blank/unrecognized -> no sub-label


# Verdict schemes. `legacy4` is the four-verdict scheme used with PROMPT_V1 and PROMPT_V2.
# `lancet3` is the study's three-level substantiation scheme, used with prompts.py.
SCHEMES = {
    "legacy4": {
        "canon_verdict": _canon_verdict,
        "sublabel_pat": r"NUANCE\w*:",
        "canon_sublabel": _canon_nuance_legacy,
        "severity": {"Contradicts": 0, "Unparsed": 1, "Insufficient evidence": 2,
                     "Partially supports": 3, "Supports": 4},
        "summary_order": ["Contradicts", "Insufficient evidence", "Unparsed",
                          "Partially supports", "Supports"],
        "no_chunk_fallback": "Insufficient evidence",
        "badge_sublabel_verdicts": ("Contradicts", "Partially supports"),
    },
    "lancet3": {
        "canon_verdict": _canon_verdict_lancet3,
        "sublabel_pat": r"REAS\w*:",
        "canon_sublabel": _canon_reason_lancet3,
        "severity": {"Unsubstantiated": 0, "Unparsed": 1,
                     "Partially substantiated": 2, "Fully substantiated": 3},
        "summary_order": ["Unsubstantiated", "Unparsed",
                          "Partially substantiated", "Fully substantiated"],
        "no_chunk_fallback": "Unsubstantiated",
        "badge_sublabel_verdicts": ("Unsubstantiated",),
    },
}
SCHEME = "legacy4"  # set from --scheme

STOPWORDS = {
    "the", "a", "an", "of", "in", "to", "and", "or", "is", "was", "were", "are",
    "for", "with", "on", "by", "that", "this", "as", "at", "from", "be", "has",
    "have", "had", "not", "but", "than", "their", "these", "those", "between",
    "during", "across", "after", "before", "into", "over", "under", "more",
    "less", "also", "such", "may", "can", "could", "would", "which", "while",
}


def normalize_author_year(text: str) -> tuple[str, str] | None:
    """Extract (surname_lower, year) from a string like 'Vallbo 1994' or 'Vallbo et al. 1994'."""
    year_m = re.search(r"(19|20)\d{2}", text)
    if not year_m:
        return None
    name_m = re.match(r"\s*([A-Za-z][A-Za-z\-]+)", text)
    if not name_m:
        return None
    return name_m.group(1).lower(), year_m.group(0)


def resolve_citation(citation: str, reference_map: dict[str, str]) -> str:
    """Resolve a numeric citation such as '12' or '(12)' to 'Author Year', if it is mapped."""
    key = citation.strip().strip("()[]")
    return reference_map.get(key, citation)


# Version of the citation-to-source matching rule. It is part of the resume signature because the
# rule decides matched_source, and a checkpoint must not mix two rules. Version 2 matches on the
# reference number.
MATCHER_VERSION = 2


def match_citation_to_source(author_year: str, sources: list[str],
                             ref_no: str = "") -> list[str]:
    """Return the ingested sources whose reference number matches the citation.

    Source names follow 'Surname-Year-rNN', where NN is the number of the reference in the
    manuscript, so the in-text number identifies the file exactly. Surname and year are not used,
    because two references can share both. An empty list means the cited reference has no file in
    the corpus.

    Only numbered (Vancouver) references are supported. A citation without a reference number
    raises ValueError.
    """
    ref = (ref_no or "").strip().strip("()[]")
    if not ref:
        raise ValueError(
            f"Non-numeric citation {author_year!r} with no reference number. "
            "This pipeline supports Vancouver-numbered references only; author-year manuscripts "
            "are out of scope.")
    return [s for s in sources if s.endswith(f"-r{ref}")]


_CLIENT = None
_FRONTIER = None            # the frontier_client module, loaded by _frontier_spec()
_RESOLVED_MODEL = ""        # model id reported by the API for the requested name


def _frontier_spec(model=None):
    """Return the frontier_client.MODELS entry for `model`, or None for a local model.

    The module is loaded by file path so that study/ does not have to be on sys.path, where its
    modules could shadow others of the same name.
    """
    global _FRONTIER
    if _FRONTIER is None:
        import importlib.util
        fp = Path(__file__).parent / "study" / "frontier_client.py"
        spec = importlib.util.spec_from_file_location("refcheck_frontier_client", fp)
        _FRONTIER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_FRONTIER)
    name = model if model is not None else LLM_MODEL
    spec = _FRONTIER.MODELS.get(name)
    family = name.split(":")[0].lower()
    # gpt-oss is an open-weight family served by Ollama, although its name starts with "gpt".
    if spec is None and family not in ("gpt-oss",) and family.startswith(
            ("claude", "gpt", "o1", "o3", "gemini")):
        # Stop here rather than let a misspelled API model name reach Ollama and fail there with
        # "model not found".
        raise SystemExit(
            f"\n{name!r} looks like an API model but is not configured.\n"
            f"Configured models: {', '.join(sorted(_FRONTIER.MODELS))}\n"
            f"Anthropic, OpenAI and Google models are supported; add new ones to MODELS in "
            f"study/frontier_client.py.\n"
            f"If you meant a local Ollama model, check the spelling: `ollama list`.\n")
    return spec


def _client():
    """Return the client for the verdict model, creating it on first use.

    A name listed in frontier_client.MODELS is sent to that provider's API; any other name is
    sent to Ollama. The Ollama client is built explicitly because the module-level `ollama.chat`
    has no request timeout.
    """
    global _CLIENT
    if _CLIENT is None:
        if _frontier_spec() is not None:
            # The module provides the same chat(model=, messages=, think=, options=) function as an
            # Ollama client. REQUEST_TIMEOUT_S is sized for local generation and does not apply.
            _CLIENT = _FRONTIER
        else:
            _CLIENT = ollama.Client(timeout=REQUEST_TIMEOUT_S)
    return _CLIENT


#: A prompt is treated as truncated when the server reports reading fewer than this fraction of
#: the tokens expected from its length. English prose runs about 3.5 to 4.5 characters per token,
#: so a complete prompt gives 0.89 to 1.14 of the length / 4 estimate; 0.75 is below that range.
TRUNCATION_RATIO = 0.75


def _looks_truncated(used: int, prompt: str) -> bool:
    """Return True if the server read far fewer tokens than the prompt should contain.

    Ollama shortens a prompt that exceeds the context window without raising an error. It also
    reserves room for generation, so a truncated prompt need not end exactly at the window size;
    comparing with the prompt's own length catches truncation at any window size.
    """
    if not used or not prompt:
        return False
    expected = len(prompt) / 4          # ~4 chars per token for English prose
    return used < expected * TRUNCATION_RATIO


def get_verdict(claim: str, source: str, context: str) -> dict:
    prompt = VERDICT_PROMPT.format(claim=claim, source=source, context=context)
    opts = {"temperature": TEMPERATURE, "seed": SEED, "num_predict": NUM_PREDICT}
    if NUM_CTX is not None:
        opts["num_ctx"] = NUM_CTX
    t0 = time.perf_counter()
    response = _client().chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=THINK,
        options=opts,
    )
    latency_s = round(time.perf_counter() - t0, 2)
    text = response.message.content.strip()

    # API model names can be aliases. Keep the id the API reports; write_run_meta() stores it as
    # api_model_resolved.
    global _RESOLVED_MODEL
    if not _RESOLVED_MODEL:
        _RESOLVED_MODEL = getattr(response, "resolved_model", "") or ""

    # Stop rather than record a verdict formed from part of the evidence.
    used = getattr(response, "prompt_eval_count", None)
    if _looks_truncated(used, prompt):
        raise SystemExit(
            f"\nPROMPT TRUNCATED: the server read {used} prompt tokens from a prompt of "
            f"{len(prompt)} characters (~{len(prompt) // 4} tokens).\n"
            f"Ollama silently cuts prompts that exceed num_ctx instead of refusing them, so a "
            f"verdict here would be\n"
            f"formed from partial evidence while looking entirely normal.\n\n"
            f"The context window may be too small, or the server may have fallen back to a small "
            f"one. Check:\n"
            f"    ollama ps          # CONTEXT should be at least {MIN_SAFE_CTX}\n"
            f"Set --num-ctx or restart the Ollama server, then re-run the cell. "
            f"--resume keeps\nthe pairs already written.\n")

    raw = _grab(text, r"VERD\w*:")

    def _ns_to_s(attr):  # Ollama reports durations in nanoseconds
        v = getattr(response, attr, None)
        return round(v / 1e9, 2) if v else None

    # Ollama returns the reasoning trace separately but does not count its tokens separately:
    # eval_count covers trace and answer. The length of the trace is therefore stored in characters.
    thinking = (getattr(response.message, "thinking", None) or "")

    metrics = {
        "latency_s": latency_s,
        "prefill_s": _ns_to_s("prompt_eval_duration"),  # prompt processing (prefill)
        "decode_s": _ns_to_s("eval_duration"),          # token generation (decode)
        "gen_tokens": getattr(response, "eval_count", None),   # trace + answer, see above
        "prompt_tokens": getattr(response, "prompt_eval_count", None),
        # "length" means the generation reached NUM_PREDICT.
        "done_reason": getattr(response, "done_reason", None),
        # Why the provider declined to answer, and which model answered. With server-side fallback
        # a declined request can be answered by a different model from the one requested.
        "refusal_category": getattr(response, "refusal_category", None),
        "refusal_explanation": getattr(response, "refusal_explanation", None),
        "answered_by": getattr(response, "answered_by", "") or "",
        "served_by_fallback": bool(getattr(response, "served_by_fallback", False)),
        "think_chars": len(thinking),
        # Set only when the provider reports thinking tokens separately. gen_tokens still covers
        # trace and answer.
        "think_tokens": getattr(response, "think_tokens", None),
        "thinking_level": getattr(response, "thinking_level", "") or "",
        "think_trace": thinking,
        "raw_verdict": raw,
    }

    scheme = SCHEMES[SCHEME]
    verdict = scheme["canon_verdict"](raw)
    if not verdict:
        return {"verdict": "Unparsed", "claim_type": "", "nuance": "",
                "evidence": "", "explanation": text[:400], **metrics}

    # The sub-label is called NUANCE in legacy4 and REASON in lancet3. Both are stored as "nuance".
    nuance = scheme["canon_sublabel"](_grab(text, scheme["sublabel_pat"]))
    return {
        "verdict": verdict,
        "claim_type": _grab(text, r"CLAIM[_ ]?TYPE\w*:").split("\n")[0],
        "nuance": nuance,
        "evidence": _grab(text, r"EVID\w*:"),
        "explanation": _grab(text, r"EXPL\w*:"),
        **metrics,
    }


def verify_claim(claim: dict, reference_map: dict, sources: list[str]) -> dict:
    author_year = resolve_citation(claim["citation"], reference_map)
    # A numeric citation is the reference number, which identifies the file.
    cite = str(claim["citation"]).strip().strip("()[]")
    # parse_claims also extracts strings that are not references, such as 'Fig. 1' or a truncated
    # range. They are recorded as out of scope and excluded from the checkable pairs.
    out_of_scope = ""
    matches = []
    if cite.isdigit():
        matches = match_citation_to_source(author_year, sources, ref_no=cite)
    else:
        out_of_scope = (
            f"Citation {claim['citation']!r} is not a reference number "
            "(figure/table cross-reference or a malformed extraction) — out of scope, not checked.")

    result = {
        **claim,
        "resolved_citation": author_year,
        "matched_source": None,
        "in_corpus": bool(matches),
        "out_of_scope": bool(out_of_scope),
        "verdict": None,
        "claim_type": "",
        "nuance": "",
        "evidence": None,
        "explanation": None,
        "n_chunks": 0,
        "latency_s": 0.0,
        "prefill_s": None,
        "decode_s": None,
        "gen_tokens": None,
        "prompt_tokens": None,
        "raw_verdict": "",
    }

    if out_of_scope:
        result["explanation"] = out_of_scope
        return result

    if not matches:
        result["explanation"] = (
            f"No paper matching '{author_year}' found in the local corpus "
            "(not downloaded/ingested) — this citation was not checked."
        )
        return result

    if len(matches) > 1:
        # prep_manuscript writes one file per reference number, so more than one match means the
        # corpus is malformed.
        raise RuntimeError(
            f"Citation {claim['citation']!r} matched {len(matches)} files: {matches}. One file per "
            "reference number is a corpus invariant; re-run prep_manuscript for this manuscript.")
    matched_source = matches[0]
    result["matched_source"] = matched_source
    note = ""

    chunks = retrieve(claim["claim"], source_filter=matched_source, n_results=20, mmr_k=6)
    result["n_chunks"] = len(chunks)
    if not chunks:
        result["verdict"] = SCHEMES[SCHEME]["no_chunk_fallback"]
        result["explanation"] = note + "No relevant passages retrieved."
        return result

    context = format_context(chunks)
    result.update(get_verdict(claim["claim"], matched_source, context))
    if note:
        result["explanation"] = note + (result.get("explanation") or "")
    return result


def _citation_badge(r: dict) -> str:
    """Return the bracketed label shown for one citation, including any sub-label."""
    if not r["in_corpus"]:
        return "Source not in corpus"
    verdict = r["verdict"] or "Unparsed"
    nuance = (r.get("nuance") or "").strip()
    if nuance and verdict in SCHEMES[SCHEME]["badge_sublabel_verdicts"]:
        return f"{verdict} · {nuance}"
    return verdict


def write_report(results: list[dict], output_path: Path) -> None:
    checked = [r for r in results if r["in_corpus"]]
    not_checked = [r for r in results if not r["in_corpus"]]
    vcounts = collections.Counter((r["verdict"] or "Unparsed") for r in checked)

    # Group results by claim, because one claim may cite several papers.
    groups: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for r in results:
        key = (r["claim"], r["section"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)

    severity = SCHEMES[SCHEME]["severity"]

    def claim_priority(key: tuple) -> int:
        sev = [severity.get(r["verdict"], 5) for r in groups[key] if r["in_corpus"]]
        return min(sev) if sev else 6  # claims with no checkable citation sink to the bottom

    ordered_keys = sorted(order, key=claim_priority)

    vsummary = " | ".join(
        f"{v}: {vcounts[v]}"
        for v in SCHEMES[SCHEME]["summary_order"]
        if vcounts.get(v)
    )

    lines = [
        "# Citation Verification Report",
        "",
        f"**{len(groups)} claims · {len(results)} citations** — "
        f"{len(checked)} checked, {len(not_checked)} not in corpus (not checked)",
        "",
        f"**Checked-citation verdicts:** {vsummary}",
        "",
        "_Citations are grouped under each claim; claims are ordered most-to-least concerning._",
        "",
        "---",
        "",
    ]

    for n, key in enumerate(ordered_keys, start=1):
        claim, section = key
        lines.append(f"## {n}. {claim}")
        lines.append(f"*Section: {section}*")
        lines.append("")
        for r in groups[key]:
            ctype = f" — *{r['claim_type']}*" if r.get("claim_type") else ""
            lines.append(f"- **[{_citation_badge(r)}]** {r['citation']} → "
                         f"{r['resolved_citation']}{ctype}")
            if r["matched_source"]:
                lines.append(f"  - Paper: {r['matched_source']}")
            if r.get("evidence"):
                lines.append(f"  - Evidence: {r['evidence']}")
            if r.get("explanation"):
                lines.append(f"  - Notes: {r['explanation']}")
        lines.append("")
        lines.append("---")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _assert_linkage(results: list[dict]) -> None:
    """Raise RuntimeError if any claim was judged against a source it does not cite.

    A numeric citation must have been judged against the file whose name ends in that reference
    number. A mismatch would not be visible in the verdicts themselves.
    """
    wrong = []
    for r in results:
        cite = str(r.get("citation", "")).strip().strip("()[]")
        src = (r.get("matched_source") or "").strip()
        if src and cite.isdigit() and not src.endswith(f"-r{cite}"):
            wrong.append(f"{r.get('claim_id', '?')} cites [{cite}] -> {src}")
    if wrong:
        raise RuntimeError(
            f"REFUSING TO WRITE: {len(wrong)} pair(s) judged against the wrong reference. "
            f"First few: {wrong[:5]}. This is a linkage bug, not a result -- fix prep_manuscript "
            "or the matcher and re-run; do not analyse this output.")


def write_results_csv(results: list[dict], path: Path) -> None:
    """Write one CSV row per claim-citation pair.

    `pair_id`, `claim_id` and `co_cited_n` come from parse_claims.py. `claim_id` groups the
    citations of one claim and is stable across runs, so files can be joined on it within a
    manuscript.
    """
    _assert_linkage(results)
    fallback_ids: dict[tuple, int] = {}
    # Run settings are repeated in every row so that a row can be interpreted on its own.
    fields = ["model", "think", "temperature", "seed", "replicate", "ollama_version", "num_ctx",
              "manuscript", "pair_id", "claim_id",
              "co_cited_n", "section",
              "citation", "resolved_citation", "claim_type", "verdict", "nuance",
              "in_corpus", "out_of_scope", "matched_source", "n_chunks", "latency_s", "prefill_s",
              "decode_s", "gen_tokens", "think_chars", "think_tokens", "thinking_level",
              "done_reason", "refusal_category",
              "refusal_explanation", "answered_by", "served_by_fallback", "prompt_tokens",
              "raw_verdict", "parsed",
              "evidence", "notes", "think_trace", "claim"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in results:
            # Claims files without ids get a run-local counter instead.
            cid = r.get("claim_id") or r.get("pair_id", "").rsplit(".", 1)[0]
            if not cid:
                cid = fallback_ids.setdefault((r["claim"], r["section"]),
                                              len(fallback_ids) + 1)
            parsed = ("" if not r.get("in_corpus")
                      else (r.get("verdict") not in (None, "", "Unparsed")))
            writer.writerow({
                "model": LLM_MODEL,
                "think": THINK,
                "replicate": REPLICATE,
                "ollama_version": _RUNTIME_CACHE.get("ollama_version", ""),
                "num_ctx": NUM_CTX if NUM_CTX is not None else "",
                "temperature": TEMPERATURE,
                "seed": SEED,
                "manuscript": MANUSCRIPT,
                "pair_id": r.get("pair_id", ""),
                "claim_id": cid,
                "co_cited_n": r.get("co_cited_n", ""),
                "section": r.get("section", ""),
                "citation": r.get("citation", ""),
                "resolved_citation": r.get("resolved_citation", ""),
                "claim_type": r.get("claim_type", ""),
                "verdict": r.get("verdict") or "",
                "nuance": r.get("nuance", ""),
                "in_corpus": r.get("in_corpus", ""),
                "out_of_scope": r.get("out_of_scope", ""),
                "matched_source": r.get("matched_source") or "",
                "n_chunks": r.get("n_chunks", ""),
                "latency_s": r.get("latency_s", ""),
                "prefill_s": r.get("prefill_s", ""),
                "decode_s": r.get("decode_s", ""),
                "gen_tokens": r.get("gen_tokens", ""),
                "prompt_tokens": r.get("prompt_tokens", ""),
                "raw_verdict": r.get("raw_verdict", ""),
                "parsed": parsed,
                "evidence": r.get("evidence") or "",
                "notes": r.get("explanation") or "",
                "think_chars": r.get("think_chars", ""),
                "think_tokens": "" if r.get("think_tokens") is None else r.get("think_tokens"),
                "thinking_level": r.get("thinking_level") or "",
                "done_reason": r.get("done_reason") or "",
                "refusal_category": r.get("refusal_category") or "",
                "refusal_explanation": r.get("refusal_explanation") or "",
                "answered_by": r.get("answered_by") or "",
                "served_by_fallback": r.get("served_by_fallback") or "",
                "think_trace": r.get("think_trace") or "",
                "claim": r.get("claim", ""),
            })


def _runtime() -> dict:
    """Describe the software that served the model, for the run metadata.

    For a local model this is the Ollama version and kernel library; for an API model it is the
    provider, its SDK version and the model id the API reported. Numerical results can differ
    between runtimes even at temperature 0. A failed probe is recorded rather than raised.
    """
    spec = _frontier_spec()
    if spec is not None:
        # Not cached, because the resolved model id is known only after the first response.
        return {"ollama_version": "",
                "llm_library": (f"{_SDK_NAME[spec['provider']]}-sdk "
                                f"{_sdk_version(spec['provider'])}"),
                "api_provider": spec["provider"],
                "api_model_resolved": _RESOLVED_MODEL or "(no response yet)"}
    if _RUNTIME_CACHE:
        return dict(_RUNTIME_CACHE)
    out = {"ollama_version": "",
           "llm_library": os.environ.get("OLLAMA_LLM_LIBRARY", "") or "default"}
    try:
        r = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=20,
                           encoding="utf-8", errors="replace")
        out["ollama_version"] = (r.stdout or r.stderr or "").strip().splitlines()[0] if (
            r.stdout or r.stderr) else ""
    except Exception as exc:  # noqa: BLE001
        out["ollama_version"] = f"(unavailable: {type(exc).__name__})"
    _RUNTIME_CACHE.update(out)
    return out


_SDK_NAME = {"anthropic": "anthropic", "gemini": "google-genai", "openai": "openai"}


def _sdk_version(provider: str) -> str:
    """Return the installed version of the provider's SDK."""
    try:
        mod = __import__({"anthropic": "anthropic", "openai": "openai",
                          "gemini": "google.genai"}[provider], fromlist=["*"])
        return getattr(mod, "__version__", "?")
    except Exception as exc:  # noqa: BLE001
        return f"(unavailable: {type(exc).__name__})"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return ""


# Checkpointing: each verdict is appended to <output>.partial.jsonl as soon as it is produced, so
# an interrupted run can continue with --resume.


def _pair_key(claim: dict) -> str:
    """Return the checkpoint key for one claim-citation pair.

    This is its pair_id, or section, claim text and citation for claims files without one.
    """
    pid = claim.get("pair_id")
    if pid:
        return str(pid)
    return f"{claim.get('section', '')}|{claim.get('claim', '')[:200]}|{claim.get('citation', '')}"


def _corpus_fingerprint(collection) -> str:
    """Return a short hash of the ingested source names, identifying the corpus.

    Names are hashed rather than counted because a rebuilt corpus can have the same number of
    sources but different ones.
    """
    try:
        metas = collection.get(include=["metadatas"])["metadatas"]
        sources = sorted({m["source"] for m in metas if m and m.get("source")})
    except Exception:
        return "unknown"
    return hashlib.sha256("\n".join(sources).encode("utf-8")).hexdigest()[:12]


def _run_signature(collection=None) -> dict:
    """Return the settings that must match for a checkpoint to be resumed.

    The corpus is included because it determines `in_corpus` and `matched_source`. Without this
    check a resumed run could mix two models, prompts or corpora in one results file.
    """
    sig = {"model": LLM_MODEL, "scheme": SCHEME, "prompt_version": str(PROMPT_VERSION),
           "think": THINK, "temperature": TEMPERATURE, "seed": SEED, "num_ctx": NUM_CTX,
           "replicate": REPLICATE, "matcher": MATCHER_VERSION}
    if collection is not None:
        sig["collection"] = COLLECTION_NAME
        sig["corpus"] = _corpus_fingerprint(collection)
    return sig


def load_checkpoint(path: Path, signature: dict) -> dict[str, dict]:
    """Return completed results by pair key; exit if the checkpoint has other settings."""
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    seen_sig = None
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # A process killed during a write can leave one incomplete line.
                print(f"  (checkpoint: ignoring malformed line {lineno})")
                continue
            if rec.get("_kind") == "signature":
                seen_sig = rec.get("signature")
                continue
            done[rec["_key"]] = rec["result"]
    if seen_sig is not None and seen_sig != signature:
        diff = {k: (seen_sig.get(k), signature.get(k))
                for k in set(seen_sig) | set(signature) if seen_sig.get(k) != signature.get(k)}
        # A signature without a corpus entry gives no way to tell which corpus was used.
        if set(diff) <= {"corpus", "collection"} and seen_sig.get("corpus") is None:
            sys.exit(
                f"Refusing to resume: {path.name} predates corpus fingerprinting, so the corpus "
                f"its verdicts were scored against is unknown.\n"
                f"Delete the file and re-run; the new checkpoint will record the corpus."
            )
        sys.exit(
            f"Refusing to resume: {path.name} was written with a different configuration.\n"
            f"  differing keys (checkpoint -> now): {diff}\n"
            f"Delete the file to start fresh, or re-run with the original settings."
        )
    return done


def write_run_meta(results: list[dict], path: Path, wall_s: float, resumed: int = 0) -> None:
    """Write the run's settings, runtime, verdict counts and timings to a JSON file."""
    checked = [r for r in results if r["in_corpus"]]
    lat = [r["latency_s"] for r in checked if r.get("latency_s")]
    gen = [r["gen_tokens"] for r in checked if r.get("gen_tokens")]
    vcounts = collections.Counter((r["verdict"] or "Unparsed") for r in checked)
    n_claims = len({(r["claim"], r["section"]) for r in results})
    import query as _q
    cfg = __import__("config")
    reranker = cfg.RERANK_MODEL if getattr(_q, "USE_RERANKER", False) else False
    meta = {
        "run_id": path.stem,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        **_runtime(),
        "model": LLM_MODEL,
        "embed_model": __import__("config").EMBED_MODEL,
        "think": THINK,
        "replicate": REPLICATE,
        "scheme": SCHEME,
        "prompt_version": PROMPT_VERSION,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "num_ctx": NUM_CTX,
        # num_ctx is the requested window (null means the server default). The largest prompt the
        # server reports reading shows whether prompts were read in full.
        "num_predict": NUM_PREDICT,
        "request_timeout_s": REQUEST_TIMEOUT_S,
        "ctx_observed_max_prompt_tokens": max(
            [r.get("prompt_tokens") or 0 for r in checked] or [0]),
        "reranker": reranker,
        "claims": n_claims,
        "citations": len(results),
        "checked": len(checked),
        "not_in_corpus": len(results) - len(checked),
        "verdict_counts": dict(vcounts),
        # Covers this session only. When resumed_pairs > 0 it is not the total run time.
        "wall_seconds": round(wall_s, 1),
        "resumed_pairs": resumed,
        "mean_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
        "total_gen_tokens": sum(gen) if gen else None,
        "retrieval": {"verify_n_results": 20, "verify_mmr_k": 6},
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("claims", type=Path, nargs="?",
                        default=Path(__file__).parent / "claims.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "citation_report.md")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N claim-citation pairs (for testing).")
    parser.add_argument("--chroma-dir", type=Path, default=None,
                        help="Vector-store location (default: config.CHROMA_DIR). "
                             "Use the same value as for ingest.py.")
    parser.add_argument("--collection", default=None,
                        help="Collection name (default: config.COLLECTION_NAME). "
                             "Use the same value as for ingest.py.")
    parser.add_argument("--replicate", type=int, default=1,
                        help="Replicate number. Recorded in every row and in the resume signature, "
                             "so one replicate cannot continue another's checkpoint. Give each "
                             "replicate its own --output directory.")
    parser.add_argument("--think", action="store_true",
                        help="Enable the model's chain-of-thought before answering (slower).")
    parser.add_argument("--reasoning", choices=["low", "medium", "high"], default=None,
                        help="Reasoning-effort level, for models that expose one (gpt-oss). Sets "
                             "think=<level> rather than on/off. Mutually exclusive with --think. "
                             "Recorded in the results CSV, the run metadata and the resume "
                             "signature.")
    parser.add_argument("--scheme", choices=["legacy4", "lancet3"], default="legacy4",
                        help="Verdict scheme. legacy4 = four verdicts (Supports, Partially supports, "
                             "Contradicts, Insufficient evidence; default). lancet3 = the study's "
                             "three-level substantiation scheme, which takes its prompt from "
                             "prompts.py and ignores --prompt-version.")
    parser.add_argument("--prompt-version", type=int, choices=[1, 2], default=2,
                        help="(legacy4 only) 1 = the first prompt, 2 = the prompt with an ordered "
                             "decision procedure (default).")
    parser.add_argument("--model", default=None,
                        help="Override the verdict LLM (default: config.LLM_MODEL). "
                             "Embeddings are unchanged. e.g. --model gemma4:31b")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE,
                        help=f"Sampling temperature (default: {TEMPERATURE} = greedy). "
                             "Not sent to API models.")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Sampling seed (default: {SEED})")
    parser.add_argument("--num-ctx", type=int, default=None,
                        help=f"Context window (Ollama num_ctx). Default: the server's default for "
                             f"the model. Use at least {MIN_SAFE_CTX} to fit the study prompts. "
                             f"Recorded in the resume signature.")
    parser.add_argument("--request-timeout", type=int, default=REQUEST_TIMEOUT_S,
                        help=f"Time limit in seconds for one request to a local model (default: "
                             f"{REQUEST_TIMEOUT_S}). Must exceed num_predict divided by the "
                             f"model's decode rate; otherwise a generation that would reach the "
                             f"token cap stops the run instead of being recorded.")
    parser.add_argument("--num-predict", type=int, default=NUM_PREDICT,
                        help=f"Maximum generated tokens (default: {NUM_PREDICT}). Recorded in the "
                             f"run metadata.")
    parser.add_argument("--no-rerank", action="store_true",
                        help="Disable the cross-encoder reranker and use MMR instead.")
    parser.add_argument("--condition", choices=prompts.CONDITIONS, default="zeroshot",
                        help="(lancet3 only) Prompt condition. 'cot' and 'fewshot-cot' ask for "
                             "chain-of-thought in the prompt, for models with no native reasoning "
                             "setting. Few-shot examples come from a development manuscript "
                             "outside the study sample. Recorded, as prompt_version, in the run "
                             "metadata and the resume signature.")
    parser.add_argument("--only", default=None, metavar="CSV",
                        help="Run only the pair_ids listed in a CSV with a 'pair_id' column, such "
                             "as study/sample_manifest.csv.")
    parser.add_argument("--only-manuscript", default=None,
                        help="With --only: keep just this manuscript's rows.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from its <output>.partial.jsonl "
                             "checkpoint. Refused if the checkpoint was written with different "
                             "settings. Without this flag an existing checkpoint is deleted and "
                             "the run starts over.")
    args = parser.parse_args()

    if args.think and args.reasoning:
        parser.error("--think and --reasoning are mutually exclusive "
                     "(--reasoning sets the think level)")
    REPLICATE = args.replicate
    if args.think:
        THINK = True
    elif args.reasoning:
        THINK = args.reasoning
    if args.model:
        LLM_MODEL = args.model

    TEMPERATURE = args.temperature
    SEED = args.seed
    MANUSCRIPT = args.only_manuscript or ""
    NUM_CTX = args.num_ctx
    NUM_PREDICT = args.num_predict
    REQUEST_TIMEOUT_S = args.request_timeout

    # frontier_client sends no temperature, seed or context size, so these are blanked to keep the
    # CSV and metadata from recording settings that were not applied. This has to follow the
    # assignments above, which would otherwise overwrite it.
    _fspec = _frontier_spec(LLM_MODEL)
    if _fspec is not None:
        SEED = None
        if not _fspec.get("accepts_temperature") or THINK:
            TEMPERATURE = None
        NUM_CTX = None
    SCHEME = args.scheme
    if SCHEME == "lancet3":
        # The prompt carries the condition. Native reasoning is set separately, by --think or
        # --reasoning.
        VERDICT_PROMPT, PROMPT_VERSION = prompts.build(args.condition)
    else:
        if args.condition != "zeroshot":
            sys.exit("--condition applies to --scheme lancet3 only; legacy4 uses --prompt-version.")
        PROMPT_VERSION = args.prompt_version
        VERDICT_PROMPT = PROMPT_V1 if PROMPT_VERSION == 1 else PROMPT_V2

    # query.retrieve() reads its own module globals, so overrides are applied to both modules.
    import query
    if args.no_rerank:
        query.USE_RERANKER = False
    if args.chroma_dir:
        CHROMA_DIR = args.chroma_dir
        query.CHROMA_DIR = args.chroma_dir
    if args.collection:
        COLLECTION_NAME = args.collection
        query.COLLECTION_NAME = args.collection

    if not args.claims.exists():
        print(f"File not found: {args.claims}. Run parse_claims.py first.")
        sys.exit(1)

    data = json.loads(args.claims.read_text(encoding="utf-8"))
    claims = data["claims"]
    reference_map = data.get("reference_map", {})

    if args.only:
        # Filtering before the run avoids spending model time on pairs with no expert label.
        keep = set()
        with open(args.only, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if args.only_manuscript and row.get("manuscript") != args.only_manuscript:
                    continue
                pid = (row.get("pair_id") or "").strip()
                if pid:
                    keep.add(pid)
        if not keep:
            sys.exit(f"--only {args.only} selected no pairs"
                     + (f" for manuscript {args.only_manuscript}" if args.only_manuscript else "")
                     + " — refusing to run, since an empty filter would otherwise look like a "
                       "completed run with nothing in it.")
        before = len(claims)
        claims = [c for c in claims if c.get("pair_id") in keep]
        print(f"--only {os.path.basename(args.only)}: {len(claims)} of {before} pairs kept"
              + (f" ({args.only_manuscript})" if args.only_manuscript else ""))
        if not claims:
            sys.exit("None of this claims file's pairs are in the filter — wrong manuscript?")

    if args.limit:
        claims = claims[: args.limit]

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    sources = list_sources(collection)

    ckpt_path = args.output.with_suffix(".partial.jsonl")
    signature = _run_signature(collection)
    done: dict[str, dict] = {}
    if args.resume:
        done = load_checkpoint(ckpt_path, signature)
        if done:
            print(f"Resuming from {ckpt_path.name}: "
                  f"{len(done)} of {len(claims)} pairs already done.")
        else:
            print(f"No checkpoint at {ckpt_path.name} — starting fresh.")
    elif ckpt_path.exists():
        ckpt_path.unlink()

    fresh = not done
    ckpt = ckpt_path.open("a", encoding="utf-8")
    if fresh:
        ckpt.write(json.dumps({"_kind": "signature", "signature": signature}) + "\n")
        ckpt.flush()

    run_t0 = time.perf_counter()
    results = []
    resumed = 0
    try:
        for i, claim in enumerate(claims, start=1):
            key = _pair_key(claim)
            if key in done:
                results.append(done[key])
                resumed += 1
                print(f"[{i}/{len(claims)}] (cached) {claim['claim'][:60]}")
                continue
            print(f"[{i}/{len(claims)}] {claim['claim'][:70]}")
            result = verify_claim(claim, reference_map, sources)
            verdict_label = (result["verdict"]
                             or ("not in corpus" if not result["in_corpus"] else "Unparsed"))
            print(f"    -> {verdict_label} ({result['matched_source'] or 'no match'})")
            results.append(result)
            # Written and synced before the next request, so an interruption loses at most one pair.
            ckpt.write(json.dumps({"_key": key, "result": result}, ensure_ascii=False) + "\n")
            ckpt.flush()
            os.fsync(ckpt.fileno())
    finally:
        ckpt.close()
    wall_s = time.perf_counter() - run_t0

    write_report(results, args.output)
    csv_path = args.output.with_suffix(".csv")
    write_results_csv(results, csv_path)
    meta_path = args.output.with_suffix(".meta.json")
    write_run_meta(results, meta_path, wall_s, resumed=resumed)
    print(f"\nReport written to {args.output}")
    print(f"Raw data written to {csv_path}")
    print(f"Run metadata written to {meta_path} "
          f"(wall {wall_s:.0f}s, model {LLM_MODEL}, think={THINK}, temp={TEMPERATURE})")
    if resumed:
        print(f"  ({resumed} pairs re-used from checkpoint; wall_seconds covers this session only)")
    print(f"Checkpoint kept at {ckpt_path.name} "
          f"(delete it, or omit --resume, to force a clean re-run)")

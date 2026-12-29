"""Extract claim-citation pairs from a manuscript PDF with a local language model.

Also builds a map from reference number to "Author Year" from the manuscript's reference list,
for manuscripts that use numbered citations. Writes a JSON file with two keys: "claims", one
entry per claim-citation pair, and "reference_map".

Usage:
    python parse_claims.py manuscript.pdf
    python parse_claims.py manuscript.pdf --sections introduction discussion
    python parse_claims.py manuscript.pdf --output claims.json
"""
import sys
import re
import json
import argparse
import itertools
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).parent))
from config import LLM_MODEL
from ingest import extract_pages, detect_section, CloudOnlyFileError

# Temperature and seed are fixed so that extraction is as repeatable as possible. Ollama samples
# by default, which gives a different set of pairs on each run.
LLM_OPTIONS = {"temperature": 0.0, "seed": 0}

DEFAULT_SECTIONS = ["introduction", "methods", "results", "results_discussion", "discussion",
                    "conclusion"]

CLAIM_EXTRACTION_PROMPT = """You are analyzing a section of a scientific manuscript to find claims that cite prior research.

For each specific factual or scientific claim that has an in-text citation, extract:
- "claim": the specific claim being made, written as a standalone, self-contained statement
- "citations": a JSON ARRAY of every citation attached to that claim, each exactly as it appears in
  the text (e.g. reference numbers like ["12", "15"], or author names + year like ["Vallbo et al. 1994"])

Rules:
- Only include claims that attribute a specific finding, statistic, mechanism, or result to a cited work.
- Skip generic statements with no citation, and skip citations that are purely method/protocol references with no factual claim attached.
- If a claim cites multiple references together (e.g. "(12, 15)"), that is ONE entry whose "citations"
  array holds every reference in the group — do NOT split it into separate entries. Keeping co-cited
  references together is important; they are counted and analysed as a group downstream.
- If the same citation supports multiple distinct claims, list those as separate entries.
- Return ONLY a JSON array. No commentary, no markdown code fences.
- If there are no citable claims, return: []

TEXT:
{text}

JSON:"""

REFERENCE_MAP_PROMPT = """The following is (part of) the References section of a scientific manuscript, where entries are numbered.

For each numbered entry, extract the reference number and a short "Author Year" identifier (first author's surname + publication year), e.g. "Vallbo 1994" or "Dillon 2020".

Return ONLY a JSON object mapping reference number (as a string) to the "Author Year" identifier. No commentary, no markdown code fences.

Example output: {{"1": "Vallbo 1994", "2": "Dillon 2020"}}

If this text does not look like a numbered reference list, return: {{}}

TEXT:
{text}

JSON:"""

_ENTRY_START_RE = re.compile(r"^\d{1,3}\.\s")


def segment_by_section(pages: list[dict]) -> dict[str, dict]:
    """Group manuscript text by section heading.

    Each section has its text joined into one string, its original lines (used to regroup numbered
    references), and its page numbers.
    """
    segments: dict[str, dict] = {}
    current_section = "frontmatter"
    for p in pages:
        for line in p["text"].split("\n"):
            heading = detect_section(line)
            if heading:
                current_section = heading
                continue
            line = line.strip()
            if not line:
                continue
            seg = segments.setdefault(current_section, {"lines": [], "pages": set()})
            seg["lines"].append(line)
            seg["pages"].add(p["page"])

    return {
        name: {"text": " ".join(s["lines"]), "lines": s["lines"], "pages": sorted(s["pages"])}
        for name, s in segments.items()
    }


def _strip_code_fence(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return raw


def extract_json_array(raw: str) -> list:
    raw = _strip_code_fence(raw)
    try:
        data = json.loads(raw, strict=False)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    start, end = raw.find("["), raw.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start : end + 1], strict=False)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return []


def extract_json_object(raw: str) -> dict:
    raw = _strip_code_fence(raw)
    try:
        data = json.loads(raw, strict=False)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start : end + 1], strict=False)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


_NUMERIC_GROUP_RE = re.compile(r"[\d\s,;\-‒–—]+")
_NUMERIC_RANGE_RE = re.compile(r"(\d+)\s*[\-‒–—]\s*(\d+)")


def _expand_citation_token(tok: str) -> list[str]:
    """Split a numbered citation group into individual reference numbers.

    '10, 11' gives 10 and 11, and '3-5' gives 3, 4 and 5. A token containing letters, such as
    'Smith, 2020', is returned unchanged.
    """
    if not _NUMERIC_GROUP_RE.fullmatch(tok):
        return [tok]
    out: list[str] = []
    for part in re.split(r"[;,]", tok):
        part = part.strip()
        if not part:
            continue
        m = _NUMERIC_RANGE_RE.fullmatch(part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a <= b and b - a <= 60:  # a reversed or very long range is kept as text
                out.extend(str(i) for i in range(a, b + 1))
            else:
                out.append(part)
        else:
            out.append(part)
    return out


def _citation_list(item: dict) -> list[str]:
    """Return the distinct citations of one extracted item, with numeric groups expanded.

    Accepts a "citations" list or a single "citation" string.
    """
    raw = item.get("citations", item.get("citation", []))
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []

    out, seen = [], set()
    for c in raw:
        c = str(c).strip().strip("()[]").strip()
        if not c:
            continue
        for tok in _expand_citation_token(c):
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def extract_claims_from_section(section: str, text: str, pages: list[int],
                                claim_counter: itertools.count) -> list[dict]:
    """Return one row per claim-citation pair in a section.

    The model returns one item per claim with all of its citations. Each citation becomes its own
    row, since each cited source is checked separately. `claim_id` links the rows of one claim,
    `co_cited_n` is the number of citations it has, and `co_cited_with` lists the others.
    """
    if not text.strip():
        return []

    prompt = CLAIM_EXTRACTION_PROMPT.format(text=text)
    response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}],
                           think=False, options=LLM_OPTIONS)
    items = extract_json_array(response.message.content)

    claims = []
    for item in items:
        claim = str(item.get("claim", "")).strip()
        citations = _citation_list(item)
        if not claim or not citations:
            continue

        claim_id = f"{section[:3]}{next(claim_counter):03d}"
        for k, citation in enumerate(citations, start=1):
            claims.append({
                "pair_id": f"{claim_id}.{k}",
                "claim_id": claim_id,
                "claim": claim,
                "citation": citation,
                "co_cited_n": len(citations),
                "co_cited_with": [c for c in citations if c != citation],
                "section": section,
                "manuscript_pages": pages,
            })
    return claims


def chunk_references(ref_lines: list[str], entries_per_chunk: int = 15) -> list[str]:
    """Join wrapped reference-list lines into numbered entries and batch the entries."""
    entries = []
    current: list[str] = []
    for line in ref_lines:
        if _ENTRY_START_RE.match(line) and current:
            entries.append(" ".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        entries.append(" ".join(current))

    return ["\n".join(entries[i : i + entries_per_chunk])
            for i in range(0, len(entries), entries_per_chunk)]


def extract_reference_map(ref_lines: list[str]) -> dict[str, str]:
    reference_map: dict[str, str] = {}
    for chunk_text in chunk_references(ref_lines):
        prompt = REFERENCE_MAP_PROMPT.format(text=chunk_text)
        response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}],
                               think=False, options=LLM_OPTIONS)
        reference_map.update(extract_json_object(response.message.content))
    return reference_map


def parse_manuscript(pdf_path: Path, sections: list[str] | None = None) -> dict:
    sections = sections or DEFAULT_SECTIONS
    pages = extract_pages(pdf_path)
    if not pages:
        print(f"No extractable text in {pdf_path}")
        return {"claims": [], "reference_map": {}}

    segments = segment_by_section(pages)

    reference_map: dict[str, str] = {}
    if "references" in segments:
        print("  Extracting reference map...")
        reference_map = extract_reference_map(segments["references"]["lines"])
        print(f"    mapped {len(reference_map)} reference(s)")

    all_claims = []
    claim_counter = itertools.count(1)
    for section in sections:
        if section not in segments:
            continue
        seg = segments[section]
        print(f"  Extracting claims from '{section}' ({len(seg['text'].split())} words)...")
        claims = extract_claims_from_section(section, seg["text"], seg["pages"], claim_counter)
        n_claims = len({c["claim_id"] for c in claims})
        n_bundled = len({c["claim_id"] for c in claims if c["co_cited_n"] > 1})
        print(f"    found {n_claims} claim(s) -> {len(claims)} pair(s) "
              f"({n_bundled} claim(s) co-cite multiple references)")
        all_claims.extend(claims)

    return {"claims": all_claims, "reference_map": reference_map}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manuscript", type=Path, help="Path to manuscript PDF")
    parser.add_argument("--sections", nargs="+", default=None,
                         help=f"Sections to scan (default: {' '.join(DEFAULT_SECTIONS)})")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "claims.json")
    args = parser.parse_args()

    if not args.manuscript.exists():
        print(f"File not found: {args.manuscript}")
        sys.exit(1)

    try:
        result = parse_manuscript(args.manuscript, sections=args.sections)
    except CloudOnlyFileError:
        print("File is a OneDrive cloud-only placeholder. "
              "Right-click -> 'Always keep on this device'.")
        sys.exit(1)

    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pairs = result["claims"]
    n_claims = len({c["claim_id"] for c in pairs})
    n_bundled = len({c["claim_id"] for c in pairs if c["co_cited_n"] > 1})
    print(f"\n{n_claims} claim(s) -> {len(pairs)} claim-citation pair(s) "
          f"and {len(result['reference_map'])} reference(s) written to {args.output}")
    if n_claims:
        print(f"  {n_bundled}/{n_claims} claim(s) co-cite multiple references "
              f"({len(pairs) / n_claims:.2f} lookups per claim)")

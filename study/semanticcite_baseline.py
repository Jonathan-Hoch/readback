"""Run the SemanticCite verdict model (Haan 2025, arXiv:2511.16198) on this study's pairs.

    python study/semanticcite_baseline.py --arm matched --all
    python study/semanticcite_baseline.py --arm temp06  --manuscript Gando-2018
    python study/semanticcite_baseline.py --score

SemanticCite judges citations against full text with fine-tuned local models and a four-class
scheme. Its published weights are run here in two stages, as in the original pipeline: a refiner
rewrites the claim as a standalone statement, then a checker classifies it.

The script replaces verify_citations.get_verdict, so source matching, retrieval and chunk formatting
are the same as for the model panel and only the model and prompt differ. SemanticCite's own
retrieval (dense, BM25 and reranking) is not run. The result therefore describes its verdict model
on this study's evidence, not the complete system.

Arms, all with the published weights and prompt:
  paper     the released Modelfile: temperature 0.6, num_ctx 4096
  matched   the panel's settings: temperature 0, num_ctx 32768
  temp06    the released temperature with the panel's context: temperature 0.6, num_ctx 32768

Many prompts in this study exceed 4096 tokens. With num_ctx set in the Modelfile, Ollama 0.32.12
rejects those requests with HTTP 400, so the paper arm cannot complete on these data.

Labels map to the three-level scheme as SUPPORTED to Fully substantiated, PARTIALLY_SUPPORTED to
Partially substantiated, and UNSUPPORTED to Unsubstantiated. UNCERTAIN is an abstention with no
equivalent; it is kept as its own outcome and reported as coverage.

The model card lists medical and health-related claim verification as out of scope. The task here is
checking whether a cited source supports a statement, which is the task the model was trained for,
but the disclaimer applies to how the results are read.

Reads study/sample_manifest.csv, study/<name>_claims.json and the study/chroma_scout vector store.
Writes one CSV per manuscript under study/semanticcite/results/<arm>/. Needs the three
semanticcite-4b models created in Ollama from the published weights.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS = {
    "paper":   "semanticcite-4b:paper",     # temp 0.6, ctx 4096 (released Modelfile)
    "matched": "semanticcite-4b:matched",   # temp 0,   ctx 32768
    "temp06":  "semanticcite-4b:temp06",    # temp 0.6, ctx 32768
}
REFINER = "hf.co/sebsigma/SemanticCite-Refiner-Qwen3-1B:Q4_K_M"
OUT_DIR = "study/semanticcite/results"
MANIFEST = "study/sample_manifest.csv"
CHROMA = "study/chroma_scout"
OLLAMA_DIR = os.path.join(os.environ.get("TEMP", "/tmp"), "ollama_0_32_12")
OLLAMA_HOST = "127.0.0.1:11435"

CROSSWALK = {
    "SUPPORTED": "Fully substantiated",
    "PARTIALLY_SUPPORTED": "Partially substantiated",
    "UNSUPPORTED": "Unsubstantiated",
    "UNCERTAIN": "UNCERTAIN",          # abstention, not a verdict
}

# Prompt text copied verbatim from tests/ollama_combined_pipeline.py in
# github.com/sebhaan/SemanticCite. Do not edit it: the model must be prompted as its authors do.
PREPROCESS_INSTRUCTION = """Process the following citation text by:
1. Removing any reference markers, author names, publication identifiers or citations (e.g., [1], (Smith, 2020), et al.)
2. Converting author-centered statements to fact-centered statements (often using passive voice)
3. Maintaining all numerical values, specific metrics, and factual details
4. Ensuring the claim stands alone as a verifiable statement

Return only the processed claim without any explanation or additional text."""

CLASSIFICATION_INSTRUCTION = """Analyze how well the following input citation claim is supported by the reference text snippets.

Classify the citation as one of:
SUPPORTED - Full alignment with source, complete representation
PARTIALLY_SUPPORTED - Core claim supported but missing critical information or oversimplified
UNSUPPORTED - Not found in source, contradicts reference, or misrepresentation
UNCERTAIN - Ambiguous claims, insufficient context, or unable to verify

You must respond with a valid JSON object:
{
    "classification": "SUPPORTED|PARTIALLY_SUPPORTED|UNSUPPORTED|UNCERTAIN",
    "reasoning": "Detailed explanation here",
    "confidence": 0.0
}

Only if Reference Document Information is available:
Use the Reference Document Information to understand the study context. When explaining your reasoning, mention if the citation claim fits the overall study described in the document information."""

ALPACA = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""


def child_env():
    """Return an environment that points at the pinned Ollama."""
    env = dict(os.environ)
    env["OLLAMA_HOST"] = OLLAMA_HOST
    env["PATH"] = OLLAMA_DIR + os.pathsep + env.get("PATH", "")
    return env


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def parse_classification(raw: str) -> tuple[str, str, float | None]:
    """Return (label, reasoning, confidence) parsed from a completion.

    The prompt asks for a JSON object. If none parses, the first bare label in the text is used, so
    that a formatting failure is not counted as a wrong answer.
    """
    blob = None
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            blob = json.loads(m.group(0))
        except ValueError:
            blob = None
    if isinstance(blob, dict):
        label = str(blob.get("classification", "")).strip().upper().replace(" ", "_")
        if label in CROSSWALK:
            conf = blob.get("confidence")
            return label, str(blob.get("reasoning", "")), (
                float(conf) if isinstance(conf, (int, float)) else None)
    m = re.search(r"\b(PARTIALLY[_ ]SUPPORTED|SUPPORTED|UNSUPPORTED|UNCERTAIN)\b", raw.upper())
    if m:
        return m.group(1).replace(" ", "_"), "", None
    return "UNPARSED", "", None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=sorted(MODELS), default="matched")
    ap.add_argument("--manuscript", help="one manuscript, e.g. Gando-2018")
    ap.add_argument("--all", action="store_true", help="every manuscript in the manifest")
    ap.add_argument("--refine", dest="refine", action="store_true", default=True,
                    help="run the refiner stage first, as in the original pipeline (default)")
    ap.add_argument("--no-refine", dest="refine", action="store_false",
                    help="skip the refiner stage (sensitivity check)")
    ap.add_argument("--replicate", type=int, default=1,
                    help="replicate index, added to the output directory name. Two runs of "
                         "--arm temp06 measure how often sampling at temperature 0.6 changes a "
                         "verdict.")
    ap.add_argument("--num-predict", type=int, default=2048,
                    help="generation cap in tokens (default 2048). The original pipeline uses 512, "
                         "which cut off the JSON in a three-pair test here. The classifications "
                         "were the same at both caps, but the reasoning and confidence were lost.")
    ap.add_argument("--score", action="store_true", help="summarize the labels collected so far")
    a = ap.parse_args()

    if a.score:
        return score()
    if not (a.manuscript or a.all):
        print(__doc__)
        return 0

    os.environ["OLLAMA_HOST"] = OLLAMA_HOST
    os.environ["PATH"] = OLLAMA_DIR + os.pathsep + os.environ.get("PATH", "")

    import chromadb
    import ollama
    import verify_citations as vc
    import query

    query.CHROMA_DIR = CHROMA
    vc.CHROMA_DIR = CHROMA
    client = ollama.Client(host=OLLAMA_HOST)
    model = MODELS[a.arm]

    def refine(text: str) -> str:
        """Rewrite a claim with the refiner, or return it unchanged if the reply is empty."""
        r = client.generate(
            model=REFINER,
            prompt=ALPACA.format(instruction=PREPROCESS_INSTRUCTION, input_text=text),
            options={"num_predict": 256},
        )
        return (r.response or "").strip() or text

    def semanticcite_verdict(claim: str, source: str, context: str) -> dict:
        """Stand in for verify_citations.get_verdict.

        `context` is the text from query.format_context. It is split at blank lines and renumbered
        in the "Reference Snippet N:" layout that SemanticCite uses.
        """
        processed = refine(claim) if a.refine else claim
        snippets = [s.strip() for s in re.split(r"\n\s*\n", context) if s.strip()]
        snippets_text = "\n\n".join(f"Reference Snippet {i}: {s}"
                                    for i, s in enumerate(snippets, 1))
        input_text = f"Claim: {processed}\n\n{snippets_text}"
        prompt = ALPACA.format(instruction=CLASSIFICATION_INSTRUCTION, input_text=input_text)

        # The original implementation sends the whole prompt as one user message. chat() also puts a
        # Qwen3 <think> block in message.thinking rather than in the completion. The thinking counts
        # toward num_predict.
        t0 = time.perf_counter()
        r = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                        options={"num_predict": a.num_predict})
        latency = round(time.perf_counter() - t0, 2)
        thinking = getattr(r.message, "thinking", None) or ""
        raw = (r.message.content or "").strip()
        label, reasoning, conf = parse_classification(raw)

        return {
            "verdict": CROSSWALK.get(label, "Unparsed"),
            "sc_label": label,
            "sc_confidence": conf,
            "explanation": reasoning,
            "evidence": "",
            "nuance": "",
            "raw_verdict": raw,
            "processed_claim": processed,
            "latency_s": latency,
            "gen_tokens": getattr(r, "eval_count", None),
            "prompt_tokens": getattr(r, "prompt_eval_count", None),
            "done_reason": getattr(r, "done_reason", None),
            "think_trace": thinking,
            "think_chars": len(thinking),
        }

    vc.get_verdict = semanticcite_verdict

    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    wanted = sorted({r["manuscript"] for r in rows}) if a.all else [a.manuscript]
    tag = (f"{a.arm}{'' if a.refine else '_norefine'}"
           f"{'' if a.num_predict == 2048 else f'_np{a.num_predict}'}"
           f"{'' if a.replicate == 1 else f'_r{a.replicate}'}")
    out_root = os.path.join(OUT_DIR, tag)
    os.makedirs(out_root, exist_ok=True)
    log(f"arm={a.arm} model={model} refine={a.refine} -> {out_root}")

    for man in wanted:
        short = man.lower().split("-")[0]
        out = os.path.join(out_root, f"{short}.csv")
        if os.path.exists(out):
            log(f"  {man}: already done, skipping")
            continue
        pairs = [r for r in rows if r["manuscript"] == man]
        query.COLLECTION_NAME = f"{short}_scout"
        vc.COLLECTION_NAME = f"{short}_scout"
        data = json.load(open(f"study/{short}_claims.json", encoding="utf-8"))
        by_id = {c.get("pair_id"): c for c in data["claims"]}
        # verify_claim needs the reference map and the source list, as in verify_citations.py.
        refmap = data.get("reference_map", {})
        collection = chromadb.PersistentClient(path=CHROMA).get_collection(f"{short}_scout")
        sources = vc.list_sources(collection)

        log(f"  {man}: {len(pairs)} pairs")
        got = []
        for p in pairs:
            claim = by_id.get(p["pair_id"])
            if claim is None:
                log(f"    !! pair {p['pair_id']} not in claims file, skipped")
                continue
            res = vc.verify_claim(claim, refmap, sources)
            res["manuscript"] = man
            res["pair_id"] = p["pair_id"]
            res["arm"] = a.arm
            res["replicate"] = a.replicate
            res["refined"] = a.refine
            got.append(res)
            print(f"    {p['pair_id']}: {res.get('sc_label')} -> {res.get('verdict')}", flush=True)

        if got:
            keys = sorted({k for r in got for k in r})
            with open(out, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
                w.writeheader()
                w.writerows(got)
            log(f"  wrote {out} ({len(got)} rows)")
    return 0


def score():
    """Print the label counts for each arm that has results."""
    import collections
    import glob
    if not os.path.isdir(OUT_DIR):
        print("nothing collected yet")
        return 0
    for arm in sorted(os.listdir(OUT_DIR)):
        rows = []
        for f in glob.glob(os.path.join(OUT_DIR, arm, "*.csv")):
            rows += list(csv.DictReader(open(f, encoding="utf-8")))
        if not rows:
            continue
        c = collections.Counter(r["sc_label"] for r in rows)
        n = len(rows)
        unc = c.get("UNCERTAIN", 0)
        print(f"\n{arm}  n={n}")
        for k in ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "UNCERTAIN", "UNPARSED"):
            if c.get(k):
                print(f"   {k:20s} {c[k]:4d}  ({c[k]/n:5.1%})")
        print(f"   committed (non-UNCERTAIN, non-UNPARSED): "
              f"{n - unc - c.get('UNPARSED', 0)}/{n}")
        print("   These are label counts only. Accuracy against the expert labels is computed by "
              "eval_harness.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

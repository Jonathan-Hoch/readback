"""Retrieve passages from the ingested papers, and answer a question from them.

verify_citations.py and baselines.py import retrieve(), which embeds a query, takes the nearest
passages from ChromaDB, and reranks them. Run as a script, this module sends the passages to the
local model and prints its answer with the sources.

Usage:
    python query.py "what is the reproducibility of MSNA during cold pressor test?"
    python query.py   # asks for the question
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import ollama
import chromadb

sys.path.insert(0, str(Path(__file__).parent))
from config import (CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, LLM_MODEL,
                    RETRIEVE_N, MMR_N, MMR_LAMBDA, USE_RERANKER)
import rerank


def cosine_sim(a: list[float], b: list[float]) -> float:
    a, b = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def mmr_rerank(query_emb: list[float], candidates: list[dict], k: int, lam: float) -> list[dict]:
    """Select k candidates by maximal marginal relevance.

    `lam` weights similarity to the query and 1 - `lam` weights dissimilarity to the candidates
    already selected.
    """
    embs = [c["embedding"] for c in candidates]
    selected: list[int] = []
    remaining = list(range(len(candidates)))

    for _ in range(min(k, len(candidates))):
        if not remaining:
            break

        if not selected:
            scores = [cosine_sim(query_emb, embs[i]) for i in remaining]
            best = remaining[int(np.argmax(scores))]
        else:
            mmr_scores = []
            for i in remaining:
                relevance = cosine_sim(query_emb, embs[i])
                redundancy = max(cosine_sim(embs[i], embs[j]) for j in selected)
                mmr_scores.append(lam * relevance - (1 - lam) * redundancy)
            best = remaining[int(np.argmax(mmr_scores))]

        selected.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected]


def list_sources(collection) -> list[str]:
    """Return the distinct source names in the collection, sorted."""
    data = collection.get(include=["metadatas"])
    return sorted(set(m["source"] for m in data["metadatas"]))


def resolve_source(collection, partial: str) -> str:
    """Return the one source name that contains `partial`, ignoring case.

    Raises ValueError if no source or more than one source matches.
    """
    sources = list_sources(collection)
    matches = [s for s in sources if partial.lower() in s.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"No source matches '{partial}'. Available sources:\n"
                         + "\n".join(sources))
    raise ValueError(f"'{partial}' matches multiple sources:\n" + "\n".join(matches))


def _build_where(source_filter: str | None, section_filter: str | list[str] | None) -> dict | None:
    clauses = []
    if source_filter:
        clauses.append({"source": source_filter})
    if section_filter:
        if isinstance(section_filter, str):
            clauses.append({"section": section_filter})
        else:
            clauses.append({"section": {"$in": list(section_filter)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve(
    question: str,
    source_filter: str | None = None,
    section_filter: str | list[str] | None = None,
    n_results: int = RETRIEVE_N,
    mmr_k: int = MMR_N,
) -> list[dict]:
    query_emb = ollama.embed(model=EMBED_MODEL, input=question).embeddings[0]

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    resolved_source = resolve_source(collection, source_filter) if source_filter else None

    query_kwargs = dict(
        query_embeddings=[query_emb],
        n_results=n_results,
        include=["documents", "metadatas", "embeddings"],
    )
    where = _build_where(resolved_source, section_filter)
    if where:
        query_kwargs["where"] = where

    results = collection.query(**query_kwargs)

    candidates = [
        {"text": doc, "meta": meta, "embedding": emb}
        for doc, meta, emb in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["embeddings"][0],
        )
    ]

    if not candidates:
        return []

    # The cross-encoder scores query and passage together, which ranks relevance better than
    # comparing embeddings. MMR is used if it is disabled or unavailable.
    if USE_RERANKER:
        scores = rerank.score(question, [c["text"] for c in candidates])
        if scores is not None:
            order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
            return [candidates[i] for i in order[: min(mmr_k, len(candidates))]]

    return mmr_rerank(query_emb, candidates, k=min(mmr_k, len(candidates)), lam=MMR_LAMBDA)


def format_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        source = c["meta"]["source"]
        pages = c["meta"]["pages"]
        section = c["meta"].get("section", "")
        section_str = f" | section: {section}" if section else ""
        parts.append(f"[{i}] {source} | pages {pages}{section_str}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def ask(question: str, source_filter: str | None = None,
        section_filter: str | list[str] | None = None) -> None:
    print("\nRetrieving relevant passages...", flush=True)
    try:
        chunks = retrieve(question, source_filter=source_filter, section_filter=section_filter)
    except ValueError as e:
        print(f"\n{e}")
        return

    if not chunks:
        print("No matching chunks found.")
        return

    context = format_context(chunks)

    prompt = (
        "You are a research assistant specializing in exercise physiology. "
        "Answer the question below using ONLY the provided context passages. "
        "Cite sources inline with bracket numbers like [1], [2]. "
        "If the context does not contain enough information to answer fully, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    print("Generating answer...\n")
    print("=" * 70)

    for chunk in ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        think=False,
    ):
        print(chunk.message.content, end="", flush=True)

    print("\n" + "=" * 70)

    print("\nSources:")
    for i, c in enumerate(chunks, start=1):
        print(f"  [{i}] {c['meta']['source']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*", help="Question to ask")
    parser.add_argument("--source",
                        help="Restrict retrieval to one paper (part of its source name)")
    parser.add_argument("--section",
                        help="Restrict retrieval to one section, e.g. methods, results, discussion")
    parser.add_argument("--chroma-dir", type=Path, default=None,
                        help="Vector-store location (default: config.CHROMA_DIR)")
    parser.add_argument("--collection", default=None,
                        help="Collection name (default: config.COLLECTION_NAME)")
    args = parser.parse_args()

    # retrieve() reads these module globals, so rebinding them here changes where it looks.
    if args.chroma_dir:
        CHROMA_DIR = args.chroma_dir
    if args.collection:
        COLLECTION_NAME = args.collection

    if args.question:
        question = " ".join(args.question)
    else:
        question = input("\nQuestion: ").strip()
        if not question:
            print("No question provided.")
            sys.exit(1)

    ask(question, source_filter=args.source, section_filter=args.section)

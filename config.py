"""Default paths, models and retrieval settings shared by the pipeline scripts."""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
# The vector store can be rebuilt with ingest.py. Use --chroma-dir to choose another location.
DATA_DIR = PROJECT_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Folder ingest.py reads when --papers-dir is not given.
PAPERS_DIR = PROJECT_DIR / "papers"

COLLECTION_NAME = "exercise_papers"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3.6:35b"

CHUNK_WORDS = 450
OVERLAP_WORDS = 80
# Interactive defaults. The study used 20 candidates and 6 passages, set in verify_citations.py.
RETRIEVE_N = 25   # candidates taken from ChromaDB before reranking
MMR_N = 12        # passages kept after reranking
MMR_LAMBDA = 0.6  # 0 = only diversity, 1 = only relevance

# Cross-encoder reranking of the retrieved candidates (ONNX through fastembed, on the CPU). If it
# is disabled or unavailable, passages are selected by maximal marginal relevance (MMR).
USE_RERANKER = True
RERANK_MODEL = "BAAI/bge-reranker-base"

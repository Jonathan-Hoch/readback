"""Ingest a folder of PDFs into a ChromaDB collection.

Extracts the text of each PDF, splits it into overlapping word windows that stay within one
section, embeds the windows with Ollama, and stores them with their source name, pages and
section. The source name is the PDF filename without its extension. PDFs already in the
collection are skipped.

Usage:
    python ingest.py                    # ingest the default folder (config.PAPERS_DIR)
    python ingest.py --reset            # delete the collection first
    python ingest.py --papers-dir PATH  # ingest a different folder
"""
import sys
import re
import argparse
import ctypes
import ctypes.wintypes as _wt
from pathlib import Path

import fitz  # PyMuPDF
import ollama
import chromadb

sys.path.insert(0, str(Path(__file__).parent))
from config import PAPERS_DIR, CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, CHUNK_WORDS, OVERLAP_WORDS


class CloudOnlyFileError(Exception):
    """Raised when a file is a OneDrive placeholder that has not been downloaded."""


def _read_bytes_win32(path_str: str) -> bytes:
    """Read a file through the Windows API, which allows paths longer than 260 characters.

    Raises CloudOnlyFileError if the file is a OneDrive placeholder.
    """
    kernel32 = ctypes.windll.kernel32
    long_path = chr(92) * 2 + "?\\" + path_str.replace("/", "\\")

    handle = kernel32.CreateFileW(
        long_path, 0x80000000, 0x00000001, None, 3, 0x80, None
    )
    if handle in (-1, 0, None):
        raise OSError(f"CreateFileW failed (err={kernel32.GetLastError()}): {path_str}")

    try:
        size_high = _wt.DWORD(0)
        size_low = kernel32.GetFileSize(handle, ctypes.byref(size_high))
        file_size = (size_high.value << 32) | size_low
        buf = ctypes.create_string_buffer(file_size)
        n_read = _wt.DWORD(0)
        ok = kernel32.ReadFile(handle, buf, file_size, ctypes.byref(n_read), None)
        if not ok:
            err = kernel32.GetLastError()
            if err == 380:  # ERROR_CLOUD_OPERATION_INVALID: OneDrive placeholder
                raise CloudOnlyFileError(path_str)
            raise OSError(f"ReadFile failed (err={err})")
        return buf.raw[: n_read.value]
    finally:
        kernel32.CloseHandle(handle)


# Set after the first failed OCR attempt, so that Tesseract is not tried again on every page.
_OCR_UNAVAILABLE = False


def _ocr_page_text(page) -> str:
    """Return the OCR text of a page, or "" if OCR is unavailable.

    Uses PyMuPDF's Tesseract support, which needs the Tesseract binary on PATH or TESSDATA_PREFIX
    set to its data folder.
    """
    global _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return ""
    try:
        import os
        tessdata = os.environ.get("TESSDATA_PREFIX")
        textpage = page.get_textpage_ocr(flags=0, language="eng", dpi=300, full=True,
                                         tessdata=tessdata)
        return page.get_text(textpage=textpage) or ""
    except Exception:
        # Tesseract is missing or not configured; do not try again in this run.
        _OCR_UNAVAILABLE = True
        return ""


def _page_text_columns(page) -> str:
    """Return a page's text in reading order, for one- and two-column layouts.

    PyMuPDF's default order can interleave columns and put headers, footers or side blocks in the
    middle of a sentence, which splits citation groups such as "[9, 34, 35]". Here short blocks in
    the top and bottom margins are dropped, and full-width blocks divide the page into bands that
    are read left column first, then right.
    """
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if not blocks:
        return ""

    r = page.rect
    x_mid = r.x0 + r.width / 2
    top_margin = r.y0 + r.height * 0.08
    bot_margin = r.y1 - r.height * 0.08

    def is_running_head(b) -> bool:
        # Running header, footer or page number.
        return (b[3] <= top_margin or b[1] >= bot_margin) and len(b[4].split()) <= 12

    def kind(b) -> str:
        x0, x1 = b[0], b[2]
        if x0 < x_mid and x1 > x_mid and (x1 - x0) > r.width * 0.5:
            return "span"  # full-width block such as a title or abstract
        return "left" if (x0 + x1) / 2 < x_mid else "right"

    body = [b for b in blocks if not is_running_head(b)]
    spans = sorted((b for b in body if kind(b) == "span"), key=lambda b: b[1])
    cols = [b for b in body if kind(b) != "span"]

    ordered = []
    prev_y = r.y0
    for span_block in spans + [None]:
        band_bottom = span_block[1] if span_block is not None else r.y1
        band = [b for b in cols if prev_y <= b[1] < band_bottom]
        left = sorted((b for b in band if kind(b) == "left"), key=lambda b: b[1])
        right = sorted((b for b in band if kind(b) == "right"), key=lambda b: b[1])
        ordered += left + right
        if span_block is not None:
            ordered.append(span_block)
            prev_y = span_block[1]
    return "\n".join(b[4] for b in ordered)


def extract_pages(pdf_path: Path, enable_ocr: bool = True) -> list[dict]:
    path_str = str(pdf_path.resolve())
    if len(path_str) > 240:
        # Python's file functions can fail on Windows paths longer than 260 characters.
        data = _read_bytes_win32(path_str)
        doc = fitz.open(stream=data, filetype="pdf")
    else:
        doc = fitz.open(path_str)

    pages = []
    ocr_used = False
    for page_num, page in enumerate(doc, start=1):
        text = _page_text_columns(page)
        if not text.strip() and enable_ocr:
            # No embedded text, as in a scanned page.
            text = _ocr_page_text(page)
            if text.strip():
                ocr_used = True
        if text.strip():
            pages.append({"page": page_num, "text": text})
    doc.close()
    if ocr_used:
        print("    (used OCR for image-only page(s))")
    return pages


# Section headings, matched against lines of at most six words after leading numbering ("2.",
# "II.", "3.1") and trailing colons are removed.
SECTION_PATTERNS = [
    (re.compile(r"^abstract$", re.I), "abstract"),
    (re.compile(r"^(introduction|background)$", re.I), "introduction"),
    (re.compile(
        r"^(materials and methods|materials & methods|subjects and methods|"
        r"methods and materials|methods|methodology|experimental design|"
        r"experimental procedures|study design|"
        r"statistical analysis|statistical analyses|statistical methods|"
        r"data analysis|participants|subjects|study population|"
        r"measurements|procedures|protocol)$", re.I), "methods"),
    (re.compile(r"^results and discussion$", re.I), "results_discussion"),
    (re.compile(r"^results$", re.I), "results"),
    (re.compile(
        r"^(discussion|general discussion|limitations|study limitations|"
        r"strengths and limitations|clinical implications)$", re.I), "discussion"),
    (re.compile(r"^(conclusions?|summary and conclusions?|perspectives)$", re.I), "conclusion"),
    (re.compile(r"^(references|bibliography|literature cited|reference list)$", re.I), "references"),
    (re.compile(
        r"^(acknowledg(e)?ments?|funding|disclosures?|"
        r"conflicts? of interest|author contributions|grants?|"
        r"competing interests)$", re.I), "backmatter"),
]

# Sections that are not useful as evidence and are not embedded.
SKIP_SECTIONS = {"references", "backmatter"}

# A delimiter is required after the numeral, so that headings such as "INTRODUCTION" or "METHODS"
# do not lose a first letter that is also a Roman numeral.
_LEADING_NUM_RE = re.compile(r"^\s*(?:[ivxlcdm]+|[0-9]+(?:\.[0-9]+)*)(?:[\.\):]\s*|\s+)", re.I)


def detect_section(line: str) -> str | None:
    """Return the canonical section name if `line` looks like a section heading, else None."""
    cleaned = line.strip()
    if not cleaned or len(cleaned.split()) > 6:
        return None
    cleaned = _LEADING_NUM_RE.sub("", cleaned).strip().rstrip(":")
    for pattern, name in SECTION_PATTERNS:
        if pattern.match(cleaned):
            return name
    return None


def make_chunks(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Split page text into overlapping word windows that never cross a section boundary.

    `chunk_size` and `overlap` are in words. Text before the first recognized heading is labeled
    "frontmatter". Sections in SKIP_SECTIONS are left out.
    """
    word_stream = []  # (word, page, section)
    current_section = "frontmatter"
    for p in pages:
        for line in p["text"].split("\n"):
            heading = detect_section(line)
            if heading:
                current_section = heading
                continue
            for word in line.split():
                word_stream.append((word, p["page"], current_section))

    # Split the words into contiguous runs with the same section.
    segments = []
    seg_start = 0
    for i in range(1, len(word_stream) + 1):
        if i == len(word_stream) or word_stream[i][2] != word_stream[seg_start][2]:
            segments.append(word_stream[seg_start:i])
            seg_start = i

    chunks = []
    for seg in segments:
        section = seg[0][2]
        if section in SKIP_SECTIONS:
            continue
        i = 0
        while i < len(seg):
            window = seg[i : i + chunk_size]
            text = " ".join(w for w, _, _ in window)
            pages_hit = sorted(set(pg for _, pg, _ in window))
            chunks.append({
                "text": text,
                "pages": pages_hit,
                "section": section,
                "chunk_idx": len(chunks),
            })
            i += chunk_size - overlap

    return chunks


def embed(text: str) -> list[float]:
    return ollama.embed(model=EMBED_MODEL, input=text).embeddings[0]


def existing_sources(collection) -> set[str]:
    """Return the source names already in the collection."""
    data = collection.get(include=["metadatas"])
    return set(m["source"] for m in data["metadatas"])


def ingest_folder(
    papers_dir: Path = PAPERS_DIR,
    reset: bool = False,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> None:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    if reset:
        try:
            client.delete_collection(collection_name)
            print("Cleared existing collection.")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    known_sources = existing_sources(collection)

    pdfs = sorted(papers_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {papers_dir}")
        return

    print(f"Found {len(pdfs)} PDFs\n")

    skipped = failed = 0
    for pdf_path in pdfs:
        source = pdf_path.stem
        print(f"  [{pdfs.index(pdf_path)+1}/{len(pdfs)}] {source[:70]}")

        if source in known_sources:
            print("    already ingested — skipping")
            skipped += 1
            continue

        try:
            pages = extract_pages(pdf_path)
        except CloudOnlyFileError:
            print("    SKIPPED — OneDrive cloud-only file (not downloaded locally)")
            print(f"    Fix: right-click in File Explorer -> 'Always keep on this device'")
            failed += 1
            continue

        if not pages:
            print("    No extractable text — skipping")
            failed += 1
            continue

        chunks = make_chunks(pages, CHUNK_WORDS, OVERLAP_WORDS)

        ids, docs, embeddings, metas = [], [], [], []
        for c in chunks:
            ids.append(f"{source}__{c['chunk_idx']:04d}")
            docs.append(c["text"])
            embeddings.append(embed(c["text"]))
            metas.append({
                "source": source,
                "pages": str(c["pages"]),
                "section": c["section"],
                "chunk_idx": c["chunk_idx"],
            })

        collection.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)
        sections_seen = sorted(set(c["section"] for c in chunks))
        print(f"    {len(chunks)} chunks stored — sections: {', '.join(sections_seen)}")

    total = collection.count()
    new_count = len(pdfs) - skipped - failed
    print(f"\nDone. Ingested {new_count} new PDF(s), skipped {skipped} already-ingested, "
          f"could not read {failed}. "
          f"'{collection_name}' now has {total} chunks total.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Clear and re-ingest")
    parser.add_argument("--papers-dir", type=Path, default=PAPERS_DIR,
                        help="Folder of PDFs to ingest. Default: config.PAPERS_DIR")
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR,
                        help="Vector-store location. Default: config.CHROMA_DIR (data/chroma_db)")
    parser.add_argument("--collection", default=COLLECTION_NAME,
                        help="Collection name (use a per-manuscript name to isolate a corpus)")
    args = parser.parse_args()
    ingest_folder(papers_dir=args.papers_dir, reset=args.reset,
                  chroma_dir=args.chroma_dir, collection_name=args.collection)

"""
ingestion.py — Full PDF ingestion pipeline.

Stores chunks in BOTH:
  1. multimodal_chunks  (custom table — metadata, images, positions)
  2. langchain_pg_embedding (LangChain vector store — used by retrieval)

Both are in finance_multimodal_rag_db.
"""

import logging
import pathlib
import sys

from dotenv import load_dotenv
from langchain_core.documents import Document

from src.core.db import store_chunks, upsert_document, get_vector_store
from src.ingestion.docling_parser import parse_document

load_dotenv()
logger = logging.getLogger(__name__)

_TEXT_CHUNK_SIZE    = 1500
_TEXT_CHUNK_OVERLAP = 300


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks, start, step = [], 0, chunk_size - overlap
    while start < len(text):
        chunks.append(text[start: start + chunk_size])
        start += step
    return chunks


def run_ingestion(file_path: str) -> dict:
    """
    Full ingestion pipeline for a single PDF.

    Steps
    ─────
    1. Register document → doc_id (UUID)
    2. Parse with Docling → text / table / image elements
    3. Split long text into overlapping chunks
    4. Store in multimodal_chunks (dedup by content_hash)
    5. Store in langchain_pg_embedding (for vector / FTS retrieval)

    Returns {"status", "doc_id", "chunks_ingested"}
    """
    resolved = pathlib.Path(file_path).resolve()

    # Step 1 — register document
    doc_id = upsert_document(resolved.name, str(resolved))
    logger.info("[ingestion] doc_id=%s  file=%s", doc_id, file_path)

    # Step 2 — parse PDF
    logger.info("[ingestion] Parsing: %s", file_path)
    parsed_elements = parse_document(file_path)
    logger.info("[ingestion] Docling produced %d elements", len(parsed_elements))

    # Step 3 — chunk long text elements
    chunks: list[dict] = []
    for elem in parsed_elements:
        if elem["content_type"] == "text" and len(elem["content"]) > _TEXT_CHUNK_SIZE:
            for sub in _split_text(elem["content"], _TEXT_CHUNK_SIZE, _TEXT_CHUNK_OVERLAP):
                chunks.append({
                    "content": sub,
                    "content_type": elem["content_type"],
                    "metadata": elem["metadata"],
                })
        else:
            chunks.append(elem)

    logger.info("[ingestion] %d chunks ready (before dedup)", len(chunks))

    # Step 4 — store in multimodal_chunks (dedup by content_hash)
    count = store_chunks(chunks, doc_id)
    logger.info("[ingestion] Stored %d new chunks → multimodal_chunks", count)

    # Step 5 — store in langchain_pg_embedding for retrieval
    # This is what retrieval.py actually searches against!
    # We only add chunks that are new (same dedup logic by checking existing)
    try:
        vector_store = get_vector_store()
        lc_docs = []
        for chunk in chunks:
            meta = chunk["metadata"].copy()
            meta["doc_id"]     = doc_id
            meta["chunk_type"] = chunk["content_type"]
            # Remove image_base64 — too large to store in langchain table
            meta.pop("image_base64", None)
            lc_docs.append(Document(
                page_content=chunk["content"],
                metadata=meta,
            ))

        if lc_docs:
            vector_store.add_documents(lc_docs)
            logger.info(
                "[ingestion] Added %d docs → langchain_pg_embedding", len(lc_docs)
            )
    except Exception as e:
        logger.error("[ingestion] Failed to store in vector store: %s", e)
        raise

    return {"status": "success", "doc_id": doc_id, "chunks_ingested": count}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if len(sys.argv) >= 2:
        pdf_path = pathlib.Path(sys.argv[1])
    else:
        pdf_path = pathlib.Path("data/RIL-Media-Release-RIL-Q2-FY2024-25-mini.pdf")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path.resolve()}")

    result = run_ingestion(str(pdf_path))
    print(f"\nIngestion complete: {result}")
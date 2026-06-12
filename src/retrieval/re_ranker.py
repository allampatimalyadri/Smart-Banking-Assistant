"""
re_ranker.py — Cohere cross-encoder reranker.

Accepts either:
  • list[Document]  (LangChain documents)
  • list[dict]      with "content" key  (raw retrieval dicts)

Always returns list[Document] sorted by relevance score (best first).

Why a cross-encoder?
────────────────────
A cross-encoder sees the (query, document) pair together and outputs a
relevance score — far more accurate than cosine similarity from a
bi-encoder.

Cost vs LLM
───────────
Cohere rerank-v3.5:  ~$0.001 / 1 000 docs   ← used here
GPT-4o-mini:         ~$0.150 / 1 M tokens
"""

import logging
import os

import cohere
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()
logger = logging.getLogger(__name__)

RERANK_MODEL = "rerank-v3.5"
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "10"))


def _to_documents(docs: list) -> list[Document]:
    """Normalise list[dict | Document] → list[Document]."""
    result = []
    for d in docs:
        if isinstance(d, Document):
            result.append(d)
        elif isinstance(d, dict):
            result.append(
                Document(
                    page_content=d.get("content", ""),
                    metadata=d.get("metadata", {}),
                )
            )
        else:
            logger.warning("[reranker] Unexpected doc type: %s — skipping", type(d))
    return result


def rerank_documents(
    query: str,
    docs: list,          # list[Document] | list[dict]
    top_n: int = RERANK_TOP_N,
) -> list[Document]:
    """
    Rerank candidate documents using the Cohere cross-encoder.

    Args:
        query:  The user's search query.
        docs:   Candidate documents (Document or dict with 'content' key).
        top_n:  Maximum number of documents to return.

    Returns:
        Top-n Documents sorted by Cohere relevance score (best first).
    """
    if not docs:
        logger.warning("[reranker] No docs to rerank.")
        return []

    normalised = _to_documents(docs)
    if not normalised:
        return []

    co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

    response = co.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=[d.page_content for d in normalised],
        top_n=min(top_n, len(normalised)),
    )

    reranked = [normalised[r.index] for r in response.results]

    top_score = response.results[0].relevance_score if response.results else 0.0
    logger.info(
        "[reranker] %d → %d docs  |  top_score=%.4f",
        len(normalised), len(reranked), top_score,
    )
    for i, r in enumerate(response.results):
        logger.debug(
            "  Rank %d | score=%.4f | original_index=%d",
            i + 1, r.relevance_score, r.index,
        )

    return reranked
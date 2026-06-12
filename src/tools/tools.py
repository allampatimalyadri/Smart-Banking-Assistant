"""
tools.py — Shared state schema + retrieval node for LangGraph pipelines.

RAGState is used by the Streamlit pipeline (retrieval → rerank → token_guard
→ stream_answer).  The main agent uses MessagesState (in agent.py).

token_guard_node is also exported from agent.py for convenience — both point
to the same implementation so there is no duplication.
"""

from typing import Any
from typing_extensions import TypedDict

from langchain_core.documents import Document

from src.retrieval.retrieval import query_documents_multi, split_compound_query


# ─────────────────────────────────────────────────────────────────────────────
# STATE SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    # ── Core ──────────────────────────────────────────────────────────────────
    query:       str
    sub_queries: list[str]

    # ── Router ────────────────────────────────────────────────────────────────
    # "document"   → RAG pipeline  (vector_search → rerank → token_guard → stream_answer)
    # "structured" → NL2SQL pipeline (nl2sql → END)
    route: str

    # ── RAG pipeline ──────────────────────────────────────────────────────────
    retrieved_docs: list[Document]
    reranked_docs:  list[Document]
    ctx_tokens:     int

    # ── NL2SQL pipeline ───────────────────────────────────────────────────────
    generated_sql: str   # SQL produced by the LLM
    sql_result:    str   # raw string returned by SQLDatabase.run()

    # ── Shared output ─────────────────────────────────────────────────────────
    response: dict[str, Any]


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL NODE
# ─────────────────────────────────────────────────────────────────────────────

def vector_search_node(state: RAGState) -> RAGState:
    """
    LangGraph node — retrieve candidate documents for the RAG pipeline.

    Uses query_documents_multi() which:
      1. Detects compound questions via regex
      2. Splits into sub-queries if needed
      3. Retrieves for each sub-query separately
      4. Merges + deduplicates results
      5. TF-IDF pre-filters the merged pool (zero API cost)
    """
    query       = state["query"]
    sub_queries = split_compound_query(query)
    raw_results = query_documents_multi(query, k=20)

    docs = [
        Document(
            page_content=r["content"],
            metadata=r.get("metadata", {}),
        )
        for r in raw_results
    ]

    return {
        **state,
        "sub_queries":    sub_queries,
        "retrieved_docs": docs,
    }
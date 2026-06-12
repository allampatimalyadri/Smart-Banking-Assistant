"""
retrieval.py — Production-ready multi-mode retrieval for RAG + ToolNode.

Logging
───────
Do NOT call logging.basicConfig() here.
main.py owns all logging via dictConfig().

DSN lazy-loading fix
─────────────────────
Original code had:
    _DSN_KWARGS = _get_dsn_kwargs()   ← module-level, runs at import time

If this module is imported before load_dotenv() completes (e.g. during
uvicorn worker startup or test collection), PG_CONNECTION_STRING is ""
and _get_dsn_kwargs() raises EnvironmentError or returns empty strings,
breaking every psycopg.connect() call silently.

Fix: call _get_dsn_kwargs() inside each function that needs it, so it
is only evaluated on the first real request, after .env is loaded.
"""

import logging
import re

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.core.db import get_vector_store, _get_dsn_kwargs

load_dotenv()

# Logger configured by main.py dictConfig — __name__ = "src.retrieval.retrieval"
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

_EXACT_RE = re.compile(r"(?:[A-Z]{2,6}-\d{4}-[\w-]+|\b\d{6,}\b)")
_FISCAL_RE = re.compile(r"(?:\bQ[1-4]\b|\bFY\d{2,4}\b)")
_ALLCAPS_RE = re.compile(r"\b[A-Z]{2,}\b(?:\s+[A-Z]{2,}\b)+")
_MULTI_RE = re.compile(
    r"(?:\band\b\s+(?:what|how|why|when|where|who|which|is|are|do|does|can)"
    r"|[?]\s+(?:what|how|why|when|where|who|which|is|are|do|does|can)"
    r"|(?:also|additionally)\s+(?:what|how|why|when|where|who))",
    re.IGNORECASE,
)


# ─────────────────────────────────────────────────────────────────────────────
# TF-IDF FILTER
# ─────────────────────────────────────────────────────────────────────────────


def tfidf_prefilter(query: str, candidates: list[dict], top_n: int = 15) -> list[dict]:
    if not candidates or len(candidates) <= top_n:
        return candidates
    try:
        texts = [c["content"] for c in candidates]
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(texts + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [c for _, c in ranked[:top_n]]
    except Exception as e:
        logger.warning("[retrieval] TF-IDF failed: %s", e)
        return candidates


# ─────────────────────────────────────────────────────────────────────────────
# QUERY SPLIT
# ─────────────────────────────────────────────────────────────────────────────


def split_compound_query(query: str) -> list[str]:
    q = query.strip()
    if q.count("?") >= 2:
        parts = [p.strip() + "?" for p in q.split("?") if p.strip()]
        return parts if len(parts) >= 2 else [q]
    if _MULTI_RE.search(q):
        parts = re.split(r"\s+and\s+", q, flags=re.IGNORECASE)
        return [p.strip() for p in parts if p.strip()]
    return [q]


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────


def regex_classify(query: str) -> str:
    q = query.strip()
    if _EXACT_RE.search(q):
        return "exact"
    if _ALLCAPS_RE.search(q) or _FISCAL_RE.search(q):
        return "hybrid"
    if len(q.split()) <= 4:
        return "hybrid"
    return "vector"


# ─────────────────────────────────────────────────────────────────────────────
# EXACT SEARCH (FTS)
# ─────────────────────────────────────────────────────────────────────────────


def exact_search(query: str, k: int = 20) -> list[dict]:
    # BUG FIX: _get_dsn_kwargs() called here (lazy) not at module level
    dsn = _get_dsn_kwargs()
    sql = """
        SELECT e.document AS content, e.cmetadata AS metadata,
               ts_rank(to_tsvector('english', e.document),
               plainto_tsquery('english', %(q)s)) AS score
        FROM langchain_pg_embedding e
        WHERE to_tsvector('english', e.document) @@ plainto_tsquery('english', %(q)s)
        ORDER BY score DESC LIMIT %(k)s;
    """
    with psycopg.connect(**dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, {"q": query, "k": k})
            rows = cur.fetchall()
    return [{"content": r["content"], "metadata": r["metadata"]} for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# FULL TEXT SEARCH
# ─────────────────────────────────────────────────────────────────────────────


def fts_search(query: str, k: int = 20) -> list[dict]:
    # BUG FIX: _get_dsn_kwargs() called here (lazy) not at module level
    dsn = _get_dsn_kwargs()
    sql = """
        SELECT e.document AS content, e.cmetadata AS metadata
        FROM langchain_pg_embedding e
        WHERE to_tsvector('english', e.document) @@ plainto_tsquery('english', %(q)s)
        LIMIT %(k)s;
    """
    with psycopg.connect(**dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, {"q": query, "k": k})
            return [
                {"content": r["content"], "metadata": r["metadata"]}
                for r in cur.fetchall()
            ]


# ─────────────────────────────────────────────────────────────────────────────
# HYBRID SEARCH (VECTOR + FTS + RRF)
# ─────────────────────────────────────────────────────────────────────────────

_RRF_K = 60


def hybrid_search(query: str, k: int = 20) -> list[dict]:
    vector_store = get_vector_store()
    vec_docs = vector_store.similarity_search(query, k=k * 2)
    fts_docs = fts_search(query, k=k * 2)

    scores: dict = {}
    store: dict = {}

    def _key(text: str, meta: dict) -> str:
        return str(meta.get("id") or hash(text[:200]))

    for i, d in enumerate(vec_docs):
        key = _key(d.page_content, d.metadata)
        scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + i)
        store[key] = {"content": d.page_content, "metadata": d.metadata}

    for i, d in enumerate(fts_docs):
        key = _key(d["content"], d["metadata"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + i)
        store[key] = d

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [store[k] for k, _ in ranked[:k]]


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR SEARCH
# ─────────────────────────────────────────────────────────────────────────────


def vector_search(query: str, k: int = 20) -> list[dict]:
    docs = get_vector_store().similarity_search(query, k=k)
    return [{"content": d.page_content, "metadata": d.metadata} for d in docs]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY
# ─────────────────────────────────────────────────────────────────────────────


def query_documents(query: str, k: int = 20) -> list[dict]:
    mode = regex_classify(query)
    logger.info("[retrieval] mode=%s  query='%s'", mode, query[:80])
    if mode == "exact":
        raw = exact_search(query, k)
    elif mode == "hybrid":
        raw = hybrid_search(query, k)
    else:
        raw = vector_search(query, k)
    return tfidf_prefilter(query, raw, k)


# ─────────────────────────────────────────────────────────────────────────────
# MULTI QUERY
# ─────────────────────────────────────────────────────────────────────────────


def query_documents_multi(query: str, k: int = 20) -> list[dict]:
    sub_queries = split_compound_query(query)
    if len(sub_queries) == 1:
        return query_documents(query, k)

    logger.info("[retrieval] multi-query: %d sub-queries", len(sub_queries))
    seen: set[str] = set()
    merged: list[dict] = []
    for q in sub_queries:
        for r in query_documents(q, k=k // len(sub_queries) + 5):
            key = r["content"][:200]
            if key not in seen:
                seen.add(key)
                merged.append(r)
    return tfidf_prefilter(query, merged, k)

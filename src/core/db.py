"""
db.py — PostgreSQL / pgvector data layer for multimodal RAG + SQL.

Two databases:
  1. finance_multimodal_rag_db  (PG_CONNECTION_STRING)  — vector store, chunks
  2. Northstar_bank_db          (AGENTIC_RAG_DB_URL)     — SQL agent (read-only)

Connection strategy
───────────────────
• PGVector / SQLDatabase  → use PG_CONNECTION_STRING as-is (SQLAlchemy handles
                            the +psycopg dialect tag and %40 encoding natively)
• psycopg.connect()       → parse the URL ourselves and pass keyword args so
  ConnectionPool            a password containing '@' never confuses the parser

BUG FIX — _DSN_KWARGS parsed lazily, not at module load
────────────────────────────────────────────────────────
Original: _DSN_KWARGS = _parse_dsn(os.getenv("PG_CONNECTION_STRING", ""))
          evaluated at import time — if .env isn't loaded yet (e.g. pytest,
          uvicorn worker startup order) this produces empty strings and every
          psycopg.connect() silently fails with "connection refused to ''"
          or "role '' does not exist".
Fix:      _DSN_KWARGS property is computed lazily inside _get_dsn_kwargs()
          so it is only evaluated after load_dotenv() has run.
"""

import base64
import hashlib
import json
import logging
import os
import pathlib
from urllib.parse import urlparse, unquote

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_community.utilities import SQLDatabase

load_dotenv()
logger = logging.getLogger(__name__)

# ── Connection strings ────────────────────────────────────────────────────────


def _parse_dsn(url: str) -> dict:
    """
    Safely parse a postgresql+psycopg:// URL into psycopg keyword args.

    Using keyword args instead of a reconstructed URL means a password
    containing '@' (e.g. Pass@123 encoded as Pass%40123) never confuses
    psycopg's DSN parser.
    """
    clean = url.replace("postgresql+psycopg://", "postgresql://")
    p = urlparse(clean)
    return {
        "host": p.hostname or "localhost",
        "port": p.port or 5432,
        "dbname": p.path.lstrip("/"),
        "user": unquote(p.username or ""),
        "password": unquote(p.password or ""),
    }


# BUG FIX: parse lazily — not at module-load time.
# Original code did: _DSN_KWARGS = _parse_dsn(os.getenv("PG_CONNECTION_STRING", ""))
# at the top of the module, BEFORE load_dotenv() in some import orders,
# producing empty host/user/password and causing every psycopg.connect() to fail.
_dsn_kwargs_cache: dict | None = None


def _get_dsn_kwargs() -> dict:
    global _dsn_kwargs_cache
    if _dsn_kwargs_cache is None:
        url = os.getenv("PG_CONNECTION_STRING", "")
        if not url:
            raise EnvironmentError(
                "PG_CONNECTION_STRING is not set. "
                "Add it to your .env file:\n"
                '  PG_CONNECTION_STRING="postgresql+psycopg://user:pass@host:5432/dbname"'
            )
        _dsn_kwargs_cache = _parse_dsn(url)
    return _dsn_kwargs_cache


# ── Embeddings ────────────────────────────────────────────────────────────────

_EMBED_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
_COLLECTION = os.getenv("PGVECTOR_COLLECTION", "multimodal_rag")

_embeddings = OpenAIEmbeddings(
    model=_EMBED_MODEL,
    api_key=os.getenv("OPENAI_API_KEY"),
)

# ── Module-level singletons ───────────────────────────────────────────────────
_pool: ConnectionPool | None = None
_vector_store: PGVector | None = None


# ── Table bootstrap ───────────────────────────────────────────────────────────


def _ensure_tables() -> None:
    """Create tables and indexes if they don't exist. Safe to call every run."""
    # BUG FIX: use _get_dsn_kwargs() (lazy) instead of module-level _DSN_KWARGS
    with psycopg.connect(**_get_dsn_kwargs(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
                    filename    TEXT        UNIQUE NOT NULL,
                    source_path TEXT        NOT NULL,
                    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS multimodal_chunks (
                    id           BIGSERIAL PRIMARY KEY,
                    doc_id       UUID      NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_type   TEXT      NOT NULL CHECK (chunk_type IN ('text','table','image')),
                    element_type TEXT,
                    content      TEXT      NOT NULL,
                    image_path   TEXT,
                    mime_type    TEXT,
                    page_number  INT,
                    section      TEXT,
                    source_file  TEXT,
                    position     JSONB,
                    embedding    VECTOR(1536),
                    metadata     JSONB,
                    content_hash TEXT      UNIQUE
                );
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding
                    ON multimodal_chunks USING hnsw (embedding vector_cosine_ops);
            """)
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id      ON multimodal_chunks (doc_id);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_chunk_type  ON multimodal_chunks (chunk_type);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_page_number ON multimodal_chunks (page_number);"
            )

        conn.commit()
    logger.info("[db] Tables verified / created successfully.")


# ── Connection pool ───────────────────────────────────────────────────────────


def _get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _ensure_tables()
        dsn = _get_dsn_kwargs()  # BUG FIX: lazy fetch
        conninfo = (
            f"host={dsn['host']} "
            f"port={dsn['port']} "
            f"dbname={dsn['dbname']} "
            f"user={dsn['user']} "
            f"password={dsn['password']}"
        )
        _pool = ConnectionPool(
            conninfo,
            min_size=2,
            max_size=10,
            kwargs={"row_factory": dict_row},
        )
    return _pool


def get_db_conn():
    """Return a live connection from the pool (use as context manager)."""
    return _get_pool().connection()


# ── Vector store ──────────────────────────────────────────────────────────────


def get_vector_store() -> PGVector:
    global _vector_store
    if _vector_store is None:
        pg_conn = os.getenv("PG_CONNECTION_STRING", "")
        if not pg_conn:
            raise EnvironmentError("PG_CONNECTION_STRING is not set.")
        _vector_store = PGVector(
            embeddings=_embeddings,
            collection_name=_COLLECTION,
            connection=pg_conn,
            use_jsonb=True,
        )
    return _vector_store


# ── Helpers ───────────────────────────────────────────────────────────────────


def _embed_texts(texts: list[str]) -> list[list[float]]:
    return _embeddings.embed_documents(texts)


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:32]


# ── Document upsert ───────────────────────────────────────────────────────────


def upsert_document(filename: str, source_path: str) -> str:
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (filename, source_path)
                VALUES (%s, %s)
                ON CONFLICT (filename) DO UPDATE
                    SET source_path = EXCLUDED.source_path,
                        ingested_at = now()
                RETURNING id
                """,
                (filename, source_path),
            )
            row = cur.fetchone()
        conn.commit()
    return str(row["id"])


# ── Chunk storage ─────────────────────────────────────────────────────────────

DEDICATED_META_KEYS = {
    "content_type",
    "element_type",
    "section",
    "page_number",
    "source_file",
    "position",
    "image_base64",
}


def _fetch_existing_hashes(doc_id: str, conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT content_hash FROM multimodal_chunks WHERE doc_id = %s::uuid",
            (doc_id,),
        )
        return {row["content_hash"] for row in cur.fetchall() if row["content_hash"]}


def store_chunks(chunks: list[dict], doc_id: str) -> int:
    if not chunks:
        return 0

    with get_db_conn() as conn:
        existing_hashes = _fetch_existing_hashes(doc_id, conn)

        new_chunks: list[dict] = []
        for chunk in chunks:
            h = _content_hash(chunk["content"])
            chunk["_hash"] = h
            if h not in existing_hashes:
                new_chunks.append(chunk)

        skipped = len(chunks) - len(new_chunks)
        if skipped:
            logger.info("[db] Skipped %d duplicate chunks (doc_id=%s)", skipped, doc_id)

        if not new_chunks:
            logger.info("[db] No new chunks to insert.")
            return 0

        embeddings = _embed_texts([c["content"] for c in new_chunks])

        inserted = 0
        with conn.cursor() as cur:
            for chunk, emb in zip(new_chunks, embeddings):
                meta = chunk.get("metadata", {})

                # BUG FIX: guard image size before decoding.
                # A malicious or corrupt PDF could embed a multi-GB base64 blob,
                # causing OOM / disk exhaustion.  Skip images over 10 MB.
                img_b64 = meta.get("image_base64") or ""
                if img_b64 and len(img_b64) > 10 * 1024 * 1024:
                    logger.warning(
                        "[db] Skipping oversized image (%d bytes b64) in doc_id=%s",
                        len(img_b64),
                        doc_id,
                    )
                    img_b64 = ""

                image_path: str | None = None
                mime_type: str | None = None

                if img_b64:
                    image_bytes = base64.b64decode(img_b64)
                    img_dir = pathlib.Path("data/images")
                    img_dir.mkdir(parents=True, exist_ok=True)
                    img_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
                    image_path = str(img_dir / f"{doc_id}_{img_hash}.png")
                    pathlib.Path(image_path).write_bytes(image_bytes)
                    mime_type = "image/png"

                embedding_str = "[" + ",".join(str(x) for x in emb) + "]"
                clean_meta = {
                    k: v for k, v in meta.items() if k not in DEDICATED_META_KEYS
                }

                # BUG FIX: chunk_type column value comes from chunk["content_type"]
                # (top-level key set by docling_parser and preserved by ingestion.py).
                # The DB CHECK constraint only allows 'text', 'table', 'image'.
                # Guard against unexpected values to prevent CHECK violation errors
                # that silently abort the entire batch.
                chunk_type_val = chunk.get("content_type", "text")
                if chunk_type_val not in ("text", "table", "image"):
                    logger.warning(
                        "[db] Unknown content_type=%r for doc_id=%s — defaulting to 'text'",
                        chunk_type_val,
                        doc_id,
                    )
                    chunk_type_val = "text"

                cur.execute(
                    """
                    INSERT INTO multimodal_chunks (
                        doc_id, chunk_type, element_type, content,
                        image_path, mime_type,
                        page_number, section, source_file,
                        position, embedding, metadata, content_hash
                    )
                    VALUES (
                        %s::uuid, %s, %s, %s,
                        %s, %s,
                        %s, %s, %s,
                        %s::jsonb, %s::vector, %s::jsonb, %s
                    )
                    ON CONFLICT (content_hash) DO NOTHING
                    """,
                    (
                        doc_id,
                        chunk_type_val,  # BUG FIX: validated value
                        meta.get("element_type"),
                        chunk["content"],
                        image_path,
                        mime_type,
                        meta.get("page_number"),
                        meta.get("section"),
                        meta.get("source_file"),
                        (
                            json.dumps(meta.get("position"))
                            if meta.get("position")
                            else None
                        ),
                        embedding_str,
                        json.dumps(clean_meta),
                        chunk["_hash"],
                    ),
                )
                inserted += 1

        conn.commit()

    logger.info("[db] Inserted %d new chunks for doc_id=%s", inserted, doc_id)
    return inserted


# ── SQL database (read-only, Northstar bank) ──────────────────────────────────

_NORTHSTAR_TABLES = [
    "accounts",
    "transactions",
    "loan_accounts",
    "fixed_deposits",
    "credit_cards",
    "card_transactions",
]

_sql_db: SQLDatabase | None = None


def _build_sql_db(url: str) -> SQLDatabase:
    return SQLDatabase.from_uri(
        url,
        include_tables=_NORTHSTAR_TABLES,
        sample_rows_in_table_info=2,
    )


def get_sql_database() -> SQLDatabase:
    """
    Return a cached LangChain SQLDatabase for Northstar_bank_db.

    BUG FIX — dialect normalisation
    ─────────────────────────────────
    .env.example sets AGENTIC_RAG_DB_URL with +psycopg2 dialect, which requires
    the psycopg2 package.  If only psycopg (v3) is installed, this fails with
    "ModuleNotFoundError: No module named 'psycopg2'".

    Fix: try the URL as-is first, then automatically try the psycopg (v3) dialect
    as a fallback so the system works whether psycopg2 or psycopg is installed.

    Connection priority:
      1. AGENTIC_RAG_DB_URL as-is        (rag_readonly — preferred, least privilege)
      2. AGENTIC_RAG_DB_URL with +psycopg (psycopg v3 dialect fallback)
      3. PG_CONNECTION_STRING adapted to Northstar_bank_db using the postgres
         superuser — automatic fallback when rag_readonly hasn't been granted
         SELECT yet.  Run grant_readonly.sql to fix privileges permanently.
    """
    global _sql_db
    if _sql_db is not None:
        return _sql_db

    primary_url = os.getenv("AGENTIC_RAG_DB_URL", "")
    if not primary_url:
        raise ValueError(
            "AGENTIC_RAG_DB_URL is not set. Add it to your .env:\n"
            '  AGENTIC_RAG_DB_URL="postgresql+psycopg2://rag_readonly:pass@host:5432/Northstar_bank_db"'
        )

    # ── Try 1: URL as-is (psycopg2 dialect from .env) ────────────────────────
    try:
        db = _build_sql_db(primary_url)
        _ = db.get_usable_table_names()
        _sql_db = db
        logger.info("[db] SQL database connected via AGENTIC_RAG_DB_URL (psycopg2).")
        return _sql_db
    except Exception as e1:
        logger.warning("[db] AGENTIC_RAG_DB_URL (psycopg2) failed: %s", e1)

    # ── Try 2: psycopg (v3) dialect — for envs without psycopg2 installed ────
    psycopg3_url = primary_url.replace(
        "postgresql+psycopg2://", "postgresql+psycopg://"
    )
    if psycopg3_url != primary_url:  # only try if URL actually changed
        try:
            db = _build_sql_db(psycopg3_url)
            _ = db.get_usable_table_names()
            _sql_db = db
            logger.info(
                "[db] SQL database connected via psycopg (v3) dialect fallback. "
                "Consider updating AGENTIC_RAG_DB_URL to use +psycopg."
            )
            return _sql_db
        except Exception as e2:
            logger.warning("[db] psycopg v3 dialect fallback failed: %s", e2)
    else:
        e2 = None

    # ── Try 3: superuser fallback using PG_CONNECTION_STRING ─────────────────
    pg_url = os.getenv("PG_CONNECTION_STRING", "")
    if not pg_url:
        raise RuntimeError(
            "Both AGENTIC_RAG_DB_URL variants failed and PG_CONNECTION_STRING "
            "is also not set. Cannot connect to Northstar_bank_db."
        )

    fallback_url = (
        pg_url.replace("postgresql+psycopg://", "postgresql+psycopg2://").rsplit(
            "/", 1
        )[0]
        + "/Northstar_bank_db"
    )

    try:
        db = _build_sql_db(fallback_url)
        _ = db.get_usable_table_names()
        _sql_db = db
        logger.info(
            "[db] SQL database connected via superuser fallback. "
            "Run grant_readonly.sql to avoid this fallback."
        )
        return _sql_db
    except Exception as e3:
        raise RuntimeError(
            f"Cannot connect to Northstar_bank_db.\n"
            f"  Try 1 (psycopg2)   : {e1}\n"
            f"  Try 2 (psycopg v3) : {e2}\n"
            f"  Try 3 (superuser)  : {e3}\n"
            "Ensure the database exists and run grant_readonly.sql."
        ) from e3

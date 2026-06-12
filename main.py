"""
main.py — FastAPI application entry point.

Logging strategy
────────────────
Problem: logging.basicConfig() is a NO-OP when uvicorn is already running.
Uvicorn installs its own StreamHandler on the root logger before any app
code is imported.  basicConfig() only acts when root.handlers is empty —
so every basicConfig() call in agent.py, retrieval.py, etc. is silently
ignored and all logger.info() calls are dropped.

Fix: configure logging HERE in main.py using dictConfig(), which always
applies regardless of existing handlers.  We also explicitly set the level
on every application logger so uvicorn's WARNING-level root doesn't
suppress INFO messages from child loggers.

The loggers explicitly configured below match the module paths used by
getLogger(__name__) in each file.
"""

import logging
import logging.config

from fastapi import FastAPI

# ── Logging — must be configured BEFORE any app module is imported ─────────────
# dictConfig replaces all existing handlers, so it wins over uvicorn's setup.
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,  # keep uvicorn's own loggers intact
    "formatters": {
        "app": {
            "format": "%(asctime)s | %(name)-40s | %(levelname)-8s | %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
            "formatter": "app",
            "level": "DEBUG",
        },
    },
    # Root logger — catch-all for anything not listed below
    "root": {
        "level": "WARNING",  # keep 3rd-party libs quiet
        "handlers": ["console"],
    },
    # ── Application loggers — all set to INFO ──────────────────────────────────
    "loggers": {
        # FastAPI app itself
        "__main__": {"level": "INFO", "propagate": True},
        # Agent and tools
        "src.agents.agent": {"level": "INFO", "propagate": True},
        # Core DB layer
        "src.core.db": {"level": "INFO", "propagate": True},
        # Guardrails
        "src.core.guardrails": {"level": "INFO", "propagate": True},
        # Retrieval pipeline
        "src.retrieval.retrieval": {"level": "INFO", "propagate": True},
        "src.retrieval.re_ranker": {"level": "INFO", "propagate": True},
        # Ingestion pipeline
        "src.ingestion.ingestion": {"level": "INFO", "propagate": True},
        "src.ingestion.docling_parser": {"level": "INFO", "propagate": True},
        # Service and route layers
        "src.services.query_service": {"level": "INFO", "propagate": True},
        "src.routes.query": {"level": "INFO", "propagate": True},
    },
}

logging.config.dictConfig(LOGGING_CONFIG)

# ── App imports AFTER logging is configured ────────────────────────────────────
from src.routes.query import router as query_router  # noqa: E402

logger = logging.getLogger(__name__)

logger.info("=" * 80)
logger.info("Multimodal RAG System — starting up")
logger.info("=" * 80)

app = FastAPI(
    title="Multimodal RAG System",
    version="1.0.0",
)


@app.get("/")
def read_root():
    return {"message": "Hello World"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


app.include_router(
    query_router,
    prefix="/api/v1",
    tags=["Query"],
)

logger.info("Routes registered:")
for route in app.routes:
    try:
        logger.info("  %s", route.path)
    except Exception:
        pass

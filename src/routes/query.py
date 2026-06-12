"""
query.py — FastAPI route handlers.

Both endpoints now accept QueryRequest which includes the optional
session_id and user_id fields, threading them into every LangGraph
node invocation and LangSmith trace.
"""

import logging
import os
import pathlib
import tempfile

from fastapi import APIRouter, HTTPException, File, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.services.query_service import query_documents, query_documents_stream
from src.schema.query_schema import QueryRequest, AIResponse
from src.core.guardrails import GuardrailViolation

logger = logging.getLogger(__name__)
router = APIRouter()


class IngestionResponse(BaseModel):
    """Response from document ingestion endpoint."""
    status: str
    doc_id: str
    chunks_ingested: int
    filename: str
    message: str


@router.post("/query", response_model=AIResponse)
def query_endpoint(request: QueryRequest):
    """
    Synchronous endpoint — runs the full LangGraph and returns JSON.

    session_id and user_id from the request body are forwarded to the agent
    and threaded into every LangGraph node and LangSmith trace.
    """
    try:
        return query_documents(
            request.query,
            session_id=request.session_id,
            user_id=request.user_id,
        )
    except GuardrailViolation as exc:
        raise HTTPException(
            status_code=400,
            detail={"guardrail": exc.guard, "message": exc.message},
        )


@router.post("/query/stream")
async def stream_query_endpoint(request: QueryRequest):
    """
    SSE streaming endpoint.

    Input guardrail runs before streaming starts; any violation returns HTTP 400.
    session_id and user_id are forwarded into the async generator.
    """
    from src.core.guardrails import guard_input

    try:
        guard_input(request.query)
    except GuardrailViolation as exc:
        raise HTTPException(
            status_code=400,
            detail={"guardrail": exc.guard, "message": exc.message},
        )

    return StreamingResponse(
        query_documents_stream(
            request.query,
            session_id=request.session_id,
            user_id=request.user_id,
        ),
        media_type="text/event-stream",
    )


@router.post("/ingest", response_model=IngestionResponse)
async def ingest_endpoint(file: UploadFile = File(...)):
    """
    Document ingestion endpoint — accepts PDF files and stores chunks in vector DB.

    Flow:
        1. Validate file is PDF
        2. Save to temporary directory
        3. Parse with Docling (text, tables, images)
        4. Chunk and embed
        5. Store in multimodal_chunks and langchain_pg_embedding
        6. Return chunk count and document ID

    Args:
        file: PDF file upload

    Returns:
        IngestionResponse with doc_id, chunk count, and status message
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported. Please upload a .pdf file.",
        )

    try:
        from src.ingestion.ingestion import run_ingestion

        # Save uploaded file to temp directory
        temp_dir = pathlib.Path(tempfile.gettempdir()) / "rag_uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / file.filename

        # Write upload to disk
        contents = await file.read()
        temp_path.write_bytes(contents)

        logger.info("[ingest] Processing PDF: %s (%d bytes)", file.filename, len(contents))

        # Run ingestion pipeline
        result = run_ingestion(str(temp_path))

        # Cleanup
        try:
            temp_path.unlink()
        except Exception as e:
            logger.warning("[ingest] Could not delete temp file: %s", e)

        return IngestionResponse(
            status="success",
            doc_id=result["doc_id"],
            chunks_ingested=result["chunks_ingested"],
            filename=file.filename,
            message=f"✅ Successfully ingested {file.filename} — {result['chunks_ingested']} chunks indexed.",
        )

    except Exception as e:
        logger.exception("[ingest] Ingestion failed for %s: %s", file.filename, e)
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Ingestion failed",
                "filename": file.filename,
                "message": str(e),
            },
        )

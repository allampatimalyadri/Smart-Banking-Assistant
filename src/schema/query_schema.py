"""
query_schema.py — Pydantic request/response models.

QueryRequest  — FastAPI request body (query + optional session_id + user_id)
AIResponse    — Agent response body (answer + citations)

Separation rationale
────────────────────
Previously AIResponse was used as BOTH the request and response model, which
forced the response model to carry a `query` field that meant nothing on the
way out, and blocked adding request-only fields (session_id, user_id) without
polluting the response shape.

Fix: split into two distinct models.
  QueryRequest  carries everything the caller sends IN.
  AIResponse    carries everything the agent sends BACK.

query.py uses QueryRequest for @router.post body, and AIResponse as response_model.
"""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """
    Request body for POST /query and POST /query/stream.

    query      — the user's question (required).
    session_id — optional session identifier; threaded into LangGraph config
                 so all LangSmith traces for this session share a common tag
                 and the LangGraph checkpointer can isolate conversation memory.
    user_id    — optional user identifier; same tagging / isolation purpose.
    """

    query: str = Field(
        ...,
        description="The user's question sent to the agent.",
        min_length=1,
        max_length=4000,
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Optional session identifier (e.g. UUID from the frontend). "
            "Used to tag LangSmith traces and isolate LangGraph memory per session."
        ),
    )
    user_id: str | None = Field(
        default=None,
        description=(
            "Optional user identifier (e.g. authenticated user's ID). "
            "Used to tag LangSmith traces and filter by user in production."
        ),
    )


class AIResponse(BaseModel):
    """
    Response body returned by POST /query.

    answer    — the agent's grounded answer.
    citations — source files or table names used to produce the answer.
    """

    answer: str = Field(
        default="",
        description="Grounded answer based solely on retrieved context.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description=(
            "Source files or table names used to produce the answer. "
            "For RAG: source_file values from chunk metadata. "
            "For SQL: table name(s) queried."
        ),
    )

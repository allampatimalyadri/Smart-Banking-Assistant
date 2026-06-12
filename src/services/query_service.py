"""
query_service.py — service layer between FastAPI router and the agent.

Guardrails flow
───────────────
  Incoming query
       │
       ▼
  guard_input()              ← blocks toxic queries AND PII-field requests
       │
       ▼
  run_search_agent(
    query, session_id, user_id  ← threaded into LangGraph config
  )
       │
       ▼
  guard_output_recursive()   ← second-pass PII mask on the final answer dict
       │
       ▼
  return to caller
"""

import logging
from src.agents.agent import run_search_agent, run_search_agent_stream
from src.core.guardrails import guard_input, guard_output_recursive, GuardrailViolation

logger = logging.getLogger(__name__)


def query_documents(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> dict:
    """
    Synchronous query handler.

    1. Input guard  — raises GuardrailViolation for toxic / PII requests
    2. Agent run    — LangGraph pipeline tagged with session_id + user_id
    3. Output guard — recursive PII masking on the answer dict
    """
    guard_input(query)

    result = run_search_agent(query, session_id=session_id, user_id=user_id)

    if isinstance(result, dict):
        result = guard_output_recursive(result)
    elif isinstance(result, list):
        result = [guard_output_recursive(r) for r in result]
    else:
        result = guard_output_recursive(str(result))

    return result


async def query_documents_stream(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
):
    """
    Async SSE generator.

    Input guard → agent token stream (tagged with session_id + user_id)
    → rolling output guard → yield safe tokens.
    """
    # Input guard
    try:
        guard_input(query)
    except GuardrailViolation as exc:
        yield f"data: [BLOCKED] {exc.message}\n\n"
        return

    # Stream + rolling output guard
    CHUNK_SIZE = 200
    buffer = ""

    try:
        async for raw_chunk in run_search_agent_stream(
            query, session_id=session_id, user_id=user_id
        ):
            token = raw_chunk.removeprefix("data: ").rstrip("\n")
            buffer += token

            if len(buffer) >= CHUNK_SIZE:
                safe = guard_output_recursive(buffer)
                buffer = ""
                yield f"data: {safe}\n\n"

        if buffer.strip():
            safe = guard_output_recursive(buffer)
            yield f"data: {safe}\n\n"

    except Exception as exc:
        logger.exception("[query_documents_stream] error")
        yield f"data: ERROR: {exc}\n\n"

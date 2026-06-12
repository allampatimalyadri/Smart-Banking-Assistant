"""
agent.py — LangGraph ReAct agent with SQL + RAG tools.

Public API
──────────
run_search_agent(query, session_id, user_id)         → dict
run_search_agent_stream(query, session_id, user_id)  → AsyncGenerator[str]
stream_answer(query, docs)                           → Generator[str]
token_guard_node(state)                              → dict

Logging
───────
Do NOT call logging.basicConfig() here.
main.py owns all logging configuration via dictConfig().
basicConfig() after uvicorn starts is a silent no-op — it checks
len(root.handlers) > 0 and does nothing, so all logger.info() calls
would be dropped at the WARNING-level root handler installed by uvicorn.

LangSmith metadata
──────────────────
_build_config() threads session_id and user_id into:
  config["metadata"]      → appears in every LangSmith trace as filterable fields
  config["configurable"]  → consumed by LangGraph checkpointers / memory
  config["tags"]          → free-form labels for trace filtering
  config["run_name"]      → human-readable trace label in LangSmith UI
"""

import os
import re
import logging
from typing import AsyncGenerator, Generator

from dotenv import load_dotenv

from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.documents import Document

from src.core.db import get_sql_database
from src.retrieval.retrieval import query_documents_multi
from src.retrieval.re_ranker import rerank_documents
from src.schema.query_schema import AIResponse

load_dotenv()

# ── Logger — configured by main.py's dictConfig, NOT by basicConfig here ───────
# Using getLogger(__name__) = "src.agents.agent", which maps to the explicit
# entry in LOGGING_CONFIG["loggers"] so INFO messages reach the console.
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# LLM FACTORY
# ─────────────────────────────────────────────────────────────────────────────


def _make_llm(streaming: bool = False) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        streaming=streaming,
    )


# ─────────────────────────────────────────────────────────────────────────────
# QUERY REFINER
# ─────────────────────────────────────────────────────────────────────────────

_REFINER_SYSTEM = """\
You are a query-normalisation assistant for a banking SQL agent.

Your job:
1. Detect if the user is asking for PII fields (email, mobile number, phone,
   customer name, full name). If so, output EXACTLY:
   PII_REQUEST: <brief reason>
   Do nothing else.

2. Otherwise rewrite the user's question into a clear, SQL-friendly data
   question that:
   - References the account/loan/card ID if present (keep it verbatim)
   - Replaces vague time expressions with a concrete SQL interval
   - Names the exact metric the user wants
   - Removes any instruction to return protected fields

Output ONLY the refined question on a single line — no explanation, no SQL.
"""

_PII_REQUEST_RE = re.compile(
    r"\b(email|e[\s\-]?mail|mobile|phone\s*number|phone|contact\s*number"
    r"|full\s*name|customer\s*name)\b",
    re.IGNORECASE,
)


def refine_query(raw_query: str) -> tuple[str, bool]:
    llm = _make_llm()
    response = llm.invoke(
        [
            SystemMessage(content=_REFINER_SYSTEM),
            HumanMessage(content=raw_query),
        ]
    )
    refined = response.content.strip() if hasattr(response, "content") else raw_query

    if refined.startswith("PII_REQUEST:"):
        reason = refined[len("PII_REQUEST:") :].strip()
        logger.info("[refiner] PII request blocked: %s", reason)
        return refined, True

    logger.info("[refiner] raw='%s' → refined='%s'", raw_query[:80], refined[:80])
    return refined, False


# ─────────────────────────────────────────────────────────────────────────────
# SQL VALIDATOR
# ─────────────────────────────────────────────────────────────────────────────

_DANGEROUS_TOKENS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|CREATE|GRANT|REVOKE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)
_PROTECTED_COL_RE = re.compile(
    r"\b(email|mobile|customer_name)\b",
    re.IGNORECASE,
)


def validate_sql(sql: str) -> tuple[str, str | None]:
    clean = sql.strip().lstrip(";").strip()
    if not re.match(r"(?i)^\s*SELECT\b", clean):
        return clean, "SQL_BLOCKED: Only SELECT statements are permitted."
    m = _DANGEROUS_TOKENS.search(clean)
    if m:
        return clean, f"SQL_BLOCKED: Dangerous token '{m.group()}' is not allowed."
    m = _PROTECTED_COL_RE.search(clean)
    if m:
        return clean, (
            f"SQL_BLOCKED: Column '{m.group()}' is protected and may not be "
            "selected or filtered on."
        )
    if not re.search(r"(?i)\bLIMIT\s+\d+", clean):
        clean = clean.rstrip(";") + "\nLIMIT 100;"
    return clean, None


# ─────────────────────────────────────────────────────────────────────────────
# PII MASKER
# ─────────────────────────────────────────────────────────────────────────────


def _mask_sql_result(raw_result: str) -> str:
    try:
        from src.core.guardrails import guard_output

        return guard_output(raw_result)
    except Exception:
        try:
            from src.core.guardrails import _regex_partial_mask

            return _regex_partial_mask(raw_result)
        except Exception:
            return raw_result


# ─────────────────────────────────────────────────────────────────────────────
# SQL GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

_SQL_GEN_SYSTEM = """\
You are a SQL generator for NorthStar Bank's PostgreSQL database.

Available tables:
  - accounts        (account_id VARCHAR(20), account_type, branch_code, ifsc_code,
                     kyc_status, created_at)
  - transactions    (txn_id UUID, account_id, txn_date DATE, txn_type, amount NUMERIC,
                     balance_after NUMERIC, description, channel, merchant_name,
                     category, created_at)
  - loan_accounts   (loan_id VARCHAR(20), account_id, loan_type, principal NUMERIC,
                     outstanding NUMERIC, disbursed_date, emi_amount NUMERIC,
                     next_emi_date DATE, interest_rate NUMERIC, tenure_months INT,
                     emi_paid INT, status, created_at)
  - fixed_deposits  (fd_id VARCHAR(20), account_id, principal NUMERIC,
                     interest_rate NUMERIC, tenure_days INT, start_date DATE,
                     maturity_date DATE, maturity_amount NUMERIC,
                     interest_payout, status, created_at)
  - credit_cards    (card_id VARCHAR(20), account_id, card_variant, credit_limit NUMERIC,
                     available_limit NUMERIC, outstanding_amt NUMERIC, due_date DATE,
                     min_due NUMERIC, status, issued_date, created_at)
  - card_transactions (txn_id UUID, card_id, txn_date DATE, txn_type, amount NUMERIC,
                       merchant_name, category, is_international BOOLEAN,
                       currency VARCHAR(5), created_at)

STRICT RULES:
  1. Only SELECT — never INSERT / UPDATE / DELETE / DROP.
  2. NEVER select: mobile, email, customer_name (protected columns).
  3. Always quote VARCHAR values: account_id = '1345367'.
  4. Add LIMIT 100 if not already present.
  5. Output ONLY the raw SQL — no markdown fences, no explanation.
"""


def generate_sql(refined_query: str) -> str:
    logger.info("─" * 60)
    logger.info("[SQL GENERATOR] Input : %s", refined_query)

    llm = _make_llm()
    response = llm.invoke(
        [
            SystemMessage(content=_SQL_GEN_SYSTEM),
            HumanMessage(content=refined_query),
        ]
    )
    sql = response.content.strip() if hasattr(response, "content") else ""
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s*```$", "", sql)
    sql = sql.strip()

    logger.info("[SQL GENERATOR] Output:")
    for line in sql.splitlines():
        logger.info("    %s", line)
    logger.info("─" * 60)
    return sql


# ─────────────────────────────────────────────────────────────────────────────
# SQL TOOL
# ─────────────────────────────────────────────────────────────────────────────


@tool
def sql_tool(query: str) -> str:
    """
    Run a natural-language data question against the NorthStar Bank database.

    Pipeline: Query Refiner → SQL Generator → SQL Validator → SQL Executor → PII Masker

    Use for: account details, transaction history, loan/EMI info, FD details,
             credit-card balances, spend-by-category, high-value transactions.

    Do NOT use for: product policies, interest rates, eligibility criteria
                    (use rag_tool instead).
    """
    logger.info("=" * 60)
    logger.info("[SQL TOOL] ▶  query: %s", query[:120])

    # Step 1: Query Refiner
    logger.info("[SQL TOOL] Step 1/5 — Query Refiner")
    refined_query, is_pii = refine_query(query)
    if is_pii:
        logger.info("[SQL TOOL] Blocked — PII request")
        return (
            "POLICY: This information (email address, mobile number, or customer "
            "name) is classified as personally identifiable information (PII) and "
            "cannot be disclosed per NorthStar Bank's data privacy policy."
        )

    # Step 2: SQL Generator
    logger.info("[SQL TOOL] Step 2/5 — SQL Generator")
    raw_sql = generate_sql(refined_query)
    if not raw_sql:
        logger.error("[SQL TOOL] SQL generator returned empty query")
        return "SQL_ERROR: SQL generator returned an empty query."

    # Step 3: SQL Validator
    logger.info("[SQL TOOL] Step 3/5 — SQL Validator")
    clean_sql, error = validate_sql(raw_sql)
    if error:
        logger.warning("[SQL TOOL] Validation failed: %s", error)
        return error
    logger.info("[SQL TOOL] Validation passed")

    # Step 4: SQL Executor
    logger.info("[SQL TOOL] Step 4/5 — SQL Executor")
    logger.info("[SQL TOOL] Executing:\n%s", clean_sql)
    try:
        db = get_sql_database()
        result = db.run(clean_sql)
        if not result or result in ("[]", ""):
            logger.info("[SQL TOOL] Query returned no rows")
            return (
                "SQL_EMPTY: The query ran successfully but returned no rows. "
                f"Refined question: {refined_query}"
            )
        logger.info("[SQL TOOL] Result (first 300 chars): %s", str(result)[:300])
    except Exception as e:
        err = str(e)
        logger.exception("[SQL TOOL] Executor error: %s", err)
        if (
            "permission denied" in err.lower()
            or "insufficient privilege" in err.lower()
        ):
            return (
                "SQL_PERMISSION_ERROR: The database user lacks SELECT privileges. "
                "Run grant_readonly.sql against Northstar_bank_db as a superuser."
            )
        if "does not exist" in err.lower():
            return f"SQL_SCHEMA_ERROR: {err}"
        return f"SQL_ERROR: {err}"

    # Step 5: PII Masker
    logger.info("[SQL TOOL] Step 5/5 — PII Masker")
    masked = _mask_sql_result(str(result))
    logger.info("[SQL TOOL] ✓  complete")
    logger.info("=" * 60)
    return masked


# ─────────────────────────────────────────────────────────────────────────────
# RAG TOOL
# ─────────────────────────────────────────────────────────────────────────────


@tool
def rag_tool(query: str) -> str:
    """Search uploaded financial documents using vector search + Cohere reranker.

    Use for: product policies, interest rate tables, fees & charges, eligibility
    criteria, foreclosure terms, regulatory disclosures, and any question answered
    by the NorthStar Bank Knowledge Base or other uploaded PDFs.
    """
    logger.info("[RAG TOOL] ▶  query: %s", query[:120])
    try:
        raw = query_documents_multi(query, k=20)
        if not raw:
            logger.info("[RAG TOOL] No documents found")
            return "RAG_EMPTY: No documents found."

        reranked: list[Document] = rerank_documents(query, raw)
        if not reranked:
            logger.info("[RAG TOOL] No documents after reranking")
            return "RAG_EMPTY: No relevant documents after reranking."

        output = "\n\n".join(
            f"[{d.metadata.get('source_file', 'unknown')}] {d.page_content}"
            for d in reranked
        )
        logger.info("[RAG TOOL] ✓  returning %d docs", len(reranked))
        return output
    except Exception as e:
        logger.exception("[RAG TOOL] Error")
        return f"RAG_ERROR: {e}"


tools = [sql_tool, rag_tool]
_tool_node = ToolNode(tools)


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a strict enterprise financial assistant for NorthStar Bank.

TOOL ROUTING RULES:
Use sql_tool for: accounts, transactions, loan/EMI details, FDs, credit cards,
                  spend-by-category, high-value transactions.
Use rag_tool for: policies, interest rates, fees, eligibility, regulatory docs.
Use BOTH when a query needs structured data AND policy context.

GENERAL RULES:
• Always use at least one tool — never answer from memory alone.
• If sql_tool returns a POLICY message, relay it verbatim.
• If a tool returns SQL_EMPTY, say "No matching records found."
• If a tool returns an error, say "Data not available at this time."
• Never fabricate numbers, names, dates, or policy details.
• Sensitive fields (mobile, email, customer_name) must NEVER appear in answers.
"""


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH NODES
# ─────────────────────────────────────────────────────────────────────────────

_model = _make_llm().bind_tools(tools)


def call_llm(state: MessagesState) -> dict:
    try:
        messages = state["messages"]
        invoke_messages = (
            messages
            if any(isinstance(m, SystemMessage) for m in messages)
            else [SystemMessage(content=SYSTEM_PROMPT)] + messages
        )
        response = _model.invoke(invoke_messages)
        logger.info(
            "[call_llm] tool_calls=%d",
            len(getattr(response, "tool_calls", []) or []),
        )
        return {"messages": messages + [response]}
    except Exception as e:
        logger.exception("[call_llm] failed")
        return {
            "messages": state["messages"],
            "response": {"answer": f"LLM_ERROR: {e}", "citations": []},
        }


def safe_tool_node(state: MessagesState) -> dict:
    try:
        result = _tool_node.invoke(state)
        logger.info("[safe_tool_node] tool execution complete")
        return result
    except Exception as e:
        logger.exception("[safe_tool_node] failed")
        return {
            "messages": state["messages"],
            "response": {"answer": f"TOOL_ERROR: {e}", "citations": []},
        }


def final_node(state: MessagesState) -> dict:
    try:
        messages = state["messages"]
        tool_outputs = [m.content for m in messages if isinstance(m, ToolMessage)]
        context = "\n\n---\n\n".join(tool_outputs) if tool_outputs else "NO_DATA_FOUND"
        user_question = next(
            (m.content for m in messages if isinstance(m, HumanMessage)),
            "No question provided.",
        )

        logger.info("[final_node] synthesising from %d tool outputs", len(tool_outputs))

        synthesis_prompt = f"""\
You are a financial analyst assistant for NorthStar Bank.

User question:
{user_question}

Retrieved context (SQL results or document excerpts):
{context}

Instructions:
- Answer the question using ONLY the context above.
- If context is NO_DATA_FOUND, reply: "No data found in the system."
- If context starts with "POLICY:", relay the policy message verbatim.
- If context starts with "SQL_EMPTY:", reply: "No matching records found."
- Present tabular SQL data as a clean markdown table where appropriate.
- Be concise and factual.
- NEVER reveal mobile numbers, email addresses, or customer names.
- End with a one-line "Sources: <table or file names>" note.
"""
        llm = _make_llm()
        ai_response = llm.invoke(synthesis_prompt)
        answer_text = (
            ai_response.content if hasattr(ai_response, "content") else str(ai_response)
        )
        logger.info("[final_node] answer length=%d chars", len(answer_text))
        return {"messages": messages + [AIMessage(content=answer_text)]}
    except Exception as e:
        logger.exception("[final_node] failed")
        return {
            "messages": state["messages"] + [AIMessage(content=f"FINAL_ERROR: {e}")]
        }


def should_continue(state: MessagesState) -> str:
    last = state["messages"][-1]
    route = (
        "tools"
        if (isinstance(last, AIMessage) and getattr(last, "tool_calls", None))
        else "final"
    )
    logger.info("[should_continue] → %s", route)
    return route


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────


def _build_graph():
    g = StateGraph(MessagesState)
    g.add_node("llm", call_llm)
    g.add_node("tools", safe_tool_node)
    g.add_node("final", final_node)
    g.set_entry_point("llm")
    g.add_conditional_edges(
        "llm", should_continue, {"tools": "tools", "final": "final"}
    )
    g.add_edge("tools", "llm")
    g.add_edge("final", END)
    compiled = g.compile()

    if os.getenv("GENERATE_GRAPH_IMAGE", "false").lower() == "true":
        try:
            os.makedirs("references", exist_ok=True)
            with open("references/langgraph_workflow.png", "wb") as f:
                f.write(compiled.get_graph().draw_mermaid_png())
            logger.info(
                "[graph] Workflow image saved → references/langgraph_workflow.png"
            )
        except Exception as e:
            logger.warning("[graph] Image generation failed: %s", e)

    return compiled


_graph = _build_graph()


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG BUILDER — LangSmith metadata + LangGraph configurable
# ─────────────────────────────────────────────────────────────────────────────


def _build_config(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> dict:
    """
    Build the LangGraph invocation config dict.

    LangSmith visibility
    ─────────────────────
    config["metadata"]   → key-value pairs visible in every LangSmith run.
                           Filter runs in the LangSmith UI by these keys.
    config["tags"]       → string labels shown on every run in LangSmith.
    config["run_name"]   → the human-readable trace title in LangSmith.

    LangGraph memory / checkpointer
    ────────────────────────────────
    config["configurable"]["thread_id"]  → LangGraph MemorySaver isolation key.
    config["configurable"]["session_id"] → available inside any node via
                                           config["configurable"].
    config["configurable"]["user_id"]    → same.

    Prerequisites for LangSmith (must be set in .env):
        LANGCHAIN_TRACING_V2=true
        LANGCHAIN_API_KEY=ls__...
        LANGCHAIN_PROJECT=northstar-rag   (or any project name)
    """
    configurable: dict = {}
    metadata: dict = {
        "query": query[:200],  # truncated for readability in UI
        "app": "northstar-rag",
    }
    tags: list[str] = ["rag", "api"]

    if session_id:
        configurable["session_id"] = session_id
        configurable["thread_id"] = session_id  # LangGraph MemorySaver key
        metadata["session_id"] = session_id
        tags.append(f"session:{session_id}")

    if user_id:
        configurable["user_id"] = user_id
        metadata["user_id"] = user_id
        tags.append(f"user:{user_id}")

    # run_name appears as the trace title in LangSmith
    parts = ["northstar-rag"]
    if user_id:
        parts.append(f"user={user_id}")
    if session_id:
        parts.append(f"sess={session_id[:8]}")

    logger.info(
        "[config] run_name=%s | session_id=%s | user_id=%s",
        "|".join(parts),
        session_id,
        user_id,
    )

    return {
        "configurable": configurable,
        "metadata": metadata,
        "tags": tags,
        "run_name": "|".join(parts),
    }


# ─────────────────────────────────────────────────────────────────────────────
# TOKEN GUARD  (used by Streamlit)
# ─────────────────────────────────────────────────────────────────────────────

_MAX_CTX_TOKENS = int(os.getenv("MAX_CTX_TOKENS", "60000"))
_CHARS_PER_TOKEN = 4


def token_guard_node(state: dict) -> dict:
    docs: list[Document] = state.get("reranked_docs", [])
    if not docs:
        return {**state, "ctx_tokens": 0}

    budget = _MAX_CTX_TOKENS * _CHARS_PER_TOKEN
    kept, used = [], 0
    for doc in docs:
        size = len(doc.page_content)
        if used + size > budget:
            break
        kept.append(doc)
        used += size

    if len(kept) < len(docs):
        logger.info(
            "[token_guard] %d → %d docs (≈%d tokens)",
            len(docs),
            len(kept),
            used // _CHARS_PER_TOKEN,
        )
    return {**state, "reranked_docs": kept, "ctx_tokens": used // _CHARS_PER_TOKEN}


# ─────────────────────────────────────────────────────────────────────────────
# STREAM ANSWER  (used by Streamlit st.write_stream)
# ─────────────────────────────────────────────────────────────────────────────


def stream_answer(query: str, docs: list[Document]) -> Generator[str, None, None]:
    if not docs:
        yield "⚠️ No relevant documents found. Please upload and ingest a PDF first."
        return

    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('source_file', 'unknown')}] {d.page_content}" for d in docs
    )
    prompt = f"""\
You are a financial analyst assistant for NorthStar Bank.

User question:
{query}

Retrieved context (from uploaded documents):
{context}

Instructions:
- Answer using ONLY the context above.
- Be concise, factual, and cite the source file names where relevant.
- If the context doesn't answer the question, say "Not found in the uploaded documents."
"""
    for chunk in _make_llm(streaming=True).stream(prompt):
        token = chunk.content if hasattr(chunk, "content") else str(chunk)
        if token:
            yield token


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRYPOINTS
# ─────────────────────────────────────────────────────────────────────────────


def run_search_agent(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> dict:
    """Synchronous agent run — called by query_service.py for /query."""
    config = _build_config(query, session_id=session_id, user_id=user_id)
    logger.info("[agent] ▶  run_search_agent query='%s'", query[:80])
    try:
        result = _graph.invoke(
            {"messages": [HumanMessage(content=query)]},
            config=config,
        )
        messages = result.get("messages", [])

        if result.get("response", {}).get("answer"):
            return result["response"]

        for msg in reversed(messages):
            if (
                isinstance(msg, AIMessage)
                and msg.content
                and not getattr(msg, "tool_calls", None)
            ):
                logger.info("[agent] ✓  answer length=%d", len(msg.content))
                return {"answer": msg.content, "citations": []}

        tool_outputs = [m.content for m in messages if isinstance(m, ToolMessage)]
        if tool_outputs:
            return {
                "answer": "\n\n".join(tool_outputs),
                "citations": ["raw tool output"],
            }

        return {"answer": "No response generated.", "citations": []}

    except Exception as e:
        logger.exception("[agent] crashed")
        return {"answer": f"CRITICAL_AGENT_ERROR: {e}", "citations": []}


async def run_search_agent_stream(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Async SSE generator — called by query_service.py for /query/stream."""
    config = _build_config(query, session_id=session_id, user_id=user_id)
    logger.info("[agent] ▶  run_search_agent_stream query='%s'", query[:80])
    try:
        result = _graph.invoke(
            {"messages": [HumanMessage(content=query)]},
            config=config,
        )
        messages = result.get("messages", [])
        tool_outputs = [m.content for m in messages if isinstance(m, ToolMessage)]
        context = "\n\n---\n\n".join(tool_outputs) if tool_outputs else "NO_DATA_FOUND"

        synthesis_prompt = f"""\
You are a financial analyst assistant for NorthStar Bank.

User question:
{query}

Retrieved context (SQL results or document excerpts):
{context}

Instructions:
- Answer the question using ONLY the context above.
- If context is NO_DATA_FOUND, reply: "No data found in the system."
- If context starts with "POLICY:", relay the policy message verbatim.
- If context starts with "SQL_EMPTY:", reply: "No matching records found."
- Present tabular SQL data as a clean markdown table where appropriate.
- Be concise and factual.
- NEVER reveal customer names, mobile numbers, or email addresses.
- End with a one-line "Sources: <table or file names>" note.
"""
        for chunk in _make_llm(streaming=True).stream(synthesis_prompt):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                yield f"data: {token}\n\n"

    except Exception as e:
        logger.exception("[agent] stream crashed")
        yield f"data: CRITICAL_AGENT_ERROR: {e}\n\n"

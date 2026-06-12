"""
streamlit_app.py — Financial RAG Chatbot with real-time streaming.

Flow
────
Upload PDF  → run_ingestion() → chunked + embedded → PGVector

Ask question
  ↓
query_classifier()   ← lightweight keyword + regex router
  ├── "sql"      → run_search_agent(prompt)          LangGraph agent (NL→SQL)
  ├── "rag"      → RAG pipeline → rerank → stream_answer
  └── "hybrid"   → BOTH paths, answers merged
"""

import json
import logging
import os
import pathlib
import re

import streamlit as st
from dotenv import load_dotenv

# Configure logging for Streamlit
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

load_dotenv()

st.set_page_config(
    page_title="Financial RAG Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Persistent chat history ───────────────────────────────────────────────────
HISTORY_FILE = pathlib.Path("data/chat_history.json")
CONTEXT_WINDOW = 6
HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)


def _load_history() -> list[dict]:
    try:
        if HISTORY_FILE.exists():
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return []


def _save_history(messages: list[dict]) -> None:
    try:
        HISTORY_FILE.write_text(
            json.dumps(messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning("Could not save chat history: %s", e)


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = _load_history()
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []


# ── Cached imports ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_pipeline():
    """Import and return all pipeline components. Cached per process."""
    from src.agents.agent import stream_answer, token_guard_node, run_search_agent
    from src.retrieval.retrieval import (
        query_documents_multi,
        regex_classify,
        split_compound_query,
    )
    from src.retrieval.re_ranker import rerank_documents
    from langchain_core.documents import Document

    return (
        stream_answer,
        token_guard_node,
        run_search_agent,
        query_documents_multi,
        regex_classify,
        split_compound_query,
        rerank_documents,
        Document,
    )


# ── Query path classifier ─────────────────────────────────────────────────────
# Patterns that strongly signal structured/transactional data questions.
# These bypass RAG entirely and go straight to the LangGraph SQL agent.
_SQL_PATTERNS = re.compile(
    r"""
    \b(
        account\s*(?:number|id|no\.?)?[\s:]*\d{5,}   # "account 1345367"
      | \d{5,}                                         # bare account number
      | transaction(s)?                                # transactions
      | purchase\s+history                             # purchase history
      | last\s+\d+\s+months?                           # last 3 months
      | outstanding\s+balance                          # outstanding balance
      | emi\s+(date|amount|due)                        # EMI details
      | loan\s+(account|id|balance|emi|status)         # loan queries with field
      | my\s+loan                                      # "my loan ..."
      | loan[-\s]id                                    # loan-id
      | L-\d+                                          # loan ID literal e.g. L-789012
      | FD-\d+                                         # FD ID literal
      | CC-\d+                                         # card ID literal
      | fixed\s+deposit(s)?                            # fixed deposits
      | credit\s+card\s+(transaction|statement|bill)   # card transactions
      | international\s+transaction(s)?               # intl transactions
      | spend(ing)?\s+(by|on|last|this)               # spend queries
      | high[- ]value\s+transaction(s)?               # high-value txns
      | salary\s+credit                               # salary credit
      | debit(s)?                                      # debits
      | balance\s+(after|as\s+of|on)                  # balance queries
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Patterns that clearly need RAG (policy/product/document questions).
_RAG_PATTERNS = re.compile(
    r"""
    \b(
        foreclosure\s+charge(s)?
      | prepayment\s+(charge|penalty|term)
      | interest\s+rate(\s+(table|card|structure|for))?  # "interest rate", "interest rate for..."
      | eligibility(\s+(criteria|requirement))?           # "eligibility" OR "eligibility criteria"
      | processing\s+fee
      | documents?\s+required
      | (home|personal|auto|salary|car)\s+loan(\s+(policy|term|condition|charge|rate|limit|amount|eligib\w*))?
      | maximum\s+(loan|amount|limit)                     # "maximum loan amount"
      | loan\s+(policy|term|condition|rate|limit|amount|type|product|offer|eligib\w*)
      | minimum\s+(loan|salary|income|amount|limit)       # "minimum salary for loan"
      | fixed\s+deposit\s+(rate|policy|term|withdraw)
      | credit\s+card\s+(fee|charge|limit|reward|policy|terms?)
      | reward\s+point(s)?
      | annual\s+fee
      | late\s+payment\s+(fee|penalty|charge)
      | KYC
      | grievance\s+redress
      | RBI\s+circular
      | section\s+80C
      | premature\s+withdrawal
      | markup\s+fee
      | international\s+(fee|charge|markup)
      | what\s+is\s+the\s+(maximum|minimum|rate|fee|charge|limit|amount)
      | how\s+much\s+(loan|can|do)                        # "how much loan can I get"
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Patterns for greeting and small-talk questions (no documents needed).
_GREETING_PATTERNS = re.compile(
    r"""
    ^(
        hello|hi|hey|greetings
      | good\s+(morning|afternoon|evening|night)
      | how\s+are\s+you
      | how's\s+it\s+going
      | what's\s+up
      | what\s+can\s+you\s+do
      | who\s+are\s+you
      | what\s+is\s+your\s+name
      | introduce\s+yourself
      | help
      | thank\s+you
      | thanks
      | bye|goodbye|see\s+you
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Patterns for out-of-scope questions (not related to banking/finance).
_OUT_OF_SCOPE_PATTERNS = re.compile(
    r"""
    \b(
        tell\s+me\s+a\s+joke
      | weather
      | how\s+to\s+cook
      | recipe
      | restaurant
      | movie
      | book\s+recommendation
      | travel\s+advice
      | flight
      | hotel
      | sports
      | football|soccer|cricket|tennis
      | what's\s+the\s+weather
      | capital\s+of
      | population\s+of
      | history\s+of
      | meaning\s+of\s+life
      | poem
      | write\s+a\s+(story|song|essay|poem)
      | medical|health|doctor|hospital|cure|disease|medication
      | how\s+to\s+(cook|bake|make|prepare)
      | homework
      | math\s+problem
      | calculus|algebra|geometry
      | fix\s+my\s+car
      | programming\s+(help|question)
      | software\s+development
      | tell\s+me\s+about
      | what\s+is\s+(the\s+)?(capital|president|population)
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def classify_query(query: str) -> str:
    """
    Return 'greeting', 'out-of-scope', 'sql', 'rag', or 'hybrid' based on query content.

    greeting    → casual conversation (no document/database search needed)
    out-of-scope → not related to banking/finance assistance
    sql         → structured/transactional data from NorthStar Bank DB
    rag         → policy/product knowledge from uploaded PDFs
    hybrid      → needs both (e.g. "What is the interest rate on my loan L-789012?")
    """
    # Check for greetings first (should not trigger document search)
    if _GREETING_PATTERNS.search(query.strip()):
        return "greeting"

    # Check for out-of-scope questions (not banking-related)
    if _OUT_OF_SCOPE_PATTERNS.search(query):
        return "out-of-scope"

    has_sql = bool(_SQL_PATTERNS.search(query))
    has_rag = bool(_RAG_PATTERNS.search(query))

    if has_sql and has_rag:
        return "hybrid"
    if has_sql:
        return "sql"
    if has_rag:
        return "rag"
    # Default: try RAG; if RAG returns nothing the pipeline will warn the user
    return "rag"


# ── Conversation context builder ──────────────────────────────────────────────
def _build_conv_context(messages: list[dict]) -> str:
    recent = messages[-CONTEXT_WINDOW:]
    if not recent:
        return ""
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = (
            msg["content"][:300] + "…" if len(msg["content"]) > 300 else msg["content"]
        )
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _enrich_query(query: str, history: list[dict]) -> str:
    conv = _build_conv_context(history)
    if not conv:
        return query
    return f"[Conversation so far]\n{conv}\n\n[Current question]\n{query}"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💬 Chat History")

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        _save_history([])
        st.rerun()

    st.divider()

    if st.session_state.messages:
        for msg in st.session_state.messages:
            icon = "🧑" if msg["role"] == "user" else "🤖"
            label = msg["content"][:55] + ("…" if len(msg["content"]) > 55 else "")
            st.markdown(f"{icon} {label}")
    else:
        st.caption("No messages yet. Start chatting!")

    st.divider()

    st.subheader("📄 Upload PDF")
    uploaded = st.file_uploader(
        "Drop a PDF to ingest",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded and uploaded.name not in st.session_state.ingested_files:
        save_dir = "data/uploads"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, uploaded.name)

        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())

        with st.spinner(f"Processing {uploaded.name}… this may take a minute."):
            try:
                from src.ingestion.ingestion import run_ingestion

                result = run_ingestion(save_path)
                st.success(
                    f"✅ **{uploaded.name}** ingested — "
                    f"{result['chunks_ingested']} chunks indexed."
                )
                st.session_state.ingested_files.append(uploaded.name)
            except Exception:
                logger.exception("Ingestion failed for %s", uploaded.name)
                st.error(
                    f"❌ **{uploaded.name}** could not be processed. "
                    "Check the server logs for details."
                )

    if st.session_state.ingested_files:
        st.caption("📚 Indexed: " + ", ".join(st.session_state.ingested_files))


# ── Main chat area ────────────────────────────────────────────────────────────
st.title("🏦 Financial RAG Assistant")
st.caption(
    "Ask anything about banking data (transactions, loans, FDs) or product policies (rates, charges, eligibility)."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about transactions, loans, policies…"):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        # Initialise all locals up front so no branch leaves them undefined
        full_response = "⚠️ Could not process your request."
        query_path = classify_query(prompt)
        sub_queries = [prompt]
        sql_answer = ""
        rag_answer = ""

        logger.info("[UI] query_path=%s  prompt=%s", query_path, prompt[:80])

        # ══════════════════════════════════════════════════════════════════════
        # PATH G — GREETING  (casual conversation, no document search)
        # ══════════════════════════════════════════════════════════════════════
        if query_path == "greeting":
            greeting_responses = {
                "hello": "👋 Hello! I'm your Financial RAG Assistant. I can help you with banking data, loan information, transactions, and product policies. What would you like to know?",
                "hi": "👋 Hi there! I'm here to help with financial questions. Ask me about transactions, loans, interest rates, or any banking policies. What do you need?",
                "hey": "👋 Hey! Ready to help with your banking questions. What can I assist you with?",
                "good morning": "🌅 Good morning! I'm your Financial Assistant. How can I help with your banking needs today?",
                "good afternoon": "☀️ Good afternoon! What financial questions can I help you with?",
                "good evening": "🌙 Good evening! How can I assist with your banking information?",
                "how are you": "😊 I'm doing great, thanks for asking! I'm ready to help with your banking and financial questions. What would you like to know?",
                "what can you do": "🤖 I can help you with:\n- **Banking Data**: Transactions, accounts, loans, EMI status\n- **Product Policies**: Interest rates, charges, eligibility criteria, fees\n- **Hybrid Queries**: Combined questions like 'What's the interest rate on my loan?'\n\nWhat would you like to know?",
                "who are you": "🏦 I'm a Financial RAG Assistant powered by AI. I can access your banking database and product knowledge documents to answer your questions accurately.",
                "thank you": "You're welcome! Feel free to ask me anything about your finances.",
                "thanks": "Anytime! Happy to help with your financial questions.",
                "bye": "👋 Goodbye! Feel free to come back if you have more questions!",
                "goodbye": "👋 Take care! See you soon!",
                "help": "📚 I can help with:\n- **Account Info**: Check transactions, balances, loan details\n- **Product Info**: Learn about rates, charges, eligibility\n- **Hybrid Questions**: Ask questions that need both data and policy info\n\nJust describe what you'd like to know!",
            }

            # Find matching response
            lower_prompt = prompt.lower().strip()
            response = None
            for key, val in greeting_responses.items():
                if key in lower_prompt:
                    response = val
                    break

            # Default greeting response if no specific match
            if not response:
                response = "👋 Hi! I'm your Financial RAG Assistant. How can I help you with banking information today?"

            full_response = response
            st.markdown(response)

        # ══════════════════════════════════════════════════════════════════════
        # PATH O — OUT-OF-SCOPE  (not banking-related)
        # ══════════════════════════════════════════════════════════════════════
        elif query_path == "out-of-scope":
            out_of_scope_response = """
🏦 **Scope Limitation**

I'm specifically designed as a **Banking Assistant** and can only help with:
- 💳 **Banking Transactions**: Account history, transfers, balance inquiries
- 🏧 **Account Management**: Loans, fixed deposits, credit cards, EMI status
- 📋 **Product Policies**: Interest rates, charges, eligibility criteria, fees
- ❓ **FAQ**: General banking questions and product information

Your question appears to be outside my scope. Please ask me anything related to **banking and financial services**, and I'll be happy to help! 😊

**Example questions I can answer:**
- "Show my transactions from last month"
- "What's the interest rate on personal loans?"
- "How do I apply for a credit card?"
- "What's my current account balance?"
"""
            full_response = out_of_scope_response
            st.markdown(out_of_scope_response)
            logger.info("[UI] Out-of-scope question detected: %s", prompt[:80])

        else:
            # ── Load pipeline once ────────────────────────────────────────────────
            try:
                (
                    stream_answer,
                    token_guard_node,
                    run_search_agent,
                    query_documents_multi,
                    regex_classify,
                    split_compound_query,
                    rerank_documents,
                    Document,
                ) = _load_pipeline()
                sub_queries = split_compound_query(prompt)
            except Exception:
                logger.exception("Pipeline import failed")
                st.error("⚠️ Failed to load the assistant. Check server logs.")
                st.stop()

            # ══════════════════════════════════════════════════════════════════════
            # PATH A — SQL only
            # ══════════════════════════════════════════════════════════════════════
            if query_path == "sql":
                with st.spinner("🗄️ Querying banking database…"):
                    try:
                        agent_result = run_search_agent(prompt)
                        sql_answer = agent_result.get("answer", "")
                        sql_cites = agent_result.get("citations", [])

                        if sql_answer and "no data" not in sql_answer.lower():
                            st.markdown(sql_answer)
                            if sql_cites:
                                with st.expander("🗄️ Tables queried"):
                                    for c in sql_cites:
                                        st.markdown(f"- `{c}`")
                        else:
                            st.warning(
                                "No matching records found in the banking database."
                            )
                            sql_answer = (
                                "No matching records found in the banking database."
                            )

                    except Exception:
                        logger.exception("SQL agent failed for query: %s", prompt)
                        st.error(
                            "⚠️ Database query failed. Check AGENTIC_RAG_DB_URL in your .env file."
                        )
                        sql_answer = ""

            # ══════════════════════════════════════════════════════════════════════
            # PATH B — RAG only
            # ══════════════════════════════════════════════════════════════════════
            elif query_path == "rag":
                with st.spinner("🔍 Searching documents…"):
                    try:
                        enriched = _enrich_query(prompt, st.session_state.messages[:-1])
                        raw = query_documents_multi(prompt, k=20)
                        docs = [
                            Document(
                                page_content=r["content"],
                                metadata=r.get("metadata", {}),
                            )
                            for r in raw
                        ]

                        if not docs:
                            st.warning(
                                "⚠️ No relevant content found in uploaded documents. "
                                "Please upload and ingest a PDF first."
                            )
                            rag_answer = "No relevant documents found."
                        else:
                            try:
                                reranked = rerank_documents(prompt, docs)
                            except Exception as rerank_err:
                                logger.exception("Reranking failed: %s", rerank_err)
                                st.caption(
                                    "⚠️ Reranking unavailable — using vector-search order."
                                )
                                reranked = docs

                            state = {
                                "query": prompt,
                                "sub_queries": sub_queries,
                                "retrieved_docs": docs,
                                "reranked_docs": reranked,
                                "ctx_tokens": 0,
                                "route": "document",
                                "generated_sql": "",
                                "sql_result": "",
                                "response": {},
                            }
                            state = token_guard_node(state)

                            if state.get("reranked_docs"):
                                try:
                                    rag_answer = st.write_stream(
                                        stream_answer(enriched, state["reranked_docs"])
                                    )
                                except Exception:
                                    logger.exception("Streaming failed for: %s", prompt)
                                    rag_answer = "⚠️ Could not generate an answer. Please try again."
                                    st.warning(rag_answer)

                                sources: list[str] = []
                                for doc in state["reranked_docs"]:
                                    m = doc.metadata
                                    src = m.get("source_file") or m.get(
                                        "source", "unknown"
                                    )
                                    pg = m.get("page_number")
                                    lbl = src + (f", p.{pg}" if pg else "")
                                    if lbl not in sources:
                                        sources.append(lbl)
                                if sources:
                                    with st.expander(
                                        f"📎 Document sources ({len(sources)})"
                                    ):
                                        for s in sources:
                                            st.markdown(f"- {s}")

                    except Exception:
                        logger.exception("RAG pipeline failed for: %s", prompt)
                        st.error("⚠️ Document search failed. Check server logs.")
                        rag_answer = ""

            # ══════════════════════════════════════════════════════════════════════
            # PATH C — HYBRID: collect SQL + RAG context, synthesise ONE answer
            # ══════════════════════════════════════════════════════════════════════
            elif query_path == "hybrid":
                sql_context = ""
                rag_context = ""
                doc_sources: list[str] = []

                # Step 1: run SQL agent silently (no display yet)
                with st.spinner("🗄️ Querying banking database…"):
                    try:
                        agent_result = run_search_agent(prompt)
                        sql_context = agent_result.get("answer", "")
                        sql_cites = agent_result.get("citations", [])
                        logger.info("[hybrid] SQL context length=%d", len(sql_context))
                    except Exception:
                        logger.exception("SQL agent failed for query: %s", prompt)
                        sql_context = ""

                # Step 2: run RAG pipeline silently (no display yet)
                with st.spinner("🔍 Searching knowledge base…"):
                    try:
                        raw = query_documents_multi(prompt, k=20)
                        docs = [
                            Document(
                                page_content=r["content"],
                                metadata=r.get("metadata", {}),
                            )
                            for r in raw
                        ]
                        if docs:
                            try:
                                reranked = rerank_documents(prompt, docs)
                            except Exception:
                                reranked = docs

                            state = {
                                "query": prompt,
                                "sub_queries": sub_queries,
                                "retrieved_docs": docs,
                                "reranked_docs": reranked,
                                "ctx_tokens": 0,
                                "route": "document",
                                "generated_sql": "",
                                "sql_result": "",
                                "response": {},
                            }
                            state = token_guard_node(state)
                            kept = state.get("reranked_docs", [])

                            rag_context = "\n\n".join(
                                f"[{d.metadata.get('source_file', 'unknown')}] {d.page_content}"
                                for d in kept
                            )

                            for doc in kept:
                                m = doc.metadata
                                src = m.get("source_file") or m.get("source", "unknown")
                                pg = m.get("page_number")
                                lbl = src + (f", p.{pg}" if pg else "")
                                if lbl not in doc_sources:
                                    doc_sources.append(lbl)

                            logger.info(
                                "[hybrid] RAG context length=%d docs=%d",
                                len(rag_context),
                                len(kept),
                            )
                    except Exception:
                        logger.exception("RAG pipeline failed for: %s", prompt)
                        rag_context = ""

                # Step 3: synthesise a single unified answer
                with st.spinner("✍️ Composing answer…"):
                    try:
                        from langchain_openai import ChatOpenAI

                        combined_context = ""
                        if (
                            sql_context
                            and "no data" not in sql_context.lower()
                            and "no matching" not in sql_context.lower()
                        ):
                            combined_context += f"[Database records]\n{sql_context}\n\n"
                        if rag_context:
                            combined_context += (
                                f"[Product knowledge base]\n{rag_context}"
                            )
                        if not combined_context:
                            combined_context = "NO_DATA_FOUND"

                        enriched = _enrich_query(prompt, st.session_state.messages[:-1])
                        synthesis_prompt = f"""\
You are a financial analyst assistant for NorthStar Bank.

User question:
{enriched}

Retrieved context (database records and product documents):
{combined_context}

Instructions:
- Answer ALL parts of the question in a single, cohesive response.
- Do NOT split into separate SQL and document sections.
- Use the database records for specific account/loan/transaction data.
- Use the product knowledge base for policies, fees, rates, and eligibility.
- Where context is missing for a specific part, say so briefly inline.
- Present any tabular data as a clean markdown table.
- Be concise and factual. NEVER reveal mobile numbers, email addresses, or customer names.
- End with a one-line "Sources: <table or file names>" note.
"""
                        llm = ChatOpenAI(
                            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                            api_key=os.getenv("OPENAI_API_KEY"),
                            temperature=0,
                            streaming=True,
                        )

                        def _hybrid_stream():
                            for chunk in llm.stream(synthesis_prompt):
                                token = (
                                    chunk.content
                                    if hasattr(chunk, "content")
                                    else str(chunk)
                                )
                                if token:
                                    yield token

                        full_response = st.write_stream(_hybrid_stream())

                        if doc_sources:
                            with st.expander(
                                f"📎 Document sources ({len(doc_sources)})"
                            ):
                                for s in doc_sources:
                                    st.markdown(f"- {s}")

                    except Exception:
                        logger.exception("Hybrid synthesis failed for: %s", prompt)
                        # Graceful fallback: show whatever we got
                        fallback_parts = [p for p in [sql_context, rag_context] if p]
                        full_response = (
                            "\n\n".join(fallback_parts)
                            if fallback_parts
                            else "⚠️ No data found."
                        )
                        st.markdown(full_response)

            # ── Compose final persisted response ──────────────────────────────────
            if query_path == "sql":
                full_response = sql_answer or "⚠️ Database query returned no results."
            elif query_path == "rag":
                full_response = rag_answer or "⚠️ No answer found in documents."
            # hybrid: full_response already set inside the hybrid block above

            # ── Footer metadata ───────────────────────────────────────────────────
            if sub_queries and len(sub_queries) > 1:
                with st.expander("🔀 Questions detected"):
                    for i, sq in enumerate(sub_queries, 1):
                        st.markdown(f"**{i}.** {sq}")

            path_labels = {
                "greeting": "💬 Greeting",
                "out-of-scope": "🚫 Out-of-Scope",
                "sql": "🗄️ SQL",
                "rag": "📄 RAG",
                "hybrid": "🔀 Hybrid (SQL + RAG)",
            }
            st.caption(f"Query path: `{path_labels.get(query_path, query_path)}`")

    # ── Persist conversation ──────────────────────────────────────────────────
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
        }
    )
    _save_history(st.session_state.messages)

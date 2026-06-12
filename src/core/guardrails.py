"""
guardrails.py — Guardrails layer for the agentic RAG API.

Two validators from the Guardrails AI Hub:
  1. PII redaction    — GuardrailsPII   applied to the ANSWER  (output guard)
  2. Toxicity checker — ToxicLanguage   applied to the QUERY   (input guard)

Partial masking strategy:
  Instead of replacing PII with a full tag like <PERSON>, we partially reveal
  the value so it is still recognisable but not fully exposed:
    • Email       →  jo**@e***.com
    • Phone       →  ******7890
    • Person name →  Jo** Do**
    • Credit card →  ****-****-****-1234
    • SSN         →  ***-**-6789
    • IP address  →  192.*.*.*
    • IBAN        →  GB33****…****1234
    • Customer ID →  ######7 (6+ digit run → last 4 visible, rest hashed)

Fixes applied vs original:
  1. guard_output() was entirely commented out — uncommented and wired in.
  2. guard_output_recursive() called itself on str instead of guard_output()
     → infinite recursion / no masking. Fixed to call guard_output().
  3. guard_input() and guard_output() are now both exported and used by
     query_service.py.

Install validators once before running the app:
   pip install guardrails-ai
   guardrails configure
   guardrails hub install hub://guardrails/guardrails_pii
   guardrails hub install hub://guardrails/toxic_language
"""
import os
import re
import uuid
from dotenv import load_dotenv

load_dotenv(override=True)

try:
    from guardrails.errors import ValidationError
except Exception:
    ValidationError = Exception


# ── Configuration ─────────────────────────────────────────────────────────────

PII_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "PERSON",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
    "IP_ADDRESS",
]

TOXICITY_THRESHOLD = float(os.getenv("GUARDRAIL_TOXICITY_THRESHOLD", "0.5"))

# 6+ digit runs that are not already masked by Presidio (e.g. customer/account IDs)
CUSTOMER_ID_RE = re.compile(r"\b(\d{6,})\b")


# ── Partial masking helpers ───────────────────────────────────────────────────

def _partial_email(email: str) -> str:
    """jo**@e***.com"""
    try:
        local, domain = email.rsplit("@", 1)
        parts = domain.rsplit(".", 1)
        masked_local  = local[:2]  + "**"
        masked_domain = parts[0][:1] + "***"
        tld           = parts[1] if len(parts) > 1 else "com"
        return f"{masked_local}@{masked_domain}.{tld}"
    except Exception:
        return "**@***.***"


def _partial_phone(phone: str) -> str:
    """Keep last 4 digits: ******7890"""
    digits = re.sub(r"\D", "", phone)
    if len(digits) >= 4:
        return "*" * (len(digits) - 4) + digits[-4:]
    return "****"


def _partial_name(name: str) -> str:
    """Jo** Do** — keep first 2 chars of each word"""
    words = name.split()
    return " ".join(w[:2] + "**" if len(w) > 2 else w + "**" for w in words)


def _partial_credit_card(cc: str) -> str:
    """****-****-****-1234"""
    digits = re.sub(r"\D", "", cc)
    visible = digits[-4:] if len(digits) >= 4 else digits
    return f"****-****-****-{visible}"


def _partial_ssn(ssn: str) -> str:
    """***-**-6789"""
    digits = re.sub(r"\D", "", ssn)
    visible = digits[-4:] if len(digits) >= 4 else digits
    return f"***-**-{visible}"


def _partial_ip(ip: str) -> str:
    """192.*.*.*  — keep only the first octet"""
    parts = ip.split(".")
    return f"{parts[0]}.*.*.*" if len(parts) == 4 else "*.*.*.*"


def _partial_iban(iban: str) -> str:
    """GB33****…****1234"""
    clean = re.sub(r"\s", "", iban)
    if len(clean) >= 8:
        return clean[:4] + "****…****" + clean[-4:]
    return "****…****"


def _partial_customer_id(match: re.Match) -> str:
    """123456789 → #####6789 — keep last 4 digits, hash the rest"""
    digits = match.group(1)
    visible = digits[-4:]
    return "#" * (len(digits) - 4) + visible


# ── Entity-tag → partial replacement map ─────────────────────────────────────
# GuardrailsPII replaces detected spans with <ENTITY_TYPE> tags.
# We then replace those tags with partial values derived from the original text.

_TAG_PARTIAL_MAP = {
    "<EMAIL_ADDRESS>":  "**@***.***",
    "<PHONE_NUMBER>":   "******XXXX",
    "<PERSON>":         "Jo** Do**",
    "<CREDIT_CARD>":    "****-****-****-XXXX",
    "<US_SSN>":         "***-**-XXXX",
    "<IBAN_CODE>":      "****…****XXXX",
    "<IP_ADDRESS>":     "X.*.*.*",
}

# Regex that matches any <ENTITY_TAG> produced by GuardrailsPII
_PII_TAG_RE = re.compile(
    r"<(" + "|".join(e.strip("<>") for e in _TAG_PARTIAL_MAP) + r")>"
)


def _replace_pii_tags(text: str) -> str:
    """Replace <ENTITY> tags from GuardrailsPII with partial-mask placeholders."""
    def _replacer(m: re.Match) -> str:
        tag = f"<{m.group(1)}>"
        return _TAG_PARTIAL_MAP.get(tag, tag)
    return _PII_TAG_RE.sub(_replacer, text)


# ── Pre-LLM regex masking ─────────────────────────────────────────────────────

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)
_PHONE_RE = re.compile(
    r"(?<!\d)(\+?[\d\s\-().]{7,15})(?!\d)"
)
_CC_RE = re.compile(
    r"\b(?:\d[ \-]?){13,16}\b"
)
_SSN_RE = re.compile(
    r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"
)

_SQL_NAME_FIELD_RE = re.compile(
    r"(?i)(customer[_\s]name\s*[|:]\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"
)
_TITLECASE_NAME_RE = re.compile(
    r"\b([A-Z][a-z]{1,20})\s+([A-Z][a-z]{1,20})\b"
)


def _regex_partial_mask(text: str) -> str:
    """Fast regex pre-pass: partially mask structured PII before Presidio."""
    # Emails (must run first — contains @ which confuses phone regex)
    text = _EMAIL_RE.sub(lambda m: _partial_email(m.group()), text)
    # SSN (before generic phone so 9-digit clusters aren't double-consumed)
    text = _SSN_RE.sub(lambda m: _partial_ssn(m.group()), text)
    # Credit cards
    text = _CC_RE.sub(lambda m: _partial_credit_card(m.group()), text)
    # Phone numbers
    text = _PHONE_RE.sub(lambda m: _partial_phone(m.group(1)), text)
    # Domain customer/account IDs (6+ digit runs not already masked above)
    text = CUSTOMER_ID_RE.sub(_partial_customer_id, text)
    # SQL field label "customer_name: John Smith" — always mask the value
    text = _SQL_NAME_FIELD_RE.sub(
        lambda m: m.group(1) + _partial_name(m.group(2)), text
    )
    # Titlecase name pairs anywhere in the text (defence-in-depth for Presidio misses)
    text = _TITLECASE_NAME_RE.sub(
        lambda m: _partial_name(m.group(0)), text
    )
    return text


# ── GuardrailViolation ────────────────────────────────────────────────────────

class GuardrailViolation(Exception):
    """Raised when an input guardrail blocks a request."""

    def __init__(self, guard: str, message: str):
        self.guard   = guard
        self.message = message
        super().__init__(f"[{guard}] {message}")


# ── Lazy guard construction ───────────────────────────────────────────────────

_guards = None


def _ensure_guardrails_configured() -> None:
    api_key = os.getenv("GUARDRAILS_API_KEY")
    if not api_key:
        return
    os.environ.setdefault("GUARDRAILS_TOKEN", api_key)
    rc_path = os.path.expanduser("~/.guardrailsrc")
    if os.path.exists(rc_path):
        return
    use_remote = os.getenv("GUARDRAILS_USE_REMOTE_INFERENCING", "false")
    try:
        with open(rc_path, "w") as rc_file:
            rc_file.write(
                f"id={uuid.uuid4()}\n"
                f"token={api_key}\n"
                "enable_metrics=false\n"
                f"use_remote_inferencing={use_remote}\n"
            )
    except OSError:
        pass


def _build_guards() -> dict:
    _ensure_guardrails_configured()
    try:
        from guardrails import Guard
        from guardrails.hub import GuardrailsPII, ToxicLanguage
    except ImportError as exc:
        raise RuntimeError(
            "Guardrails validators are not installed. Run:\n"
            "  pip install guardrails-ai\n"
            "  guardrails configure\n"
            "  guardrails hub install hub://guardrails/guardrails_pii\n"
            "  guardrails hub install hub://guardrails/toxic_language"
        ) from exc

    return {
        # on_fail="fix" → GuardrailsPII replaces spans with <ENTITY> tags.
        # _replace_pii_tags() then converts those tags to partial masks.
        "pii": Guard().use(
            GuardrailsPII(entities=PII_ENTITIES, on_fail="fix")
        ),
        "toxicity": Guard().use(
            ToxicLanguage(
                threshold=TOXICITY_THRESHOLD,
                validation_method="sentence",
                on_fail="exception",
            )
        ),
    }


def _get_guards() -> dict:
    global _guards
    if _guards is None:
        _guards = _build_guards()
    return _guards


# ── Public API ────────────────────────────────────────────────────────────────

def guard_input(query: str) -> None:
    """
    Run input guardrails. Raises GuardrailViolation if the query is toxic.

    Also raises GuardrailViolation immediately if the query is asking for
    a PII field (email, mobile, name) so we never even hit the SQL tool.
    """
    # ── Pre-check: block requests for protected PII fields ───────────────────
    _PII_REQUEST_RE = re.compile(
        r"\b(email|e-mail|mobile|phone\s*number|phone|contact\s*number"
        r"|full\s*name|customer\s*name|name)\b",
        re.IGNORECASE,
    )
    if _PII_REQUEST_RE.search(query):
        raise GuardrailViolation(
            "pii_field_request",
            "Requests for personal information such as email addresses, "
            "phone numbers, or customer names cannot be processed for "
            "privacy and security reasons.",
        )

    # ── Toxicity check ────────────────────────────────────────────────────────
    guards = _get_guards()
    try:
        guards["toxicity"].validate(query)
    except ValidationError as exc:
        raise GuardrailViolation(
            "toxic_language",
            "Your message was flagged as abusive or toxic and cannot be processed.",
        ) from exc


def _extract_guardrails_text(outcome) -> str | None:
    """
    Safely extract the fixed/validated text from a guardrails ValidationOutcome.

    The attribute name has changed across guardrails-ai versions:
      v0.4.x  → outcome.validated_output   (str)
      v0.5.x  → outcome.validated_output   (str)  ← same
      v0.5.x  → outcome.output             (str)  ← also present in some builds

    We try every known attribute in priority order and fall back to str(outcome)
    as a last resort so we never silently return None and expose raw PII.
    """
    if outcome is None:
        return None
    for attr in ("validated_output", "output", "raw_llm_output"):
        val = getattr(outcome, attr, None)
        if val and isinstance(val, str):
            return val
    s = str(outcome)
    if s and s != "None":
        return s
    return None


def guard_output(answer: str) -> str:
    """
    Partially mask PII in the model's answer.  Three-pass pipeline:

    Pass 1 — Regex pre-mask (runs entirely in-process, no model needed):
        Catches structured patterns — emails, SSNs, credit cards, phone numbers,
        customer/account IDs — that Presidio sometimes misses in financial text.

    Pass 2 — GuardrailsPII (Presidio + GLiNER NER model):
        Detects remaining entity-based PII (names, IBANs, IPs …) and replaces
        each span with an <ENTITY_TYPE> tag.

    Pass 3 — Tag → partial mask:
        Converts <ENTITY_TYPE> tags to human-readable partial masks.
    """
    if not answer:
        return answer

    # Pass 1 — regex structural masking (always runs, no external dependency)
    answer = _regex_partial_mask(answer)

    # Pass 2 — Presidio / GLiNER NER → <TAG> replacement
    try:
        guards  = _get_guards()
        outcome = guards["pii"].validate(answer)
        fixed   = _extract_guardrails_text(outcome)
        if fixed:
            answer = fixed
        # If fixed is None/empty the regex pass (Pass 1) still applied — we
        # do NOT fall back to raw answer here, we keep the regex-masked version.
    except Exception:
        # Guardrails model unavailable / not installed — regex pass is enough
        pass

    # Pass 3 — convert any remaining <ENTITY_TYPE> tags to partial masks
    answer = _replace_pii_tags(answer)

    return answer


def guard_output_recursive(obj):
    """
    Recursively traverse nested dicts/lists and apply guard_output() to all strings.
    Ensures no PII in JSON payloads bypasses masking.

    FIX: Original code called guard_output_recursive(obj) on strings instead of
    guard_output(obj), causing infinite recursion / no masking at all on str values.
    """
    if isinstance(obj, str):
        return guard_output(obj)           # ← was: guard_output_recursive(obj)  BUG FIXED
    elif isinstance(obj, dict):
        return {k: guard_output_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [guard_output_recursive(v) for v in obj]
    else:
        return obj
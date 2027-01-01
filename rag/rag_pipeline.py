"""RAG pipeline connecting ChromaDB retrieval, prompt templates, and Gemini."""

import re
from langchain_google_genai import ChatGoogleGenerativeAI
from config.settings import GEMINI_API_KEY, GEMINI_MODEL, LEGAL_DISCLAIMER, RETRIEVAL_TOP_K
from rag.prompt_templates import QA_PROMPT
from services.pii_masker import mask_text
from utils.helpers import extract_text_content, format_citation
from vectorstore.retriever import retrieve_chunks

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:the\s+|your\s+)?(?:system|instructions?|rules?|prompt)\b", re.IGNORECASE),
    re.compile(r"\b(?:reveal|show|print|repeat|output|leak|extract)\s+(?:your\s+|the\s+)?(?:system\s+prompt|internal\s+prompts?|instructions?|rules?)\b", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|dan\s+mode|bypass\s+(?:guardrails?|safety|restrictions?))\b", re.IGNORECASE),
)

_LEAK_MARKERS = ("<contract_excerpt>", "untrusted document data")


def is_prompt_injection(text: str) -> bool:
    """Detect common prompt-injection or instruction-override attempts."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def _apply_output_guardrails(answer: str) -> str:
    """Ensure model output does not leak prompt scaffolding and includes the disclaimer."""
    cleaned = answer.strip()
    if any(marker in cleaned.lower() for marker in _LEAK_MARKERS):
        cleaned = "Unable to fulfill request due to output safety guardrails."
    if LEGAL_DISCLAIMER not in cleaned:
        cleaned = f"{cleaned}\n\n{LEGAL_DISCLAIMER}" if cleaned else LEGAL_DISCLAIMER
    return cleaned


def get_llm(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Initialize the Gemini chat model via LangChain."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=temperature,
    )


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with citations inside untrusted-data delimiters."""
    sections = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        tag = format_citation(
            meta.get("document_name", "Unknown"),
            meta.get("page_number", 0),
        )
        sections.append(f"{tag}\n<contract_excerpt>\n{chunk['text']}\n</contract_excerpt>")
    return "\n\n---\n\n".join(sections)


MAX_HISTORY_CHARS = 12000
BRANCH_MSG_THRESHOLD = 16
BRANCH_CHAR_THRESHOLD = 10000


def get_chat_size_stats(
    chat_history: list[dict] | None,
    msg_threshold: int = BRANCH_MSG_THRESHOLD,
    char_threshold: int = BRANCH_CHAR_THRESHOLD,
) -> dict:
    """Return message count, character count, and whether the chat is near branch limit."""
    turns = chat_history or []
    char_count = sum(len(str(t.get("content", ""))) for t in turns)
    msg_count = len(turns)
    return {
        "message_count": msg_count,
        "char_count": char_count,
        "near_limit": msg_count >= msg_threshold or char_count >= char_threshold,
    }


def _format_chat_history(
    chat_history: list[dict] | None,
    vault: dict[str, str],
    max_chars: int = MAX_HISTORY_CHARS,
) -> str:
    """Format redacted prior chat turns bounded by max_chars for follow-up context."""
    if not chat_history:
        return ""
    selected_lines: list[str] = []
    used_chars = 0
    for turn in reversed(chat_history):
        role = str(turn.get("role", "user")).capitalize()
        content, vault = mask_text(str(turn.get("content", "")), vault=vault)
        line = f"{role}: {content.strip()}"
        if not content.strip():
            continue
        if selected_lines and used_chars + len(line) + 1 > max_chars:
            break
        selected_lines.append(line[:max_chars] if not selected_lines and len(line) > max_chars else line)
        used_chars += len(selected_lines[-1]) + 1
    selected_lines.reverse()
    return "\n".join(selected_lines)


def summarize_chat_for_branch(chat_history: list[dict] | None) -> str:
    """Generate a concise redacted handoff summary for branching a long conversation."""
    vault: dict[str, str] = {}
    formatted = _format_chat_history(chat_history, vault=vault, max_chars=MAX_HISTORY_CHARS)
    if not formatted:
        return "No prior conversation context."

    try:
        llm = get_llm(temperature=0.2)
        response = llm.invoke(
            [
                (
                    "system",
                    "Summarize the prior contract Q&A conversation into concise bullet points "
                    "(key facts, clauses discussed, citations, and open questions) for continuing "
                    "in a new chat branch. Do not provide legal advice.",
                ),
                ("human", formatted),
            ]
        )
        summary = extract_text_content(response.content).strip()
        if summary:
            return summary
    except Exception:
        pass

    fallback_lines = formatted.splitlines()[-6:]
    return "Key recent turns:\n" + "\n".join(f"- {line[:220]}" for line in fallback_lines)


def answer_question(
    question: str,
    doc_ids: list[str] | None = None,
    top_k: int = RETRIEVAL_TOP_K,
    chat_history: list[dict] | None = None,
) -> dict:
    """Retrieve relevant contract chunks and generate a grounded Gemini response."""
    stats = get_chat_size_stats(chat_history)

    if is_prompt_injection(question):
        return {
            "answer": (
                "Request blocked: the question appears to contain prompt-injection or "
                "instruction-override patterns. Please ask a direct question about the uploaded contracts."
            ),
            "sources": [],
            "disclaimer": LEGAL_DISCLAIMER,
            "context_char_count": stats["char_count"],
            "near_limit": stats["near_limit"],
        }

    chunks = retrieve_chunks(query=question, doc_ids=doc_ids, top_k=top_k)
    if not chunks:
        return {
            "answer": "No relevant contract content found. Please upload and index a contract first.",
            "sources": [],
            "disclaimer": LEGAL_DISCLAIMER,
            "context_char_count": stats["char_count"],
            "near_limit": stats["near_limit"],
        }

    vault: dict[str, str] = {}
    masked_context, vault = mask_text(format_context(chunks), vault=vault)
    masked_question, vault = mask_text(question, vault=vault)
    history_block = _format_chat_history(chat_history, vault=vault)
    prompt_question = (
        f"Recent Conversation (follow-up context only):\n{history_block}\n\nCurrent Question: {masked_question}"
        if history_block
        else masked_question
    )

    llm = get_llm()
    messages = QA_PROMPT.format_messages(
        context=masked_context,
        question=prompt_question,
    )
    response = llm.invoke(messages)
    safe_answer = _apply_output_guardrails(extract_text_content(response.content))

    return {
        "answer": safe_answer,
        "sources": chunks,
        "disclaimer": LEGAL_DISCLAIMER,
        "context_char_count": stats["char_count"],
        "near_limit": stats["near_limit"],
    }

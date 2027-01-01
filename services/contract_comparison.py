"""Two-contract comparison service."""

import json
import re
from config.settings import LEGAL_DISCLAIMER, PROCESSED_DIR
from rag.prompt_templates import COMPARISON_PROMPT
from rag.rag_pipeline import format_context, get_llm
from utils.helpers import extract_text_content
from vectorstore.retriever import retrieve_chunks


def _get_contract_context(doc_id: str) -> tuple[str, str]:
    """Return (document_name, page-tagged context) for a contract."""
    path = PROCESSED_DIR / f"{doc_id}.json"
    if path.exists():
        pages = json.loads(path.read_text(encoding="utf-8"))
        if pages:
            name = pages[0]["metadata"].get("document_name", doc_id)
            ctx = "\n\n".join(
                f"[Page {p['metadata']['page_number']}]\n{p['text']}"
                for p in pages
                if p.get("text")
            )
            return name, ctx

    chunks = retrieve_chunks(
        query="parties scope payment terms duration termination obligations",
        doc_ids=[doc_id],
        top_k=10,
    )
    if not chunks:
        return doc_id, "No content available."
    name = chunks[0]["metadata"].get("document_name", doc_id)
    return name, format_context(chunks)


_BR_TAG_RE = re.compile(r"(?:\s*<br\s*/?>\s*)+", re.IGNORECASE)


def _clean_comparison_markdown(text: str) -> str:
    """Normalize literal HTML <br> tags so Streamlit renders clean markdown."""
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            cleaned_lines.append(_BR_TAG_RE.sub("; ", line))
        else:
            cleaned_lines.append(_BR_TAG_RE.sub("\n", line))
    return "\n".join(cleaned_lines)


def compare_contracts(doc_id_a: str, doc_id_b: str) -> dict:
    """Compare two uploaded contracts and return a structured difference analysis."""
    doc_a_name, doc_a_context = _get_contract_context(doc_id_a)
    doc_b_name, doc_b_context = _get_contract_context(doc_id_b)

    llm = get_llm()
    messages = COMPARISON_PROMPT.format_messages(
        doc_a_name=doc_a_name,
        doc_a_context=doc_a_context,
        doc_b_name=doc_b_name,
        doc_b_context=doc_b_context,
    )
    response = llm.invoke(messages)

    return {
        "doc_a_name": doc_a_name,
        "doc_b_name": doc_b_name,
        "comparison": _clean_comparison_markdown(extract_text_content(response.content)),
        "disclaimer": LEGAL_DISCLAIMER,
    }

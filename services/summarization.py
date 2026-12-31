"""Contract summarization service."""

import json
from config.settings import LEGAL_DISCLAIMER, PROCESSED_DIR
from rag.prompt_templates import SUMMARIZATION_PROMPT
from rag.rag_pipeline import format_context, get_llm
from utils.helpers import extract_text_content
from vectorstore.retriever import retrieve_chunks


def _load_processed_pages(doc_id: str) -> list[dict]:
    """Load preprocessed pages from disk if available."""
    path = PROCESSED_DIR / f"{doc_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def summarize_contract(doc_id: str, document_name: str | None = None) -> dict:
    """Generate an executive summary for a contract with page citations."""
    pages = _load_processed_pages(doc_id)
    if pages:
        doc_label = document_name or pages[0]["metadata"].get("document_name", doc_id)
        context = "\n\n---\n\n".join(
            f"[Page {p['metadata']['page_number']}]\n{p['text']}"
            for p in pages
            if p.get("text")
        )
    else:
        chunks = retrieve_chunks(
            query="contract overview parties payment terms duration termination obligations",
            doc_ids=[doc_id],
            top_k=10,
        )
        if not chunks:
            return {
                "summary": "No content found for this contract.",
                "disclaimer": LEGAL_DISCLAIMER,
            }
        doc_label = document_name or chunks[0]["metadata"].get("document_name", doc_id)
        context = format_context(chunks)

    llm = get_llm()
    messages = SUMMARIZATION_PROMPT.format_messages(
        document_name=doc_label,
        context=context,
    )
    response = llm.invoke(messages)

    return {
        "summary": extract_text_content(response.content),
        "disclaimer": LEGAL_DISCLAIMER,
    }

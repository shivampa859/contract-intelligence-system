"""Structured key-information extraction service for contracts."""

import json
from config.settings import LEGAL_DISCLAIMER, PROCESSED_DIR
from rag.prompt_templates import EXTRACTION_PROMPT
from rag.rag_pipeline import format_context, get_llm
from utils.helpers import extract_text_content, safe_json_loads
from vectorstore.retriever import retrieve_chunks


def extract_contract_info(doc_id: str, document_name: str | None = None) -> dict:
    """Extract parties, dates, payment, duration, termination, and obligations."""
    path = PROCESSED_DIR / f"{doc_id}.json"
    if path.exists():
        pages = json.loads(path.read_text(encoding="utf-8"))
        doc_label = document_name or pages[0]["metadata"].get("document_name", doc_id)
        context = "\n\n---\n\n".join(
            f"[Page {p['metadata']['page_number']}]\n{p['text']}"
            for p in pages
            if p.get("text")
        )
    else:
        chunks = retrieve_chunks(
            query="parties effective date payment terms duration termination obligations",
            doc_ids=[doc_id],
            top_k=12,
        )
        if not chunks:
            return {"data": None, "raw": "No content found.", "disclaimer": LEGAL_DISCLAIMER}
        doc_label = document_name or chunks[0]["metadata"].get("document_name", doc_id)
        context = format_context(chunks)

    llm = get_llm(temperature=0.0)
    messages = EXTRACTION_PROMPT.format_messages(
        document_name=doc_label,
        context=context,
    )
    response = llm.invoke(messages)
    raw_text = extract_text_content(response.content)
    parsed = safe_json_loads(raw_text)

    return {
        "data": parsed,
        "raw": raw_text,
        "disclaimer": LEGAL_DISCLAIMER,
    }

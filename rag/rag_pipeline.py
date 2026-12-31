"""RAG pipeline connecting ChromaDB retrieval, prompt templates, and Gemini."""

from langchain_google_genai import ChatGoogleGenerativeAI
from config.settings import GEMINI_API_KEY, GEMINI_MODEL, LEGAL_DISCLAIMER, RETRIEVAL_TOP_K
from rag.prompt_templates import QA_PROMPT
from utils.helpers import extract_text_content, format_citation
from vectorstore.retriever import retrieve_chunks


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
    """Format retrieved chunks with standardized document and page citations."""
    sections = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        tag = format_citation(
            meta.get("document_name", "Unknown"),
            meta.get("page_number", 0),
        )
        sections.append(f"{tag}\n{chunk['text']}")
    return "\n\n---\n\n".join(sections)


def answer_question(
    question: str,
    doc_ids: list[str] | None = None,
    top_k: int = RETRIEVAL_TOP_K,
) -> dict:
    """Retrieve relevant contract chunks and generate a grounded Gemini response."""
    chunks = retrieve_chunks(query=question, doc_ids=doc_ids, top_k=top_k)
    if not chunks:
        return {
            "answer": "No relevant contract content found. Please upload and index a contract first.",
            "sources": [],
            "disclaimer": LEGAL_DISCLAIMER,
        }

    llm = get_llm()
    messages = QA_PROMPT.format_messages(
        context=format_context(chunks),
        question=question,
    )
    response = llm.invoke(messages)

    return {
        "answer": extract_text_content(response.content),
        "sources": chunks,
        "disclaimer": LEGAL_DISCLAIMER,
    }

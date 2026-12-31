"""Split cleaned PDF pages into overlapping chunks while preserving metadata."""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_pages(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split each page's text into chunks and attach page/document metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue

        meta = page.get("metadata", {})
        doc_id = meta["doc_id"]
        page_num = meta["page_number"]

        for idx, piece in enumerate(splitter.split_text(text)):
            chunk_id = f"{doc_id}_p{page_num}_c{idx}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": piece,
                    "metadata": {
                        "doc_id": doc_id,
                        "document_name": meta.get("document_name", ""),
                        "page_number": page_num,
                        "total_pages": meta.get("total_pages", 0),
                        "chunk_index": idx,
                    },
                }
            )

    return chunks

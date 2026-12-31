"""Persistent ChromaDB vector store operations."""

import chromadb
from config.settings import CHROMA_COLLECTION_NAME, CHROMA_DB_DIR, PROCESSED_DIR, UPLOADS_DIR


def get_collection():
    """Return the persistent ChromaDB collection for contract chunks."""
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[dict], embeddings: list[list[float]]) -> int:
    """Upsert document chunks, embeddings, and metadata into ChromaDB."""
    if not chunks:
        return 0
    collection = get_collection()
    collection.upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def document_exists(doc_id: str) -> bool:
    """Check whether any chunks for doc_id are already indexed."""
    collection = get_collection()
    res = collection.get(where={"doc_id": doc_id}, limit=1, include=[])
    return bool(res.get("ids"))


def list_documents() -> list[dict]:
    """Return unique indexed documents with doc_id, document_name, and total_pages."""
    collection = get_collection()
    res = collection.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for meta in res.get("metadatas") or []:
        doc_id = meta.get("doc_id")
        if doc_id and doc_id not in docs:
            docs[doc_id] = {
                "doc_id": doc_id,
                "document_name": meta.get("document_name", doc_id),
                "total_pages": meta.get("total_pages", 0),
            }
    return sorted(docs.values(), key=lambda d: d["document_name"].lower())


def delete_document(doc_id: str) -> int:
    """Permanently delete a document's vectors from ChromaDB and its local source files."""
    collection = get_collection()
    existing = collection.get(where={"doc_id": doc_id}, include=[])
    deleted_count = len(existing.get("ids") or [])
    if deleted_count:
        collection.delete(where={"doc_id": doc_id})

    for artifact_path in (UPLOADS_DIR / f"{doc_id}.pdf", PROCESSED_DIR / f"{doc_id}.json"):
        if artifact_path.exists():
            artifact_path.unlink()

    return deleted_count

"""Semantic similarity retrieval over ChromaDB with optional doc_id filtering."""

from config.settings import RETRIEVAL_TOP_K
from embeddings.embedding_generator import embed_query
from vectorstore.chroma_store import get_collection


def retrieve_chunks(
    query: str,
    doc_ids: list[str] | None = None,
    top_k: int = RETRIEVAL_TOP_K,
) -> list[dict]:
    """Retrieve top-k relevant chunks for a query, optionally filtered by doc_ids."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    where_filter = None
    if doc_ids:
        where_filter = (
            {"doc_id": doc_ids[0]}
            if len(doc_ids) == 1
            else {"doc_id": {"$in": doc_ids}}
        )

    results = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    return [
        {
            "chunk_id": cid,
            "text": text,
            "metadata": meta,
            "score": round(1.0 - dist, 4),
        }
        for cid, text, meta, dist in zip(ids, docs, metas, dists)
    ]

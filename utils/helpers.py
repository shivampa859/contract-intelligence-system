"""Shared utility helpers for document IDs, file handling, citations, and JSON parsing."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe slug from a filename stem."""
    stem = Path(filename).stem
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower()
    return slug or "contract"


def generate_doc_id(file_bytes: bytes, filename: str) -> str:
    """Generate a deterministic document ID from file content hash and filename."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
    slug = sanitize_filename(filename)[:32]
    return f"{slug}_{file_hash}"


def save_uploaded_pdf(file_bytes: bytes, original_filename: str, uploads_dir: Path) -> tuple[str, Path]:
    """Persist uploaded PDF bytes under uploads_dir using a deterministic doc_id."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    doc_id = generate_doc_id(file_bytes, original_filename)
    target_path = uploads_dir / f"{doc_id}.pdf"
    if not target_path.exists():
        target_path.write_bytes(file_bytes)
    return doc_id, target_path


def format_citation(document_name: str, page_number: int) -> str:
    """Format a standardized source citation tag."""
    return f"[Source: {document_name} | Page {page_number}]"


def safe_json_loads(raw_text: str) -> Any | None:
    """Parse JSON from an LLM response, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def extract_text_content(content: Any) -> str:
    """Normalize LLM response content (string or structured content blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"] if isinstance(block, dict) and "text" in block else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type", "text") == "text"
        ]
        return "\n".join(parts).strip()
    return str(content)

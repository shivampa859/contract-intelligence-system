"""PDF text extraction using PyMuPDF while preserving page-level metadata."""

from pathlib import Path
import pymupdf


def load_pdf_pages(
    pdf_path: Path,
    doc_id: str,
    document_name: str | None = None,
) -> list[dict]:
    """Extract raw text page-by-page from a PDF file.

    Returns a list of dicts, each containing `text` and `metadata` with
    `doc_id`, `document_name`, `page_number` (1-indexed), and `total_pages`.
    """
    resolved_path = Path(pdf_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"PDF not found: {resolved_path}")

    doc_label = document_name or resolved_path.name
    pages: list[dict] = []

    with pymupdf.open(resolved_path) as doc:
        total_pages = len(doc)
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append(
                {
                    "text": text,
                    "metadata": {
                        "doc_id": doc_id,
                        "document_name": doc_label,
                        "page_number": index,
                        "total_pages": total_pages,
                    },
                }
            )

    return pages

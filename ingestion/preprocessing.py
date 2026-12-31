"""Text cleaning and normalization for extracted PDF pages."""

import json
import re
from pathlib import Path


def clean_page_text(text: str) -> str:
    """Normalize whitespace and fix hyphenated line breaks on a single page."""
    if not text:
        return ""

    # Normalize line endings
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin words split across line breaks with a hyphen
    cleaned = re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)

    # Collapse horizontal whitespace on each line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    # Trim spaces around newlines and collapse 3+ consecutive newlines
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def preprocess_pages(pages: list[dict], save_path: Path | None = None) -> list[dict]:
    """Clean each page independently, preserving page boundaries and metadata.

    Optionally persists the processed page records as JSON to `save_path`.
    """
    processed: list[dict] = []
    for page in pages:
        cleaned_text = clean_page_text(page.get("text", ""))
        processed.append(
            {
                "text": cleaned_text,
                "metadata": dict(page.get("metadata", {})),
            }
        )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(processed, indent=2, ensure_ascii=False), encoding="utf-8")

    return processed

"""SQLite-backed persistent chat history store."""

import json
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from config.settings import DATA_DIR
from services.pii_masker import mask_text

DB_PATH = DATA_DIR / "chat_history.db"
_startup_cleaned_db: Path | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_connection() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            chat_type TEXT NOT NULL DEFAULT 'qa',
            parent_chat_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    existing_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(conversations)").fetchall()
    }
    if "chat_type" not in existing_cols:
        conn.execute("ALTER TABLE conversations ADD COLUMN chat_type TEXT NOT NULL DEFAULT 'qa'")
    if "parent_chat_id" not in existing_cols:
        conn.execute("ALTER TABLE conversations ADD COLUMN parent_chat_id TEXT")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        )
        """
    )
    conn.commit()
    global _startup_cleaned_db
    if _startup_cleaned_db != DB_PATH:
        _startup_cleaned_db = DB_PATH
        conn.execute(
            """
            DELETE FROM conversations
            WHERE NOT EXISTS (
                SELECT 1 FROM messages WHERE messages.conversation_id = conversations.id
            )
            """
        )
        conn.commit()
    return conn


def create_conversation(
    title: str = "New Chat",
    chat_type: str = "qa",
    parent_chat_id: str | None = None,
) -> str:
    """Create a new conversation thread and return its ID."""
    conv_id = uuid.uuid4().hex[:12]
    now = _utc_now()
    with closing(_get_connection()) as conn, conn:
        conn.execute(
            """
            INSERT INTO conversations (id, title, chat_type, parent_chat_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conv_id, title.strip() or "New Chat", chat_type, parent_chat_id, now, now),
        )
    return conv_id


def get_conversation(conversation_id: str) -> dict | None:
    """Return metadata for a single conversation, or None if not found."""
    with closing(_get_connection()) as conn:
        row = conn.execute(
            """
            SELECT id, title, chat_type, parent_chat_id, created_at, updated_at
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()
    return dict(row) if row else None


def get_next_sequential_title(base_title: str) -> str:
    """Return base_title, or 'base_title (N)' for sequential summary/comparison threads."""
    with closing(_get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT title FROM conversations
            WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = conversations.id)
              AND (title = ? OR title LIKE ?)
            """,
            (base_title, f"{base_title} (%)"),
        ).fetchall()

    existing = {row["title"] for row in rows}
    if base_title not in existing:
        return base_title

    pattern = re.compile(rf"^{re.escape(base_title)} \((\d+)\)$")
    max_num = 0
    for title in existing:
        match = pattern.match(title)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"{base_title} ({max_num + 1})"


def delete_empty_conversations() -> int:
    """Delete any conversations that have zero messages."""
    with closing(_get_connection()) as conn, conn:
        cur = conn.execute(
            """
            DELETE FROM conversations
            WHERE NOT EXISTS (
                SELECT 1 FROM messages WHERE messages.conversation_id = conversations.id
            )
            """
        )
        return cur.rowcount


def list_conversations(chat_type: str | None = None) -> list[dict]:
    """Return non-empty conversations ordered by most recently updated."""
    with closing(_get_connection()) as conn:
        if chat_type:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.chat_type, c.parent_chat_id, c.created_at, c.updated_at
                FROM conversations c
                WHERE c.chat_type = ?
                  AND EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)
                ORDER BY c.updated_at DESC, c.rowid DESC
                """,
                (chat_type,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.chat_type, c.parent_chat_id, c.created_at, c.updated_at
                FROM conversations c
                WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)
                ORDER BY c.updated_at DESC, c.rowid DESC
                """
            ).fetchall()
    return [dict(row) for row in rows]


def get_messages(conversation_id: str, limit: int | None = None) -> list[dict]:
    """Return messages for a conversation in chronological order."""
    with closing(_get_connection()) as conn:
        if limit is not None and limit > 0:
            rows = conn.execute(
                """
                SELECT role, content, sources_json, created_at
                FROM (
                    SELECT id, role, content, sources_json, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (conversation_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT role, content, sources_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

    messages: list[dict] = []
    for row in rows:
        try:
            sources = json.loads(row["sources_json"]) if row["sources_json"] else []
        except json.JSONDecodeError:
            sources = []
        messages.append(
            {
                "role": row["role"],
                "content": row["content"],
                "sources": sources,
                "created_at": row["created_at"],
            }
        )
    return messages


def short_doc_name(doc_name: str, max_len: int = 12) -> str:
    """Return a concise, title-cased document name without extension."""
    stem = Path(doc_name or "").stem
    cleaned = re.sub(r"[_-]+", " ", stem)
    words = " ".join(cleaned.split()).title().split()
    if not words:
        return "Doc"

    selected: list[str] = []
    for word in words:
        candidate = " ".join([*selected, word])
        if len(candidate) <= max_len:
            selected.append(word)
        else:
            break
    return " ".join(selected) if selected else words[0][:max_len]


def format_doc_prefix(doc_names: list[str], comparison: bool = False) -> str:
    """Format 0, 1, 2, or 3+ document names into a compact sidebar title prefix."""
    if not doc_names:
        return ""
    if len(doc_names) == 1:
        return short_doc_name(doc_names[0])
    if len(doc_names) == 2:
        left = short_doc_name(doc_names[0], 10)
        right = short_doc_name(doc_names[1], 10)
        return f"{left} vs {right}" if comparison else f"{left}, {right}"
    return f"{len(doc_names)} Docs"


def generate_short_title(prompt: str, max_words: int = 5, max_chars: int = 32) -> str:
    """Derive a concise title from the first user prompt without exposing IDs."""
    cleaned = re.sub(r"[^\w\s-]", " ", prompt or "")
    words = cleaned.split()
    if not words:
        return "New Chat"

    selected: list[str] = []
    for word in words[:max_words]:
        candidate = " ".join([*selected, word])
        if len(candidate) <= max_chars:
            selected.append(word)
        else:
            break

    if not selected:
        return words[0][:max_chars]
    return " ".join(selected)


def append_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: list[dict] | None = None,
) -> None:
    """Persist a PII-masked message to a conversation and update its timestamp."""
    now = _utc_now()
    redacted_content, _ = mask_text(content)
    serialized_sources = json.dumps(sources or [], ensure_ascii=False)

    with closing(_get_connection()) as conn, conn:
        conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (conversation_id, role, redacted_content, serialized_sources, now),
        )
        if role == "user":
            row = conn.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if row and (not row["title"] or row["title"] == "New Chat"):
                short_title = generate_short_title(redacted_content)
                conn.execute(
                    "UPDATE conversations SET title = ? WHERE id = ?",
                    (short_title, conversation_id),
                )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )


def rename_conversation(conversation_id: str, title: str) -> None:
    """Rename an existing conversation thread."""
    cleaned = title.strip()
    if not cleaned:
        return
    with closing(_get_connection()) as conn, conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (cleaned, _utc_now(), conversation_id),
        )


def delete_conversation(conversation_id: str) -> None:
    """Delete a conversation and all of its messages."""
    with closing(_get_connection()) as conn, conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def branch_conversation_with_summary(
    source_chat_id: str,
    summary_text: str,
    title: str | None = None,
) -> str:
    """Create a child conversation linked via parent_chat_id seeded with a summary."""
    source = get_conversation(source_chat_id)
    source_title = source["title"] if source else "Chat"
    source_type = source["chat_type"] if source else "qa"
    branch_title = (title or f"{source_title} (Branch)")[:48]

    new_id = create_conversation(
        title=branch_title,
        chat_type=source_type,
        parent_chat_id=source_chat_id,
    )
    handoff = f"**Branched Context Summary:**\n\n{summary_text.strip()}"
    append_message(new_id, "assistant", handoff)
    return new_id

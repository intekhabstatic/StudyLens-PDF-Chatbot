"""SQLite storage for local PDF conversations."""
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.environ.get("STUDYLENS_DB_PATH", str(Path(__file__).resolve().parent / "data" / "studylens.sqlite3")))


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def initialize():
    with connect() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL, data BLOB NOT NULL,
                pages INTEGER NOT NULL, chunks INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
                title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS message_conversation ON messages(conversation_id, id);
            CREATE TABLE IF NOT EXISTS conversation_owners (
                conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
                owner TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS conversation_owner ON conversation_owners(owner);
        """)


def assign_owner(chat_id, owner):
    with connect() as db:
        db.execute("INSERT INTO conversation_owners VALUES (?, ?)", (chat_id, owner))


def owns_conversation(chat_id, owner):
    with connect() as db:
        return bool(db.execute(
            "SELECT 1 FROM conversation_owners WHERE conversation_id = ? AND owner = ?",
            (chat_id, owner)).fetchone())


def owns_document(doc_id, owner):
    with connect() as db:
        return bool(db.execute("""
            SELECT 1 FROM conversations c JOIN conversation_owners o ON o.conversation_id = c.id
            WHERE c.document_id = ? AND o.owner = ?
        """, (doc_id, owner)).fetchone())


def save_document(digest, name, data, pages, chunks):
    with connect() as db:
        row = db.execute("SELECT id FROM documents WHERE digest = ?", (digest,)).fetchone()
        if row:
            return row["id"]
        doc_id = uuid.uuid4().hex
        db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                   (doc_id, digest, name, data, pages, chunks))
        return doc_id


def find_document(digest):
    with connect() as db:
        row = db.execute("SELECT id FROM documents WHERE digest = ?", (digest,)).fetchone()
        return row["id"] if row else None


def document(doc_id, include_data=False):
    fields = "id, name, pages, chunks" + (", data" if include_data else "")
    with connect() as db:
        row = db.execute(f"SELECT {fields} FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None


def create_conversation(doc_id):
    chat_id, now = uuid.uuid4().hex, timestamp()
    with connect() as db:
        db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                   (chat_id, doc_id, "New conversation", now, now))
    return conversation(chat_id)


def list_conversations():
    with connect() as db:
        rows = db.execute("""
            SELECT c.id, c.document_id, c.title, c.created_at, c.updated_at,
                   d.name, d.pages, d.chunks
            FROM conversations c JOIN documents d ON d.id = c.document_id
            ORDER BY c.updated_at DESC
        """).fetchall()
        return [dict(r) for r in rows]


def conversation(chat_id):
    with connect() as db:
        row = db.execute("""
            SELECT c.id, c.document_id, c.title, c.created_at, c.updated_at,
                   d.name, d.pages, d.chunks
            FROM conversations c JOIN documents d ON d.id = c.document_id
            WHERE c.id = ?
        """, (chat_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        rows = db.execute("""
            SELECT role, content, sources, created_at FROM messages
            WHERE conversation_id = ? ORDER BY id
        """, (chat_id,)).fetchall()
        result["messages"] = [
            {**dict(r), "sources": json.loads(r["sources"])} for r in rows
        ]
        return result


def save_exchange(chat_id, question, answer, sources):
    now = timestamp()
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM conversations WHERE id = ?", (chat_id,)).fetchone():
            return False
        db.executemany("""
            INSERT INTO messages (conversation_id, role, content, sources, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, [(chat_id, "user", question, "[]", now),
              (chat_id, "assistant", answer, json.dumps(sources, ensure_ascii=False), now)])
        title = " ".join(question.split())[:60]
        db.execute("""
            UPDATE conversations SET updated_at = ?,
            title = CASE WHEN title = 'New conversation' THEN ? ELSE title END
            WHERE id = ?
        """, (now, title, chat_id))
        return True


def delete_conversation(chat_id):
    with connect() as db:
        row = db.execute("SELECT document_id FROM conversations WHERE id = ?", (chat_id,)).fetchone()
        if not row:
            return False
        doc_id = row["document_id"]
        db.execute("DELETE FROM conversations WHERE id = ?", (chat_id,))
        db.execute("""
            DELETE FROM documents WHERE id = ?
            AND NOT EXISTS (SELECT 1 FROM conversations WHERE document_id = ?)
        """, (doc_id, doc_id))
        return True

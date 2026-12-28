"""Files from the customer: images, PDFs and text files.

    reply = agent.chat("Here's the damage", files=[File.from_path("photo.jpg")])

Each provider says which kinds it can read (Provider.reads, e.g. {"image", "pdf"} for Claude). An
agent whose provider reads a kind gets the file itself. Otherwise it gets the file as text:
  - text files: their content
  - PDFs: their text, taken out by code (no model needed)
  - images and scanned PDFs: a description from the agent's file_reader, a model set in its
    agent.py (AgentConfig(file_reader=AgentConfig(...))); without one, the agent is told it got a
    file it can't open, so it can ask the customer what it shows.
A text version is made once per file and kept for every agent.

Files are kept in data/files.db, encrypted with AGENT_DATA_KEY like everything else, never in
the chat history: the history only holds a small reference ({"type": "file", "file_id": ...}).
Card numbers can't be masked inside an image or PDF; their text versions are masked.
delete_conversation, purge and rewrite are used by plugaroo data.
"""

from __future__ import annotations

import base64
import io
import logging
import mimetypes
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_hex

from . import privacy
from .db import connect, data_dir

log = logging.getLogger(__name__)
DB_PATH: Path | None = None  # None: data_dir() / "files.db", looked up on each use


def db_path() -> Path:
    return DB_PATH or data_dir() / "files.db"

KINDS = {  # media type: kind
    "image/png": "image", "image/jpeg": "image", "image/gif": "image", "image/webp": "image",
    "application/pdf": "pdf",
    "text/plain": "text", "text/csv": "text", "text/markdown": "text", "application/json": "text",
}
MAX_BYTES = {"image": 5_000_000, "pdf": 30_000_000, "text": 2_000_000}  # what model APIs accept
MAX_TEXT = 50_000  # characters of a file's text version given to an agent


@dataclass(frozen=True)
class File:
    """A file to send with a message."""

    name: str
    media_type: str
    data: bytes

    @classmethod
    def from_path(cls, path: str | Path) -> File:
        path = Path(path)
        media_type = mimetypes.guess_type(path.name)[0] or ""
        if path.suffix.lower() == ".md":
            media_type = "text/markdown"
        return cls(path.name, media_type, path.read_bytes())

    @property
    def kind(self) -> str:
        return KINDS.get(self.media_type, "")

    def check(self) -> None:
        if not self.kind:
            supported = ", ".join(sorted({m.split("/")[1] for m in KINDS}))
            raise ValueError(f"Can't send {self.name}: {self.media_type or 'unknown type'} isn't supported ({supported})")
        if len(self.data) > MAX_BYTES[self.kind]:
            raise ValueError(f"{self.name} is too big: {len(self.data) // 1_000_000} MB, "
                             f"at most {MAX_BYTES[self.kind] // 1_000_000} MB for a {self.kind}")


# --- Storage -------------------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    db = connect(db_path())
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE IF NOT EXISTS files (id TEXT PRIMARY KEY, conversation_id TEXT, name TEXT, media_type TEXT, "
        "kind TEXT, size INTEGER, data TEXT, text TEXT, created_at TEXT)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS files_conversation ON files (conversation_id)")
    return db


def save(conversation_id: str, file: File) -> dict:
    """Keep the file; returns the reference saved in the chat history."""
    file.check()
    id = "file_" + token_hex(8)
    text = None
    if file.kind == "text":  # its text version is itself
        text = file.data.decode("utf-8", errors="replace")[:MAX_TEXT]
    with closing(_connect()) as db, db:
        db.execute("INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (id, conversation_id, file.name, file.media_type, file.kind, len(file.data),
                    privacy.seal(base64.b64encode(file.data).decode()), privacy.protect(text),
                    datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return reference(id, file)


def reference(id: str, file: File) -> dict:
    return {"type": "file", "file_id": id, "name": file.name, "media_type": file.media_type, "kind": file.kind}


def load(file_id: str) -> bytes:
    with closing(_connect()) as db:
        row = db.execute("SELECT data FROM files WHERE id = ?", (file_id,)).fetchone()
    if row is None:
        raise LookupError(f"File {file_id} is no longer kept (deleted or purged)")
    return base64.b64decode(privacy.unseal(row["data"]))


def saved_text(file_id: str) -> str | None:
    with closing(_connect()) as db:
        row = db.execute("SELECT text FROM files WHERE id = ?", (file_id,)).fetchone()
    return privacy.unseal(row["text"]) if row else None


def keep_text(file_id: str, text: str) -> None:
    with closing(_connect()) as db, db:
        db.execute("UPDATE files SET text = ? WHERE id = ?", (privacy.protect(text[:MAX_TEXT]), file_id))


# --- Text versions -------------------------------------------------------------------------------

_making = threading.Lock()  # one text version made at a time, so two agents don't both make one


def as_text(ref: dict, describe) -> str | None:
    """The file's text version, made once and kept: its own text, a PDF's text, or `describe(ref,
    data)` (a model's description; None if the agent has no file reader). None if there's none."""
    with _making:
        text = saved_text(ref["file_id"])
        if text:
            return text
        data = load(ref["file_id"])
        if ref["kind"] == "pdf":
            text = _pdf_text(data)
        if not text and describe:
            text = describe(ref, data)
        if text:
            keep_text(ref["file_id"], text)
        return text


def _pdf_text(data: bytes) -> str | None:
    try:
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
    except Exception as e:  # a broken or encrypted PDF: a file reader may still manage
        log.warning("Could not read the text of a PDF: %s", e)
        return None
    text = "\n\n".join(f"[Page {i}]\n{t.strip()}" for i, t in enumerate(pages, 1) if t.strip())
    return text if len(text) > 20 * len(pages) else None  # almost nothing: a scan, needs a model


def describe_prompt(ref: dict) -> str:
    return (f"A customer sent this {ref['kind']} ({ref['name']}) to a support chat. Write down everything "
            "in it that support could need: all text, numbers and codes exactly as written, what it shows, "
            "and any damage or problem visible. Plain text, no commentary.")


# --- For plugaroo data --------------------------------------------------------------------------

def delete_conversation(conversation_id: str) -> int:
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM files WHERE conversation_id = ?", (conversation_id,)).rowcount


def purge(before: datetime) -> int:
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM files WHERE created_at < ?",
                          (before.astimezone(timezone.utc).isoformat(timespec="seconds"),)).rowcount


def rewrite() -> int:
    with closing(_connect()) as db, db:
        rows = db.execute("SELECT id, data, text FROM files").fetchall()
        for row in rows:
            db.execute("UPDATE files SET data = ?, text = ? WHERE id = ?",
                       (privacy.seal(privacy.unseal(row["data"])), privacy.protect(privacy.unseal(row["text"])), row["id"]))
        return len(rows)

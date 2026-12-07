"""Local storage: one SQLite file, no server.

- `meta`:       key/value pairs, including the imported experience file itself (as JSON);
- `chunks`:     searchable pieces of the experience, each with its embedding (float32 blob);
- `chunks_fts`: SQLite FTS5 full-text index over the chunks (porter stemming, BM25 ranking).

One person's work history is a few thousand chunks at most, so chunks and embeddings are
loaded into memory and compared exactly (no approximate vector index needed).
"""

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import numpy as np

from resumefit.experience.models import ExperienceFile

STORE_VERSION = "1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    project_id   TEXT,
    pr_ids       TEXT NOT NULL DEFAULT '[]',
    chunk_type   TEXT NOT NULL,
    title        TEXT NOT NULL,
    content      TEXT NOT NULL,
    skills       TEXT NOT NULL DEFAULT '[]',
    categories   TEXT NOT NULL DEFAULT '[]',
    content_hash TEXT NOT NULL,
    embedding    BLOB,
    embed_model  TEXT,
    embedded_at  TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    content,
    tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS resumes (
    id               TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    category         TEXT NOT NULL,
    role             TEXT NOT NULL,
    company          TEXT,
    seniority        TEXT,
    jd_fingerprint   TEXT NOT NULL,
    jd_source        TEXT NOT NULL,
    jd_text          TEXT NOT NULL,
    profile          TEXT NOT NULL,
    base_resume_hash TEXT NOT NULL,
    experience_hash  TEXT NOT NULL,
    pdf_path         TEXT NOT NULL,
    edits            TEXT NOT NULL DEFAULT '[]',
    resume_text      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS resumes_category ON resumes (category);
"""


class ChunkType(StrEnum):
    overview = "overview"
    problem = "problem"
    contributions = "contributions"
    implementation = "implementation"
    decision = "decision"
    challenge = "challenge"
    outcomes = "outcomes"
    skills = "skills"
    pull_request = "pull_request"


@dataclass
class Chunk:
    id: str
    chunk_type: str
    title: str
    content: str
    content_hash: str
    project_id: str | None = None
    pr_ids: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)


@dataclass
class EmbeddingStatus:
    total: int
    embedded: int

    @property
    def pending(self) -> int:
        return self.total - self.embedded


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        if self.get_meta("store_version") is None:
            self.set_meta("store_version", STORE_VERSION)
            self.conn.commit()
        self._experience: ExperienceFile | None = None
        self._chunks: dict[str, Chunk] | None = None
        self._vectors: dict[str, tuple[list[str], np.ndarray]] = {}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------- meta ----------

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # ---------- experience ----------

    def save_experience(self, data: ExperienceFile, source: str) -> None:
        """Store the validated experience file. Caller commits."""
        self.set_meta("experience", data.model_dump_json())
        self.set_meta("experience_source", source)
        self.set_meta("imported_at", datetime.now(UTC).isoformat())
        self._experience = data

    def experience_hash(self) -> str | None:
        """Changes whenever a different experience file is imported."""
        raw = self.get_meta("experience")
        return hashlib.sha256(raw.encode()).hexdigest()[:16] if raw is not None else None

    def experience(self) -> ExperienceFile | None:
        if self._experience is None:
            raw = self.get_meta("experience")
            if raw is not None:
                self._experience = ExperienceFile.model_validate_json(raw)
        return self._experience

    def require_experience(self) -> ExperienceFile:
        data = self.experience()
        if data is None:
            raise LookupError("No experience imported yet. Run `resumefit import <file>` first.")
        return data

    # ---------- chunks ----------

    def chunks(self) -> dict[str, Chunk]:
        """All chunks by id (cached until the next sync)."""
        if self._chunks is None:
            rows = self.conn.execute(
                "SELECT id, project_id, pr_ids, chunk_type, title, content, skills, categories, "
                "content_hash FROM chunks ORDER BY id"
            )
            self._chunks = {
                row["id"]: Chunk(
                    id=row["id"],
                    project_id=row["project_id"],
                    pr_ids=json.loads(row["pr_ids"]),
                    chunk_type=row["chunk_type"],
                    title=row["title"],
                    content=row["content"],
                    skills=json.loads(row["skills"]),
                    categories=json.loads(row["categories"]),
                    content_hash=row["content_hash"],
                )
                for row in rows
            }
        return self._chunks

    def sync_chunks(self, chunks: list[Chunk]) -> None:
        """Make the chunks table match `chunks`. Caller commits.

        Chunks whose text is unchanged keep their embedding; new or edited chunks lose it, so
        the embedding step picks them up. The full-text index is rebuilt (it is cheap).
        """
        wanted = {c.id: c for c in chunks}
        existing = {
            row["id"]: row["content_hash"]
            for row in self.conn.execute("SELECT id, content_hash FROM chunks")
        }
        removed = [(cid,) for cid in existing if cid not in wanted]
        self.conn.executemany("DELETE FROM chunks WHERE id = ?", removed)

        for c in chunks:
            fields = (
                c.project_id,
                json.dumps(c.pr_ids),
                c.chunk_type,
                c.title,
                c.content,
                json.dumps(c.skills),
                json.dumps(c.categories),
                c.content_hash,
            )
            if c.id not in existing:
                self.conn.execute(
                    "INSERT INTO chunks (project_id, pr_ids, chunk_type, title, content, skills, "
                    "categories, content_hash, id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (*fields, c.id),
                )
                continue
            reset = (
                ", embedding = NULL, embed_model = NULL, embedded_at = NULL"
                if existing[c.id] != c.content_hash
                else ""
            )
            self.conn.execute(
                "UPDATE chunks SET project_id = ?, pr_ids = ?, chunk_type = ?, title = ?, "
                f"content = ?, skills = ?, categories = ?, content_hash = ?{reset} WHERE id = ?",
                (*fields, c.id),
            )

        self.conn.execute("DELETE FROM chunks_fts")
        self.conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, title, content) VALUES (?, ?, ?)",
            [(c.id, c.title, c.content) for c in chunks],
        )
        self._chunks = None
        self._vectors.clear()

    def keyword_search(self, fts_query: str, limit: int | None = None) -> list[tuple[str, float]]:
        """(chunk id, score) for an FTS5 query, best first. Score is -BM25 (higher is better)."""
        sql = (
            "SELECT chunk_id, bm25(chunks_fts) AS rank FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY rank, chunk_id"
        )
        params: tuple = (fts_query,)
        if limit is not None:
            sql += " LIMIT ?"
            params += (limit,)
        return [(row["chunk_id"], -float(row["rank"])) for row in self.conn.execute(sql, params)]

    # ---------- embeddings ----------

    def embedding_status(self, model: str) -> EmbeddingStatus:
        total = self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        embedded = self.conn.execute(
            "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL AND embed_model = ?", (model,)
        ).fetchone()[0]
        return EmbeddingStatus(total=total, embedded=embedded)

    def pending_embeddings(self, model: str, limit: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, title, content, content_hash FROM chunks "
            "WHERE embedding IS NULL OR embed_model IS NOT ? ORDER BY id LIMIT ?",
            (model, limit),
        ).fetchall()

    def save_embedding(self, chunk_id: str, content_hash: str, vector, model: str) -> None:
        """Store an embedding, only if the chunk text hasn't changed since it was read."""
        blob = np.asarray(vector, dtype=np.float32).tobytes()
        self.conn.execute(
            "UPDATE chunks SET embedding = ?, embed_model = ?, embedded_at = ? "
            "WHERE id = ? AND content_hash = ?",
            (blob, model, datetime.now(UTC).isoformat(), chunk_id, content_hash),
        )
        self._vectors.pop(model, None)

    def vectors(self, model: str) -> tuple[list[str], np.ndarray]:
        """Chunk ids and their L2-normalised embeddings for one model (cached)."""
        if model not in self._vectors:
            rows = self.conn.execute(
                "SELECT id, embedding FROM chunks "
                "WHERE embedding IS NOT NULL AND embed_model = ? ORDER BY id",
                (model,),
            ).fetchall()
            ids = [row["id"] for row in rows]
            if rows:
                matrix = np.vstack(
                    [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
                )
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                matrix = matrix / np.where(norms == 0, 1, norms)
            else:
                matrix = np.zeros((0, 0), dtype=np.float32)
            self._vectors[model] = (ids, matrix)
        return self._vectors[model]

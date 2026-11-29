from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import numpy as np

from literature_mcp.application.ports import IndexRepository
from literature_mcp.domain.models import Chunk, PendingBook
from literature_mcp.application.settings import Settings
from literature_mcp.infrastructure.embeddings import normalize_vector


class SQLiteIndexSession:
    def __init__(self, db: sqlite3.Connection, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self._initialize()

    def _initialize(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                path TEXT PRIMARY KEY,
                file_hash TEXT NOT NULL,
                title TEXT NOT NULL,
                author TEXT,
                file_type TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                location TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                vector BLOB NOT NULL,
                UNIQUE(path, file_hash, chunk_index)
            );
            CREATE INDEX IF NOT EXISTS ix_chunks_path_hash ON chunks(path, file_hash);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED, title, author, path UNINDEXED, location UNINDEXED, text
            );
            """
        )
        stored = self.db.execute(
            "SELECT value FROM metadata WHERE key='embedding_identity'"
        ).fetchone()
        stored_identity = stored["value"] if stored else None
        legacy_local_identity = (
            self.settings.embedding_provider == "local"
            and stored_identity is not None
            and stored_identity.startswith("local|")
            and stored_identity.split("|")[-1] == self.settings.embedding_model
        )
        if (
            stored_identity
            and stored_identity != self.settings.embedding_identity
            and not legacy_local_identity
        ):
            raise RuntimeError(
                f"Index uses {stored_identity}; configured embeddings are "
                f"{self.settings.embedding_identity}. A different provider or model "
                "needs a separate index."
            )
        self.db.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES('embedding_identity', ?)",
            (self.settings.embedding_identity,),
        )
        self.db.commit()

    def document_hash(self, path: str) -> str | None:
        row = self.db.execute("SELECT file_hash FROM documents WHERE path=?", (path,)).fetchone()
        return row["file_hash"] if row else None

    def document_hashes(self) -> dict[str, str]:
        return {
            row["file_hash"]: row["path"]
            for row in self.db.execute("SELECT file_hash,path FROM documents")
        }

    def missing_chunk_indexes(self, path: str, digest: str, count: int) -> set[int]:
        existing = {
            row["chunk_index"]
            for row in self.db.execute(
                "SELECT chunk_index FROM chunks WHERE path=? AND file_hash=? AND vector IS NOT NULL",
                (path, digest),
            )
        }
        return set(range(count)) - existing

    def save_chunk(
        self,
        path: str,
        digest: str,
        chunk: Chunk,
        vector: list[float],
        title: str,
        author: str | None,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO chunks(path,file_hash,chunk_index,location,text,token_count,vector)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(path,file_hash,chunk_index) DO UPDATE SET
                location=excluded.location, text=excluded.text,
                token_count=excluded.token_count, vector=excluded.vector
            """,
            (
                path,
                digest,
                chunk.index,
                chunk.location,
                chunk.text,
                chunk.tokens,
                normalize_vector(vector),
            ),
        )
        row = self.db.execute(
            "SELECT id FROM chunks WHERE path=? AND file_hash=? AND chunk_index=?",
            (path, digest, chunk.index),
        ).fetchone()
        self.db.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (str(row["id"]),))
        self.db.execute(
            "INSERT INTO chunks_fts(chunk_id,title,author,path,location,text) VALUES(?,?,?,?,?,?)",
            (str(row["id"]), title, author or "", path, chunk.location, chunk.text),
        )

    def activate_document(self, book: PendingBook, file_type: str) -> None:
        self.db.execute(
            """
            INSERT INTO documents(path,file_hash,title,author,file_type,indexed_at)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET
                file_hash=excluded.file_hash, title=excluded.title,
                author=excluded.author, file_type=excluded.file_type,
                indexed_at=excluded.indexed_at
            """,
            (
                book.path,
                book.digest,
                book.title,
                book.author,
                file_type,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        old_rows = self.db.execute(
            "SELECT id FROM chunks WHERE path=? AND file_hash<>?",
            (book.path, book.digest),
        ).fetchall()
        for row in old_rows:
            self.db.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (str(row["id"]),))
        self.db.execute(
            "DELETE FROM chunks WHERE path=? AND file_hash<>?",
            (book.path, book.digest),
        )

    def indexed_books(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            """
            SELECT d.path,d.title,d.author,d.file_type,d.indexed_at,
                   COUNT(c.id) AS chunks
            FROM documents d
            LEFT JOIN chunks c ON c.path=d.path AND c.file_hash=d.file_hash
            GROUP BY d.path ORDER BY d.path
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def remove_document(self, path: str) -> None:
        self.db.execute(
            """
            DELETE FROM chunks_fts
            WHERE chunk_id IN (
                SELECT CAST(id AS TEXT) FROM chunks WHERE path=?
            )
            """,
            (path,),
        )
        self.db.execute("DELETE FROM chunks WHERE path=?", (path,))
        self.db.execute("DELETE FROM documents WHERE path=?", (path,))

    def document_count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def vector_search(
        self, query_vector: list[float], top_n: int, book: str | None = None
    ) -> list[tuple[int, float]]:
        import heapq

        query_array = np.frombuffer(normalize_vector(query_vector), dtype=np.float32)
        heap: list[tuple[float, int]] = []
        sql = """
            SELECT c.id,c.vector FROM chunks c
            JOIN documents d ON d.path=c.path AND d.file_hash=c.file_hash
            WHERE c.vector IS NOT NULL
        """
        parameters: tuple[str, ...] = ()
        if book:
            sql += " AND d.path=?"
            parameters = (book,)
        cursor = self.db.execute(sql, parameters)
        while True:
            rows = cursor.fetchmany(self.settings.search_batch_size)
            if not rows:
                break
            ids = [row["id"] for row in rows]
            matrix = np.vstack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
            if matrix.shape[1] != query_array.shape[0]:
                continue
            scores = matrix @ query_array
            keep = min(top_n, len(rows))
            indices = np.argpartition(scores, -keep)[-keep:]
            for index in indices:
                item = (float(scores[index]), ids[int(index)])
                if len(heap) < top_n:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        heap.sort(reverse=True)
        return [(chunk_id, score) for score, chunk_id in heap]

    def full_text_search(self, query: str, book: str | None, limit: int) -> list[int]:
        try:
            if book:
                rows = self.db.execute(
                    """
                    SELECT f.chunk_id FROM chunks_fts f
                    JOIN documents d ON d.path=f.path
                    JOIN chunks c ON c.id=CAST(f.chunk_id AS INTEGER)
                    WHERE chunks_fts MATCH ? AND d.file_hash=c.file_hash AND d.path=?
                    ORDER BY bm25(chunks_fts) LIMIT ?
                    """,
                    (query, book, limit),
                ).fetchall()
            else:
                rows = self.db.execute(
                    """
                    SELECT f.chunk_id FROM chunks_fts f
                    JOIN documents d ON d.path=f.path
                    JOIN chunks c ON c.id=CAST(f.chunk_id AS INTEGER)
                    WHERE chunks_fts MATCH ? AND d.file_hash=c.file_hash
                    ORDER BY bm25(chunks_fts) LIMIT ?
                    """,
                    (query, limit),
                ).fetchall()
            return [int(row["chunk_id"]) for row in rows]
        except sqlite3.OperationalError:
            return []

    def search_chunks(self, chunk_ids: set[int]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.db.execute(
            f"""
            SELECT c.id,c.path,c.location,c.text,c.token_count,d.title,d.author
            FROM chunks c JOIN documents d ON d.path=c.path AND d.file_hash=c.file_hash
            WHERE c.id IN ({placeholders})
            """,
            tuple(chunk_ids),
        ).fetchall()
        return [dict(row) for row in rows]

    def commit(self) -> None:
        self.db.commit()

    def rollback(self) -> None:
        self.db.rollback()


class SQLiteIndexRepository(IndexRepository):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @contextmanager
    def open(self) -> Iterator[SQLiteIndexSession]:
        self.settings.data_directory.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.settings.database_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=30000")
        try:
            yield SQLiteIndexSession(db, self.settings)
        finally:
            db.close()

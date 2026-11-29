from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol

from literature_mcp.domain.models import Chunk, PendingBook, TextSegment


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]: ...


class BookLibrary(Protocol):
    def list_books(self) -> list[Path]: ...

    def digest(self, path: Path) -> str: ...

    def relative_path(self, path: Path) -> str: ...


class BookReader(Protocol):
    def extract(self, path: Path) -> tuple[str, str | None, list[TextSegment]]: ...


class TextChunker(Protocol):
    def split(self, segments: list[TextSegment]) -> list[Chunk]: ...


class IndexSession(Protocol):
    def document_hash(self, path: str) -> str | None: ...

    def document_hashes(self) -> dict[str, str]: ...

    def missing_chunk_indexes(self, path: str, digest: str, count: int) -> set[int]: ...

    def save_chunk(
        self,
        path: str,
        digest: str,
        chunk: Chunk,
        vector: list[float],
        title: str,
        author: str | None,
    ) -> None: ...

    def activate_document(self, book: PendingBook, file_type: str) -> None: ...

    def indexed_books(self) -> list[dict[str, Any]]: ...

    def remove_document(self, path: str) -> None: ...

    def document_count(self) -> int: ...

    def vector_search(
        self, query_vector: list[float], top_n: int, book: str | None = None
    ) -> list[tuple[int, float]]: ...

    def full_text_search(self, query: str, book: str | None, limit: int) -> list[int]: ...

    def search_chunks(self, chunk_ids: set[int]) -> list[dict[str, Any]]: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


class IndexRepository(Protocol):
    def open(self) -> AbstractContextManager[IndexSession]: ...

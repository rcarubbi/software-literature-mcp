from __future__ import annotations

import math
from pathlib import Path, PurePosixPath
from typing import Any

from literature_mcp.application.ports import (
    BookLibrary,
    BookReader,
    EmbeddingProvider,
    IndexRepository,
    IndexSession,
    TextChunker,
)
from literature_mcp.domain.models import PendingBook
from literature_mcp.application.settings import Settings


class IndexBooks:
    def __init__(
        self,
        settings: Settings,
        repository: IndexRepository,
        library: BookLibrary,
        reader: BookReader,
        chunker: TextChunker,
        embeddings: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.library = library
        self.reader = reader
        self.chunker = chunker
        self.embeddings = embeddings

    def execute(
        self,
        action: str = "estimate",
        book: str | None = None,
        confirm_cost: bool = False,
        max_cost_usd: float | None = None,
        confirm_remove: bool = False,
    ) -> dict[str, Any]:
        if action not in {"estimate", "execute", "status", "remove"}:
            raise ValueError("action must be estimate, execute, status, or remove")
        with self.repository.open() as index:
            if action == "remove":
                if not book:
                    raise ValueError("book is required for action='remove'")
                indexed = next(
                    (item for item in index.indexed_books() if item["path"] == book),
                    None,
                )
                if indexed is None:
                    return {
                        "action": "remove",
                        "book": book,
                        "removed": False,
                        "message": "Book is not present in the index.",
                    }
                if not confirm_remove:
                    return {
                        "action": "remove",
                        "book": indexed,
                        "removed": False,
                        "message": (
                            "Preview only. To remove this book from the index, call "
                            "index_books(action='remove', book=<exact path>, "
                            "confirm_remove=true). The source file will not be deleted."
                        ),
                    }
                index.remove_document(book)
                index.commit()
                return {
                    "action": "remove",
                    "book": indexed,
                    "removed": True,
                    "message": "Book removed from the index. The source file was not deleted.",
                }
            if action == "status":
                books = index.indexed_books()
                missing_sources = []
                for item in books:
                    relative_path = PurePosixPath(item["path"].replace("\\", "/"))
                    source_path = self.settings.books_directory.joinpath(
                        *relative_path.parts
                    )
                    if (
                        relative_path.is_absolute()
                        or ".." in relative_path.parts
                        or not source_path.is_file()
                    ):
                        missing_sources.append(item["path"])
                return {
                    "provider": self.settings.embedding_provider,
                    "model": self.settings.embedding_model,
                    "index_path": str(self.settings.database_path),
                    "books_indexed": len(books),
                    "chunks_indexed": sum(book["chunks"] for book in books),
                    "books_missing_source": len(missing_sources),
                    "missing_source_books": missing_sources,
                    "books": books,
                }

            estimate = self._estimate(index, book)
            if action == "estimate":
                estimate.pop("_pending")
                return estimate
            if not confirm_cost or max_cost_usd is None:
                estimate.pop("_pending")
                estimate["execution"] = (
                    "Not started. Review this estimate, then call index_books(action='execute', "
                    "confirm_cost=true, max_cost_usd=<approved ceiling>)."
                )
                return estimate
            if max_cost_usd < 0 or not math.isfinite(max_cost_usd):
                raise ValueError("max_cost_usd must be a finite, non-negative number")
            if estimate["estimated_cost_usd"] > max_cost_usd:
                estimate.pop("_pending")
                estimate["execution"] = (
                    f"Not started: estimate exceeds approved ceiling of ${max_cost_usd:.6f}."
                )
                return estimate

            results = []
            failures = list(estimate["extraction_failures"])
            pending = estimate.pop("_pending")
            for book_info in pending:
                try:
                    if book_info.new_indexes:
                        results.append(self._index_book(book_info, index))
                    else:
                        index.activate_document(
                            book_info,
                            Path(book_info.path).suffix.lower().lstrip("."),
                        )
                        index.commit()
                        results.append(
                            {
                                "book": book_info.path,
                                "chunks": len(book_info.chunks),
                                "status": "activated",
                            }
                        )
                except Exception as error:
                    index.rollback()
                    failures.append(
                        {"path": book_info.path, "error": str(error)[:500]}
                    )
                    break
            return {
                **{key: value for key, value in estimate.items() if key != "_pending"},
                "results": results,
                "failures": failures,
                "completed": len(results),
            }

    def _estimate(self, index: IndexSession, selected_book: str | None) -> dict[str, Any]:
        books = self.library.list_books()
        if selected_book:
            books = [
                path for path in books
                if self.library.relative_path(path) == selected_book
            ]
            if not books:
                raise ValueError(
                    f"Book not found under {self.settings.books_directory}: {selected_book}"
                )

        pending: list[PendingBook] = []
        skipped: list[str] = []
        duplicates: list[dict[str, str]] = []
        failures: list[dict[str, str]] = []
        total_tokens = 0
        total_new_chunks = 0
        seen_hashes = index.document_hashes()

        for path in books:
            relative = self.library.relative_path(path)
            try:
                digest = self.library.digest(path)
                if index.document_hash(relative) == digest:
                    skipped.append(relative)
                    continue
                duplicate_of = seen_hashes.get(digest)
                if duplicate_of:
                    duplicates.append({"path": relative, "same_as": duplicate_of})
                    continue
                seen_hashes[digest] = relative
                title, author, segments = self.reader.extract(path)
                chunks = self.chunker.split(segments)
                todo = index.missing_chunk_indexes(relative, digest, len(chunks))
                token_count = sum(chunks[item].tokens for item in todo)
                pending.append(
                    PendingBook(
                        path=relative,
                        digest=digest,
                        title=title,
                        author=author,
                        chunks=chunks,
                        new_indexes=todo,
                        tokens=token_count,
                    )
                )
                if not todo:
                    skipped.append(relative)
                    continue
                total_tokens += token_count
                total_new_chunks += len(todo)
            except Exception as error:
                failures.append({"path": relative, "error": str(error)[:400]})

        return {
            "books_found": len(books),
            "books_to_index": sum(1 for item in pending if item.new_indexes),
            "books_unchanged": len(skipped),
            "duplicate_files": duplicates,
            "chunks_to_embed": total_new_chunks,
            "estimated_tokens": total_tokens,
            "estimated_cost_usd": round(
                total_tokens * self.settings.embedding_price_per_million_tokens / 1_000_000,
                6,
            ),
            "price_per_million_tokens_usd": self.settings.embedding_price_per_million_tokens,
            "price_source": self.settings.embedding_price_source,
            "model": self.settings.embedding_model,
            "embedding_base_url": self.settings.embedding_base_url,
            "extraction_failures": failures,
            "_pending": pending,
        }

    def _index_book(self, book: PendingBook, index: IndexSession) -> dict[str, Any]:
        for start in range(0, len(book.chunks), self.settings.embedding_batch_size):
            indexes = [
                item
                for item in range(
                    start,
                    min(start + self.settings.embedding_batch_size, len(book.chunks)),
                )
                if item in book.new_indexes
            ]
            if not indexes:
                continue
            vectors, _ = self.embeddings.embed(
                [book.chunks[item].text for item in indexes]
            )
            if len(vectors) != len(indexes):
                raise RuntimeError("Embedding response count did not match request.")
            for item, values in zip(indexes, vectors):
                index.save_chunk(
                    book.path,
                    book.digest,
                    book.chunks[item],
                    values,
                    book.title,
                    book.author,
                )
            index.commit()

        index.activate_document(
            book,
            Path(book.path).suffix.lower().lstrip("."),
        )
        index.commit()
        return {"book": book.path, "chunks": len(book.chunks), "status": "indexed"}

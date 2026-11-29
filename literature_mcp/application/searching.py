from __future__ import annotations

from typing import Any

from literature_mcp.application.ports import EmbeddingProvider, IndexRepository
from literature_mcp.application.settings import Settings
from literature_mcp.domain.text import lexical_query


def _is_reference_section(location: str) -> bool:
    section = location.rsplit(":", 1)[-1].strip().casefold()
    return (
        section in {"index", "glossary"}
        or section.endswith("contents")
        or section.startswith(
            ("list of figures", "lists of figures", "list of tables", "lists of tables")
        )
    )


class SearchBooks:
    def __init__(
        self,
        settings: Settings,
        repository: IndexRepository,
        embeddings: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.embeddings = embeddings

    def execute(
        self, query: str, top_k: int = 8, book: str | None = None
    ) -> dict[str, Any]:
        query = query.strip()
        if not query:
            raise ValueError("query cannot be empty")
        if len(query) > 8_000:
            raise ValueError("query cannot exceed 8,000 characters")
        if not 1 <= top_k <= self.settings.max_search_results:
            raise ValueError(
                f"top_k must be between 1 and {self.settings.max_search_results}"
            )

        with self.repository.open() as index:
            if index.document_count() == 0:
                return {
                    "results": [],
                    "message": "No books indexed. Run index_books(action='estimate') first.",
                }

            vectors, _ = self.embeddings.embed([query])
            candidate_count = max(50, top_k * 8)
            vector_hits = index.vector_search(vectors[0], candidate_count, book)
            vector_rank = {
                chunk_id: rank
                for rank, (chunk_id, _) in enumerate(vector_hits, start=1)
            }
            vector_score = {chunk_id: score for chunk_id, score in vector_hits}

            terms = lexical_query(query)
            fts_hits = (
                index.full_text_search(terms, book, candidate_count)
                if terms
                else []
            )
            fts_rank = {
                chunk_id: rank for rank, chunk_id in enumerate(fts_hits, start=1)
            }
            candidate_ids = set(vector_rank) | set(fts_rank)
            if not candidate_ids:
                return {"query": query, "results": [], "message": "No matching passages."}

            results = []
            for row in index.search_chunks(candidate_ids):
                chunk_id = row["id"]
                rank_score = (
                    0.75 / (60 + vector_rank[chunk_id])
                    if chunk_id in vector_rank
                    else 0.0
                )
                rank_score += (
                    0.25 / (60 + fts_rank[chunk_id])
                    if chunk_id in fts_rank
                    else 0.0
                )
                if _is_reference_section(row["location"]):
                    # Keep these searchable, but prefer substantive passages.
                    rank_score *= 0.25
                results.append(
                    {
                        "title": row["title"],
                        "author": row["author"],
                        "source": row["path"],
                        "location": row["location"],
                        "excerpt": row["text"],
                        "similarity": round(vector_score.get(chunk_id, 0.0), 4),
                        "lexical_rank": fts_rank.get(chunk_id),
                        "rank_score": round(rank_score, 6),
                        "token_count": row["token_count"],
                    }
                )
            results.sort(key=lambda item: item["rank_score"], reverse=True)
            return {
                "query": query,
                "model": self.settings.embedding_model,
                "results": results[:top_k],
                "citation_rule": (
                    "Cite the returned title, source path, location, and a short exact excerpt."
                ),
            }

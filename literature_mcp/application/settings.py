from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Settings:
    books_directory: Path
    data_directory: Path
    embedding_provider: str
    embedding_base_url: str
    embedding_url: str
    embedding_model: str
    embedding_api_key_header: str
    embedding_api_key_prefix: str
    embedding_extra_params: dict[str, Any]
    embedding_price_per_million_tokens: float
    embedding_price_source: str
    embedding_batch_size: int
    chunk_tokens: int = 700
    chunk_overlap_tokens: int = 80
    search_batch_size: int = 512
    max_search_results: int = 20
    max_embedding_retries: int = 5

    @property
    def database_path(self) -> Path:
        return self.data_directory / "index.sqlite3"

    @property
    def embedding_identity(self) -> str:
        if self.embedding_provider == "local":
            return f"local|{self.embedding_model}"
        return f"{self.embedding_provider}|{self.embedding_url}|{self.embedding_model}"

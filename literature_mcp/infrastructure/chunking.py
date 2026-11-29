from __future__ import annotations

from collections.abc import Iterable

import tiktoken

from literature_mcp.application.settings import Settings
from literature_mcp.domain.models import Chunk, TextSegment
from literature_mcp.domain.text import split_chunks


class TiktokenChunker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def split(self, segments: list[TextSegment]) -> list[Chunk]:
        return split_chunks(
            segments,
            self.encoder,
            self.settings.chunk_tokens,
            self.settings.chunk_overlap_tokens,
        )

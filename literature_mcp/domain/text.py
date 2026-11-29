from __future__ import annotations

import html
import re
from collections.abc import Iterable
from typing import Protocol

from literature_mcp.domain.models import Chunk, TextSegment


class TokenEncoder(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


def clean_text(value: str) -> str:
    value = value.replace("\x00", " ").replace("\u00ad", "")
    value = html.unescape(value)
    value = re.sub(r"[ \t\f\v]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def split_chunks(
    segments: Iterable[TextSegment],
    encoder: TokenEncoder,
    chunk_tokens: int = 700,
    overlap_tokens: int = 80,
) -> list[Chunk]:
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("overlap_tokens must be between zero and chunk_tokens")

    chunks: list[Chunk] = []
    for segment in segments:
        tokens = encoder.encode(segment.text)
        start = 0
        while start < len(tokens):
            end = min(start + chunk_tokens, len(tokens))
            text = encoder.decode(tokens[start:end]).strip()
            if text:
                chunks.append(
                    Chunk(
                        index=len(chunks),
                        location=segment.location,
                        text=text,
                        tokens=end - start,
                    )
                )
            if end == len(tokens):
                break
            start = end - overlap_tokens
    return chunks


def lexical_query(query: str) -> str:
    terms = re.findall(r"[\w]+", query, flags=re.UNICODE)[:20]
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)

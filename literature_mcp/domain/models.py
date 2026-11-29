from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextSegment:
    location: str
    text: str


@dataclass(frozen=True)
class Chunk:
    index: int
    location: str
    text: str
    tokens: int


@dataclass(frozen=True)
class PendingBook:
    path: str
    digest: str
    title: str
    author: str | None
    chunks: list[Chunk]
    new_indexes: set[int]
    tokens: int

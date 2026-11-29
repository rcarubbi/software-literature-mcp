from __future__ import annotations

import hashlib
from pathlib import Path

from literature_mcp.application.ports import BookLibrary
from literature_mcp.application.settings import Settings


class FilesystemBookLibrary(BookLibrary):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def list_books(self) -> list[Path]:
        directory = self.settings.books_directory
        if not directory.is_dir():
            raise RuntimeError(f"Books directory not found: {directory}")
        return sorted(
            (
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in {".pdf", ".epub"}
            ),
            key=lambda path: str(path).casefold(),
        )

    @staticmethod
    def digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def relative_path(self, path: Path) -> str:
        return path.relative_to(self.settings.books_directory).as_posix()

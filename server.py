from pathlib import Path

from literature_mcp.application.indexing import IndexBooks
from literature_mcp.application.searching import SearchBooks
from literature_mcp.infrastructure.book_reader import LocalBookReader
from literature_mcp.infrastructure.books import FilesystemBookLibrary
from literature_mcp.infrastructure.chunking import TiktokenChunker
from literature_mcp.infrastructure.configuration import load_settings
from literature_mcp.infrastructure.embeddings import create_embedding_provider
from literature_mcp.infrastructure.sqlite_index import SQLiteIndexRepository
from literature_mcp.presentation.mcp_server import create_mcp_server


def build_server():
    settings = load_settings(Path(__file__).resolve().parent)
    repository = SQLiteIndexRepository(settings)
    embeddings = create_embedding_provider(settings)
    library = FilesystemBookLibrary(settings)
    reader = LocalBookReader()
    chunker = TiktokenChunker(settings)
    indexer = IndexBooks(settings, repository, library, reader, chunker, embeddings)
    searcher = SearchBooks(settings, repository, embeddings)
    return create_mcp_server(indexer, searcher)


def main() -> None:
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()

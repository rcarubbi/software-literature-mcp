import asyncio
import io
import json
import os
import sqlite3
import sys
import tempfile
import urllib.error
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import tiktoken
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pypdf import PdfWriter

from literature_mcp.application.searching import SearchBooks
from literature_mcp.application.indexing import IndexBooks
from literature_mcp.application.settings import Settings
from literature_mcp.domain.models import Chunk, PendingBook, TextSegment
from literature_mcp.domain.text import clean_text, lexical_query, split_chunks
from literature_mcp.infrastructure.book_reader import LocalBookReader
from literature_mcp.infrastructure.configuration import default_data_dir
from literature_mcp.infrastructure.embeddings import (
    OpenAICompatibleEmbeddingProvider,
    normalize_vector,
)
from literature_mcp.infrastructure.sqlite_index import SQLiteIndexRepository
from literature_mcp.presentation.mcp_server import create_mcp_server


def make_settings(directory: Path, **overrides) -> Settings:
    values = {
        "books_directory": directory,
        "data_directory": directory,
        "embedding_provider": "local",
        "embedding_base_url": "local",
        "embedding_url": "local/embeddings",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_api_key_header": "Authorization",
        "embedding_api_key_prefix": "Bearer ",
        "embedding_extra_params": {},
        "embedding_price_per_million_tokens": 0,
        "embedding_price_source": "test",
        "embedding_batch_size": 32,
    }
    values.update(overrides)
    return Settings(**values)


class FakeSearchIndex:
    def document_count(self):
        return 1

    def vector_search(self, query_vector, top_n, book=None):
        self.query_vector = query_vector
        self.top_n = top_n
        self.book = book
        return [(1, 0.8)]

    def full_text_search(self, query, book, limit):
        self.fts_arguments = (query, book, limit)
        return [1, 2]

    def search_chunks(self, chunk_ids):
        self.candidate_ids = chunk_ids
        return [
            {
                "id": 1,
                "path": "architecture.epub",
                "location": "Chapter 1",
                "text": "Dependency inversion passage",
                "token_count": 80,
                "title": "Architecture",
                "author": "Author",
            },
            {
                "id": 2,
                "path": "patterns.epub",
                "location": "Chapter 2",
                "text": "A second passage",
                "token_count": 60,
                "title": "Patterns",
                "author": "Writer",
            },
        ]


class FakeSearchRepository:
    def __init__(self, index):
        self.index = index

    @contextmanager
    def open(self):
        yield self.index


class FakeIndexSession:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0
        self.saved_chunks = []
        self.removed_documents = []

    def indexed_books(self):
        return getattr(self, "books", [])

    def document_hashes(self):
        return {}

    def document_hash(self, path):
        return None

    def missing_chunk_indexes(self, path, digest, count):
        return set(range(count))

    def save_chunk(self, path, digest, chunk, vector, title, author):
        self.saved_chunks.append((path, digest, chunk, vector, title, author))

    def activate_document(self, book, file_type):
        self.activated = (book, file_type)

    def remove_document(self, path):
        self.removed_documents.append(path)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class FakeIndexRepository:
    def __init__(self, index):
        self.index = index

    @contextmanager
    def open(self):
        yield self.index


class FakeBookLibrary:
    def __init__(self, path):
        self.path = path

    def list_books(self):
        return [self.path]

    def digest(self, path):
        return "book-digest"

    def relative_path(self, path):
        return path.name


class FakeBookReader:
    def extract(self, path):
        return "Test book", "Author", [TextSegment("Chapter 1", "book text")]


class FakeChunker:
    def split(self, segments):
        return [
            Chunk(0, segments[0].location, "first chunk", 5),
            Chunk(1, segments[0].location, "second chunk", 4),
        ]


class FakeIndexEmbeddings:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[1.0, 0.0] for _ in texts], 0


class LiteratureTests(unittest.TestCase):
    def test_clean_text_normalizes_markup_whitespace_and_control_characters(self):
        self.assertEqual(
            clean_text("  A&nbsp;\x00soft\u00adhyphen  \n\n\n B  "),
            "A\u00a0 softhyphen\n\nB",
        )

    def test_lexical_query_limits_terms_and_quotes_each_term(self):
        query = "word " + " ".join(f"term{i}" for i in range(25))

        result = lexical_query(query)

        self.assertEqual(result.count(" OR "), 19)
        self.assertEqual(result.split(" OR ")[0], '"word"')
        self.assertEqual(result.split(" OR ")[-1], '"term18"')

    def test_chunking_rejects_invalid_sizes_and_preserves_overlap(self):
        encoder = tiktoken.get_encoding("cl100k_base")
        with self.assertRaisesRegex(ValueError, "chunk_tokens must be positive"):
            split_chunks([TextSegment("p. 1", "text")], encoder, chunk_tokens=0)
        with self.assertRaisesRegex(ValueError, "overlap_tokens"):
            split_chunks(
                [TextSegment("p. 1", "text")],
                encoder,
                chunk_tokens=4,
                overlap_tokens=4,
            )

        class CharacterEncoder:
            def encode(self, text):
                return [ord(char) for char in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

        chunks = split_chunks(
            [TextSegment("p. 1", "abcdefghijkl")],
            CharacterEncoder(),
            chunk_tokens=6,
            overlap_tokens=2,
        )

        self.assertEqual([chunk.text for chunk in chunks], ["abcdef", "efghij", "ijkl"])
        self.assertEqual([chunk.tokens for chunk in chunks], [6, 6, 4])

    def test_chunking_respects_token_limit_and_keeps_location(self):
        encoder = tiktoken.get_encoding("cl100k_base")
        source = " ".join(f"design{i}" for i in range(1700))
        chunks = split_chunks(
            [TextSegment("PDF p. 12", source)],
            encoder,
            chunk_tokens=700,
            overlap_tokens=80,
        )

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(chunk.tokens <= 700 for chunk in chunks))
        self.assertTrue(all(chunk.location == "PDF p. 12" for chunk in chunks))
        self.assertIn("design", chunks[0].text)

    def test_epub_spine_extracts_chapters_in_reading_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "META-INF").mkdir()
            (root / "OEBPS").mkdir()
            (root / "META-INF" / "container.xml").write_text(
                '<container><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>',
                encoding="utf-8",
            )
            (root / "OEBPS" / "book.opf").write_text(
                """<package xmlns="http://www.idpf.org/2007/opf"
                   xmlns:dc="http://purl.org/dc/elements/1.1/">
                   <metadata><dc:title>Test Book</dc:title><dc:creator>Author</dc:creator></metadata>
                   <manifest><item id="one" href="one.xhtml" media-type="application/xhtml+xml"/>
                   <item id="two" href="two.xhtml" media-type="application/xhtml+xml"/></manifest>
                   <spine><itemref idref="one"/><itemref idref="two"/></spine></package>""",
                encoding="utf-8",
            )
            (root / "OEBPS" / "one.xhtml").write_text(
                "<html><body><h1>First</h1><p>First chapter text.</p></body></html>",
                encoding="utf-8",
            )
            (root / "OEBPS" / "two.xhtml").write_text(
                "<html><body><h1>Second</h1><p>Second chapter text.</p></body></html>",
                encoding="utf-8",
            )
            archive = root / "book.epub"
            with zipfile.ZipFile(archive, "w") as epub:
                for file in (root / "META-INF").rglob("*"):
                    epub.write(file, file.relative_to(root).as_posix())
                for file in (root / "OEBPS").rglob("*"):
                    epub.write(file, file.relative_to(root).as_posix())

            title, author, segments = LocalBookReader().extract(archive)

            self.assertEqual(title, "Test Book")
            self.assertEqual(author, "Author")
            self.assertEqual(
                [segment.location for segment in segments],
                ["EPUB chapter: First", "EPUB chapter: Second"],
            )
            self.assertIn("First chapter text.", segments[0].text)
            self.assertIn("Second chapter text.", segments[1].text)

    def test_pdf_reader_reports_password_protected_pdf(self):
        with tempfile.TemporaryDirectory() as temp:
            pdf_path = Path(temp) / "protected.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            writer.encrypt("secret")
            with pdf_path.open("wb") as pdf_file:
                writer.write(pdf_file)

            with self.assertRaisesRegex(ValueError, "PDF is password-protected"):
                LocalBookReader().extract(pdf_path)

    @patch.dict(os.environ, {"EMBEDDING_API_KEY": "test-key"})
    @patch("literature_mcp.infrastructure.embeddings.urllib.request.urlopen")
    def test_embedding_adapter_handles_provider_headers_and_extra_params(self, urlopen):
        response = MagicMock()
        response.read.return_value = (
            b'{"data":[{"embedding":[1,0]},{"embedding":[0,1]}],'
            b'"usage":{"prompt_tokens":7}}'
        )
        urlopen.return_value.__enter__.return_value = response
        with tempfile.TemporaryDirectory() as temp:
            settings = make_settings(
                Path(temp),
                embedding_provider="openai-compatible",
                embedding_base_url="https://example.test/v1",
                embedding_url="https://example.test/custom-embeddings",
                embedding_model="provider-model",
                embedding_api_key_header="api-key",
                embedding_api_key_prefix="",
                embedding_extra_params={"dimensions": 384},
            )

            vectors, tokens = OpenAICompatibleEmbeddingProvider(settings).embed(
                ["first", "second"]
            )

        self.assertEqual(vectors, [[1, 0], [0, 1]])
        self.assertEqual(tokens, 7)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.test/custom-embeddings")
        self.assertEqual(
            {name.lower(): value for name, value in request.header_items()}["api-key"],
            "test-key",
        )
        self.assertEqual(json.loads(request.data)["dimensions"], 384)

    @patch.dict(os.environ, {"EMBEDDING_API_KEY": "test-key"})
    @patch("literature_mcp.infrastructure.embeddings.time.sleep")
    @patch("literature_mcp.infrastructure.embeddings.urllib.request.urlopen")
    def test_embedding_adapter_retries_rate_limit_after_retry_after(self, urlopen, sleep):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'{"data":[{"embedding":[1,0]}]}'
        error = urllib.error.HTTPError(
            "https://example.test/embeddings",
            429,
            "Too Many Requests",
            {"Retry-After": "0"},
            io.BytesIO(b"rate limited"),
        )
        urlopen.side_effect = [error, response]
        with tempfile.TemporaryDirectory() as temp:
            settings = make_settings(
                Path(temp),
                embedding_provider="openai-compatible",
                embedding_url="https://example.test/embeddings",
                embedding_model="provider-model",
                max_embedding_retries=3,
            )

            vectors, tokens = OpenAICompatibleEmbeddingProvider(settings).embed(["query"])

        error.close()
        self.assertEqual(vectors, [[1, 0]])
        self.assertEqual(tokens, 0)
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0.0)

    @patch.dict(os.environ, {"EMBEDDING_API_KEY": "test-key"})
    @patch("literature_mcp.infrastructure.embeddings.time.sleep")
    @patch("literature_mcp.infrastructure.embeddings.urllib.request.urlopen")
    def test_embedding_adapter_does_not_retry_permanent_http_error(self, urlopen, sleep):
        error = urllib.error.HTTPError(
            "https://example.test/embeddings",
            400,
            "Bad Request",
            {},
            io.BytesIO(b"invalid request"),
        )
        urlopen.side_effect = error
        with tempfile.TemporaryDirectory() as temp:
            settings = make_settings(
                Path(temp),
                embedding_provider="openai-compatible",
                embedding_url="https://example.test/embeddings",
                embedding_model="provider-model",
                max_embedding_retries=3,
            )

            with self.assertRaisesRegex(
                RuntimeError, r"HTTP 400\): invalid request"
            ):
                OpenAICompatibleEmbeddingProvider(settings).embed(["query"])

        error.close()
        urlopen.assert_called_once()
        sleep.assert_not_called()

    @patch.dict(os.environ, {"EMBEDDING_API_KEY": "test-key"})
    @patch("literature_mcp.infrastructure.embeddings.time.sleep")
    @patch("literature_mcp.infrastructure.embeddings.urllib.request.urlopen")
    def test_embedding_adapter_stops_after_retry_limit_for_transient_error(
        self, urlopen, sleep
    ):
        errors = [
            urllib.error.HTTPError(
                "https://example.test/embeddings",
                503,
                "Unavailable",
                {},
                io.BytesIO(b"try later"),
            )
            for _ in range(2)
        ]
        urlopen.side_effect = errors
        with tempfile.TemporaryDirectory() as temp:
            settings = make_settings(
                Path(temp),
                embedding_provider="openai-compatible",
                embedding_url="https://example.test/embeddings",
                embedding_model="provider-model",
                max_embedding_retries=2,
            )

            with self.assertRaisesRegex(RuntimeError, r"HTTP 503\): try later"):
                OpenAICompatibleEmbeddingProvider(settings).embed(["query"])

        for error in errors:
            error.close()
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_database_adapter_initializes_metadata_and_fts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository = SQLiteIndexRepository(make_settings(root))

            with repository.open() as index:
                metadata = index.db.execute(
                    "SELECT value FROM metadata WHERE key='embedding_identity'"
                ).fetchone()["value"]
                index.db.execute(
                    "INSERT INTO chunks_fts(chunk_id,title,author,path,location,text) "
                    "VALUES('1','Refactoring','Martin Fowler','book.pdf','PDF p. 5','Extract method')"
                )
                fts_count = index.db.execute(
                    "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'Refactoring'"
                ).fetchone()[0]

            self.assertEqual(metadata, "local|BAAI/bge-small-en-v1.5")
            self.assertEqual(fts_count, 1)

    def test_remove_action_deletes_index_data_but_preserves_source_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "book.pdf"
            source.write_bytes(b"source book")
            settings = make_settings(root)
            repository = SQLiteIndexRepository(settings)
            book = PendingBook(
                path="book.pdf",
                digest="book-digest",
                title="Test Book",
                author="Author",
                chunks=[Chunk(0, "Page 1", "distinctive passage", 2)],
                new_indexes={0},
                tokens=2,
            )
            with repository.open() as index:
                index.save_chunk(
                    book.path, book.digest, book.chunks[0], [3.0, 4.0],
                    book.title, book.author,
                )
                index.activate_document(book, "pdf")
                index.commit()

            indexer = IndexBooks(
                settings,
                repository,
                MagicMock(),
                MagicMock(),
                FakeChunker(),
                FakeIndexEmbeddings(),
            )
            preview = indexer.execute(action="remove", book="book.pdf")
            self.assertFalse(preview["removed"])
            with repository.open() as index:
                self.assertEqual(index.document_count(), 1)
                self.assertEqual(index.full_text_search('"distinctive"', None, 10), [1])

            removed = indexer.execute(
                action="remove", book="book.pdf", confirm_remove=True
            )
            with repository.open() as index:
                self.assertEqual(index.document_count(), 0)
                self.assertEqual(index.indexed_books(), [])
                self.assertEqual(index.full_text_search('"distinctive"', None, 10), [])

            self.assertTrue(removed["removed"])
            self.assertEqual(source.read_bytes(), b"source book")

    def test_database_adapter_migrates_legacy_local_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            database = root / "index.sqlite3"
            legacy_db = sqlite3.connect(database)
            try:
                legacy_db.execute(
                    "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                legacy_db.execute(
                    "INSERT INTO metadata VALUES (?, ?)",
                    (
                        "embedding_identity",
                        "local|https://opencode.ai/inference/openai/v1|BAAI/bge-small-en-v1.5",
                    ),
                )
                legacy_db.commit()
            finally:
                legacy_db.close()

            with SQLiteIndexRepository(make_settings(root)).open() as index:
                identity = index.db.execute(
                    "SELECT value FROM metadata WHERE key='embedding_identity'"
                ).fetchone()["value"]

            self.assertEqual(identity, "local|BAAI/bge-small-en-v1.5")

    def test_database_adapter_rejects_a_different_embedding_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with SQLiteIndexRepository(make_settings(root)).open():
                pass
            mismatched = SQLiteIndexRepository(
                make_settings(root, embedding_model="different-model")
            )

            with self.assertRaisesRegex(RuntimeError, "A different provider or model"):
                with mismatched.open():
                    pass

    def test_sqlite_round_trip_commits_reopens_searches_and_replaces_old_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(root)
            repository = SQLiteIndexRepository(settings)
            original = PendingBook(
                path="book.epub",
                digest="digest-v1",
                title="Test Book",
                author="Author",
                chunks=[Chunk(0, "Chapter 1", "quartz passage", 2)],
                new_indexes={0},
                tokens=2,
            )

            with repository.open() as index:
                index.save_chunk(
                    original.path,
                    original.digest,
                    original.chunks[0],
                    [3.0, 4.0],
                    original.title,
                    original.author,
                )
                index.activate_document(original, "epub")
                index.commit()

            with repository.open() as index:
                self.assertEqual(index.document_count(), 1)
                self.assertEqual(index.indexed_books()[0]["chunks"], 1)
                chunk_id = index.full_text_search('"quartz"', None, 10)[0]
                vector_hits = index.vector_search([3.0, 4.0], 10)
                self.assertEqual(vector_hits[0][0], chunk_id)
                self.assertAlmostEqual(vector_hits[0][1], 1.0)
                self.assertEqual(
                    index.search_chunks({chunk_id})[0]["text"],
                    "quartz passage",
                )

                replacement = PendingBook(
                    path="book.epub",
                    digest="digest-v2",
                    title="Test Book",
                    author="Author",
                    chunks=[Chunk(0, "Chapter 2", "amethyst passage", 2)],
                    new_indexes={0},
                    tokens=2,
                )
                index.save_chunk(
                    replacement.path,
                    replacement.digest,
                    replacement.chunks[0],
                    [0.0, 2.0],
                    replacement.title,
                    replacement.author,
                )
                index.activate_document(replacement, "epub")
                index.commit()

            with repository.open() as index:
                self.assertEqual(index.full_text_search('"quartz"', None, 10), [])
                self.assertEqual(len(index.full_text_search('"amethyst"', None, 10)), 1)
                self.assertEqual(index.indexed_books()[0]["chunks"], 1)

    def test_sqlite_rollback_discards_uncommitted_chunk(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository = SQLiteIndexRepository(make_settings(root))
            chunk = Chunk(0, "Chapter 1", "rollback marker", 2)

            with repository.open() as index:
                index.save_chunk("book.epub", "digest", chunk, [1.0, 0.0], "Book", None)
                index.rollback()

            with repository.open() as index:
                self.assertEqual(
                    index.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                    0,
                )

    def test_vector_search_and_application_search_are_scoped_to_requested_book(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(root)
            repository = SQLiteIndexRepository(settings)
            with repository.open() as index:
                for path, text, vector in (
                    ("requested.epub", "shared concept requested", [1.0, 0.0]),
                    ("other.epub", "shared concept other", [0.99, 0.1]),
                ):
                    book = PendingBook(
                        path=path,
                        digest=f"digest-{path}",
                        title=path,
                        author=None,
                        chunks=[Chunk(0, "Chapter 1", text, 4)],
                        new_indexes={0},
                        tokens=4,
                    )
                    index.save_chunk(path, book.digest, book.chunks[0], vector, path, None)
                    index.activate_document(book, "epub")
                index.commit()

            class FixedEmbeddings:
                def embed(self, texts):
                    return [[1.0, 0.0]], 0

            result = SearchBooks(settings, repository, FixedEmbeddings()).execute(
                "shared concept",
                top_k=8,
                book="requested.epub",
            )

        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["source"], "requested.epub")

    def test_bundled_index_copy_uses_unique_temporary_files_for_concurrent_starts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = root / "project"
            (project / "data").mkdir(parents=True)
            bundled = project / "data" / "index.sqlite3"
            bundled.write_bytes(b"bundled-index-fixture")
            data_home = root / "data-home"
            data_home_variable = "LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"
            with patch.dict(os.environ, {data_home_variable: str(data_home)}):
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(lambda _: default_data_dir(project), range(4)))

            copied = results[0] / "index.sqlite3"
            self.assertTrue(all(path == results[0] for path in results))
            self.assertEqual(copied.read_bytes(), bundled.read_bytes())
            self.assertEqual(list(results[0].glob("*.tmp")), [])

    def test_search_use_case_combines_vector_and_lexical_results(self):
        with tempfile.TemporaryDirectory() as temp:
            index = FakeSearchIndex()

            class FakeEmbeddings:
                def embed(self, texts):
                    self.texts = texts
                    return [[1.0, 0.0]], 0

            embeddings = FakeEmbeddings()
            searcher = SearchBooks(
                make_settings(Path(temp)),
                FakeSearchRepository(index),
                embeddings,
            )

            result = searcher.execute("dependency inversion", top_k=2)

        self.assertEqual(embeddings.texts, ["dependency inversion"])
        self.assertEqual(index.candidate_ids, {1, 2})
        self.assertIsNone(index.book)
        self.assertEqual(
            [item["title"] for item in result["results"]],
            ["Architecture", "Patterns"],
        )
        self.assertEqual(result["results"][0]["similarity"], 0.8)
        self.assertEqual(result["results"][0]["lexical_rank"], 1)
        self.assertEqual(result["results"][0]["rank_score"], 0.016393)

    def test_search_demotes_but_keeps_structural_reference_sections(self):
        class StructuralIndex(FakeSearchIndex):
            def vector_search(self, query_vector, top_n, book=None):
                return [(1, 0.9), (2, 0.8)]

            def full_text_search(self, query, book, limit):
                return [1, 2]

            def search_chunks(self, chunk_ids):
                return [
                    {
                        "id": 1,
                        "path": "architecture.epub",
                        "location": "EPUB chapter: CONTENTS",
                        "text": "Table of contents",
                        "token_count": 40,
                        "title": "Architecture",
                        "author": "Author",
                    },
                    {
                        "id": 2,
                        "path": "architecture.epub",
                        "location": "EPUB chapter: 22THE CLEAN ARCHITECTURE",
                        "text": "Substantive passage",
                        "token_count": 40,
                        "title": "Architecture",
                        "author": "Author",
                    },
                ]

        class FixedEmbeddings:
            def embed(self, texts):
                return [[1.0, 0.0]], 0

        with tempfile.TemporaryDirectory() as temp:
            result = SearchBooks(
                make_settings(Path(temp)),
                FakeSearchRepository(StructuralIndex()),
                FixedEmbeddings(),
            ).execute("clean architecture dependencies", top_k=2)

        self.assertEqual(
            [item["excerpt"] for item in result["results"]],
            ["Substantive passage", "Table of contents"],
        )
        self.assertEqual(result["results"][1]["rank_score"], 0.004098)

    def test_search_use_case_validates_query_and_top_k_before_search(self):
        with tempfile.TemporaryDirectory() as temp:
            searcher = SearchBooks(
                make_settings(Path(temp)),
                FakeSearchRepository(FakeSearchIndex()),
                FakeIndexEmbeddings(),
            )
            invalid_inputs = [
                ("", 8, "query cannot be empty"),
                ("   ", 8, "query cannot be empty"),
                ("x" * 8_001, 8, "query cannot exceed 8,000 characters"),
                ("query", 0, "top_k must be between 1 and 20"),
                ("query", 21, "top_k must be between 1 and 20"),
            ]

            for query, top_k, message in invalid_inputs:
                with self.subTest(query_length=len(query), top_k=top_k):
                    with self.assertRaisesRegex(ValueError, message):
                        searcher.execute(query, top_k=top_k)

    def test_search_use_case_returns_empty_index_message_without_embedding(self):
        class EmptyIndex(FakeSearchIndex):
            def document_count(self):
                return 0

        with tempfile.TemporaryDirectory() as temp:
            embeddings = FakeIndexEmbeddings()
            searcher = SearchBooks(
                make_settings(Path(temp)),
                FakeSearchRepository(EmptyIndex()),
                embeddings,
            )

            result = searcher.execute("dependency inversion")

        self.assertEqual(result["results"], [])
        self.assertIn("No books indexed", result["message"])
        self.assertEqual(embeddings.calls, [])

    def test_vector_normalization_rejects_invalid_and_zero_vectors(self):
        with self.assertRaisesRegex(RuntimeError, "invalid vector"):
            normalize_vector([float("nan")])
        with self.assertRaisesRegex(RuntimeError, "zero vector"):
            normalize_vector([0.0, 0.0])
        vector = normalize_vector([3.0, 4.0])
        self.assertEqual(len(vector), 8)
        np.testing.assert_allclose(np.frombuffer(vector, dtype=np.float32), [0.6, 0.8])

    def test_mcp_tools_keep_names_and_argument_contracts(self):
        class FakeIndexer:
            def execute(self, action, book, confirm_cost, max_cost_usd, confirm_remove):
                return {}

        class FakeSearcher:
            def execute(self, query, top_k, book):
                return {}

        tools = asyncio.run(
            create_mcp_server(FakeIndexer(), FakeSearcher()).list_tools()
        )
        schemas = {tool.name: tool.input_schema for tool in tools}

        self.assertEqual(set(schemas), {"index_books", "search_books"})
        self.assertEqual(
            set(schemas["index_books"]["properties"]),
            {"action", "book", "confirm_cost", "max_cost_usd", "confirm_remove"},
        )
        self.assertEqual(
            schemas["index_books"]["properties"]["action"]["default"],
            "estimate",
        )
        self.assertEqual(
            set(schemas["search_books"]["properties"]),
            {"query", "top_k", "book"},
        )
        self.assertEqual(schemas["search_books"]["required"], ["query"])
        self.assertEqual(
            schemas["search_books"]["properties"]["top_k"]["default"],
            8,
        )

    def test_mcp_stdio_process_initializes_lists_tools_and_runs_tools(self):
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            temp_root = Path(temp)
            data_dir = temp_root / "data"
            books_dir = temp_root / "books"
            books_dir.mkdir()
            env = os.environ.copy()
            env.update(
                {
                    "LITERATURE_DATA_DIRECTORY": str(data_dir),
                    "BOOKS_DIRECTORY": str(books_dir),
                    "EMBEDDING_PROVIDER": "local",
                }
            )
            server = StdioServerParameters(
                command=sys.executable,
                args=[str(project_root / "server.py")],
                env=env,
                cwd=str(project_root),
            )

            async def exercise_stdio_server():
                async with stdio_client(server) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as client:
                        initialized = await client.initialize()
                        tools = await client.list_tools()
                        status = await client.call_tool(
                            "index_books", {"action": "status"}
                        )
                        search = await client.call_tool(
                            "search_books",
                            {"query": "dependency inversion", "top_k": 3},
                        )

                self.assertEqual(initialized.server_info.name, "software-literature")
                self.assertEqual(
                    {tool.name for tool in tools.tools},
                    {"index_books", "search_books"},
                )
                self.assertFalse(status.is_error)
                self.assertEqual(status.structured_content["provider"], "local")
                self.assertEqual(status.structured_content["books_indexed"], 0)
                self.assertEqual(status.structured_content["chunks_indexed"], 0)
                self.assertEqual(status.structured_content["books_missing_source"], 0)
                self.assertEqual(status.structured_content["missing_source_books"], [])
                self.assertFalse(search.is_error)
                self.assertEqual(search.structured_content["results"], [])
                self.assertEqual(
                    search.structured_content["message"],
                    "No books indexed. Run index_books(action='estimate') first.",
                )

            asyncio.run(exercise_stdio_server())

    def test_index_use_case_estimates_without_embedding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(
                root,
                embedding_price_per_million_tokens=2.0,
                embedding_batch_size=1,
            )
            index = FakeIndexSession()
            embeddings = FakeIndexEmbeddings()
            indexer = IndexBooks(
                settings,
                FakeIndexRepository(index),
                FakeBookLibrary(root / "book.epub"),
                FakeBookReader(),
                FakeChunker(),
                embeddings,
            )

            estimate = indexer.execute(action="estimate")

        self.assertEqual(estimate["books_to_index"], 1)
        self.assertEqual(estimate["chunks_to_embed"], 2)
        self.assertEqual(estimate["estimated_tokens"], 9)
        self.assertEqual(estimate["estimated_cost_usd"], 0.000018)
        self.assertEqual(embeddings.calls, [])

    def test_index_status_reports_provider_and_chunk_total_without_scanning_books(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "one.epub").write_bytes(b"source")
            index = FakeIndexSession()
            books = [
                {"path": "one.epub", "chunks": 3},
                {"path": "two.pdf", "chunks": 7},
            ]
            index.indexed_books = MagicMock(return_value=books)
            library = MagicMock()
            reader = MagicMock()
            embeddings = FakeIndexEmbeddings()
            settings = make_settings(root)
            indexer = IndexBooks(
                settings,
                FakeIndexRepository(index),
                library,
                reader,
                FakeChunker(),
                embeddings,
            )

            status = indexer.execute(action="status")

        self.assertEqual(status["provider"], "local")
        self.assertEqual(status["model"], settings.embedding_model)
        self.assertEqual(status["index_path"], str(settings.database_path))
        self.assertEqual(status["books_indexed"], 2)
        self.assertEqual(status["chunks_indexed"], 10)
        self.assertEqual(status["books_missing_source"], 1)
        self.assertEqual(status["missing_source_books"], ["two.pdf"])
        self.assertEqual(status["books"], books)
        library.list_books.assert_not_called()
        reader.extract.assert_not_called()
        self.assertEqual(embeddings.calls, [])

    def test_remove_book_previews_then_requires_explicit_confirmation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(root)
            index = FakeIndexSession()
            index.books = [{"path": "chapter/book.pdf", "title": "Book", "chunks": 4}]
            indexer = IndexBooks(
                settings,
                FakeIndexRepository(index),
                MagicMock(),
                MagicMock(),
                FakeChunker(),
                FakeIndexEmbeddings(),
            )

            preview = indexer.execute(action="remove", book="chapter/book.pdf")
            self.assertFalse(preview["removed"])
            self.assertIn("Preview only", preview["message"])
            self.assertEqual(index.removed_documents, [])
            self.assertEqual(index.commits, 0)

            result = indexer.execute(
                action="remove", book="chapter/book.pdf", confirm_remove=True
            )

        self.assertTrue(result["removed"])
        self.assertEqual(index.removed_documents, ["chapter/book.pdf"])
        self.assertEqual(index.commits, 1)
        self.assertIn("source file was not deleted", result["message"])

    def test_remove_unknown_book_does_not_mutate_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = FakeIndexSession()
            indexer = IndexBooks(
                make_settings(root),
                FakeIndexRepository(index),
                MagicMock(),
                MagicMock(),
                FakeChunker(),
                FakeIndexEmbeddings(),
            )

            result = indexer.execute(
                action="remove", book="missing.pdf", confirm_remove=True
            )

        self.assertFalse(result["removed"])
        self.assertEqual(index.removed_documents, [])
        self.assertEqual(index.commits, 0)

    def test_index_use_case_enforces_ceiling_and_batches_embeddings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(
                root,
                embedding_price_per_million_tokens=2.0,
                embedding_batch_size=1,
            )
            index = FakeIndexSession()
            embeddings = FakeIndexEmbeddings()
            indexer = IndexBooks(
                settings,
                FakeIndexRepository(index),
                FakeBookLibrary(root / "book.epub"),
                FakeBookReader(),
                FakeChunker(),
                embeddings,
            )

            gated = indexer.execute(action="execute")
            self.assertIn("Not started", gated["execution"])
            self.assertEqual(embeddings.calls, [])

            refused = indexer.execute(
                action="execute",
                confirm_cost=True,
                max_cost_usd=0,
            )
            self.assertIn("exceeds approved ceiling", refused["execution"])
            self.assertEqual(embeddings.calls, [])

            completed = indexer.execute(
                action="execute",
                confirm_cost=True,
                max_cost_usd=1,
            )

        self.assertEqual(embeddings.calls, [["first chunk"], ["second chunk"]])
        self.assertEqual(len(index.saved_chunks), 2)
        self.assertEqual(index.activated[1], "epub")
        self.assertEqual(completed["completed"], 1)
        self.assertEqual(index.commits, 3)

    def test_index_retries_partial_failure_and_embeds_only_missing_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(
                root,
                embedding_price_per_million_tokens=2.0,
                embedding_batch_size=1,
            )
            repository = SQLiteIndexRepository(settings)
            library = FakeBookLibrary(root / "book.epub")

            class FailSecondBatchOnce:
                def __init__(self):
                    self.calls = []

                def embed(self, texts):
                    self.calls.append(texts)
                    if len(self.calls) == 2:
                        raise RuntimeError("transient embedding failure")
                    return [[1.0, 0.0] for _ in texts], 0

            embeddings = FailSecondBatchOnce()
            indexer = IndexBooks(
                settings,
                repository,
                library,
                FakeBookReader(),
                FakeChunker(),
                embeddings,
            )

            failed = indexer.execute(
                action="execute",
                confirm_cost=True,
                max_cost_usd=1.0,
            )
            with repository.open() as index:
                self.assertEqual(index.document_count(), 0)
                self.assertEqual(
                    index.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                    1,
                )
                self.assertEqual(index.vector_search([1.0, 0.0], 10), [])

            retried = indexer.execute(
                action="execute",
                confirm_cost=True,
                max_cost_usd=1.0,
            )
            with repository.open() as index:
                self.assertEqual(index.document_count(), 1)
                self.assertEqual(index.indexed_books()[0]["chunks"], 2)
                self.assertEqual(len(index.full_text_search('"first"', None, 10)), 1)
                self.assertEqual(len(index.full_text_search('"second"', None, 10)), 1)

        self.assertEqual(failed["completed"], 0)
        self.assertEqual(failed["failures"][0]["error"], "transient embedding failure")
        self.assertEqual(retried["completed"], 1)
        self.assertEqual(
            embeddings.calls,
            [["first chunk"], ["second chunk"], ["second chunk"]],
        )

    def test_index_estimate_reports_files_with_duplicate_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / "first.epub", root / "copy.epub"]

            class TwoBooks(FakeBookLibrary):
                def list_books(self):
                    return paths

            reader = MagicMock()
            reader.extract.return_value = (
                "Same book",
                "Author",
                [TextSegment("Chapter 1", "same content")],
            )
            indexer = IndexBooks(
                make_settings(root),
                FakeIndexRepository(FakeIndexSession()),
                TwoBooks(paths[0]),
                reader,
                FakeChunker(),
                FakeIndexEmbeddings(),
            )

            estimate = indexer.execute(action="estimate")

        self.assertEqual(estimate["books_to_index"], 1)
        self.assertEqual(
            estimate["duplicate_files"],
            [{"path": "copy.epub", "same_as": "first.epub"}],
        )
        self.assertEqual(reader.extract.call_count, 1)

    def test_index_replaces_old_content_after_book_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(root, embedding_batch_size=8)
            repository = SQLiteIndexRepository(settings)

            class MutableBook:
                digest_value = "oldtoken"

                def list_books(self):
                    return [root / "book.epub"]

                def digest(self, path):
                    return self.digest_value

                def relative_path(self, path):
                    return path.name

            library = MutableBook()

            class ContentReader:
                def extract(self, path):
                    return (
                        "Test book",
                        "Author",
                        [TextSegment("Chapter 1", f"content {library.digest_value}")],
                    )

            class OneChunk:
                def split(self, segments):
                    return [Chunk(0, segments[0].location, segments[0].text, 2)]

            indexer = IndexBooks(
                settings,
                repository,
                library,
                ContentReader(),
                OneChunk(),
                FakeIndexEmbeddings(),
            )
            result = indexer.execute(
                action="execute", confirm_cost=True, max_cost_usd=1
            )
            self.assertEqual(result["completed"], 1)

            library.digest_value = "newtoken"
            updated = indexer.execute(
                action="execute", confirm_cost=True, max_cost_usd=1
            )

            with repository.open() as index:
                old_text = index.full_text_search('"oldtoken"', None, 10)
                new_text = index.full_text_search('"newtoken"', None, 10)
                books = index.indexed_books()

        self.assertEqual(updated["completed"], 1)
        self.assertEqual(old_text, [])
        self.assertEqual(len(new_text), 1)
        self.assertEqual(books[0]["chunks"], 1)
        self.assertEqual(books[0]["path"], "book.epub")

    def test_index_skips_unchanged_book_without_reembedding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = make_settings(root, embedding_batch_size=8)
            repository = SQLiteIndexRepository(settings)
            embeddings = FakeIndexEmbeddings()
            indexer = IndexBooks(
                settings,
                repository,
                FakeBookLibrary(root / "book.epub"),
                FakeBookReader(),
                FakeChunker(),
                embeddings,
            )

            first = indexer.execute(
                action="execute", confirm_cost=True, max_cost_usd=1
            )
            repeated = indexer.execute(
                action="execute", confirm_cost=True, max_cost_usd=1
            )
            estimate = indexer.execute(action="estimate")

        self.assertEqual(first["completed"], 1)
        self.assertEqual(repeated["completed"], 0)
        self.assertEqual(embeddings.calls, [["first chunk", "second chunk"]])
        self.assertEqual(estimate["books_unchanged"], 1)
        self.assertEqual(estimate["books_to_index"], 0)
        self.assertEqual(estimate["chunks_to_embed"], 0)


if __name__ == "__main__":
    unittest.main()

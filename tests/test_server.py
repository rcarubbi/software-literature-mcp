import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import server


class LiteratureTests(unittest.TestCase):
    @patch.dict("os.environ", {"EMBEDDING_API_KEY": "test-key"})
    @patch("server.EMBEDDING_PROVIDER", "openai-compatible")
    @patch("server.EMBEDDING_URL", "https://example.test/embeddings")
    @patch("server.EMBEDDING_API_KEY_HEADER", "api-key")
    @patch("server.EMBEDDING_API_KEY_PREFIX", "")
    @patch("server.EMBEDDING_EXTRA_PARAMS", {"dimensions": 384})
    @patch("server.urllib.request.urlopen")
    def test_embedding_response_without_indices_preserves_order(self, urlopen):
        response = MagicMock()
        response.read.return_value = (
            b'{"data":[{"embedding":[1,0]},{"embedding":[0,1]}],'
            b'"usage":{"prompt_tokens":7}}'
        )
        urlopen.return_value.__enter__.return_value = response

        vectors, tokens = server.request_embeddings(["first", "second"])

        self.assertEqual(vectors, [[1, 0], [0, 1]])
        self.assertEqual(tokens, 7)
        request = urlopen.call_args.args[0]
        self.assertEqual(
            {name.lower(): value for name, value in request.header_items()}["api-key"],
            "test-key",
        )
        self.assertEqual(json.loads(request.data)["dimensions"], 384)

    def test_chunking_respects_token_limit_and_keeps_location(self):
        source = " ".join(f"design{i}" for i in range(1700))
        chunks = server.split_chunks([server.TextSegment("PDF p. 12", source)])

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(chunk.tokens <= server.CHUNK_TOKENS for chunk in chunks))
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
            import zipfile

            with zipfile.ZipFile(archive, "w") as epub:
                for file in (root / "META-INF").rglob("*"):
                    epub.write(file, file.relative_to(root).as_posix())
                for file in (root / "OEBPS").rglob("*"):
                    epub.write(file, file.relative_to(root).as_posix())

            title, author, segments = server.read_epub(archive)

            self.assertEqual(title, "Test Book")
            self.assertEqual(author, "Author")
            self.assertEqual([segment.location for segment in segments], [
                "EPUB chapter: First",
                "EPUB chapter: Second",
            ])

    def test_database_metadata_and_fts_initialize(self):
        with tempfile.TemporaryDirectory() as temp:
            original_data_dir, original_db_path = server.DATA_DIR, server.DB_PATH
            try:
                server.DATA_DIR = Path(temp)
                server.DB_PATH = Path(temp) / "index.sqlite3"
                with server.connect_db() as db:
                    self.assertEqual(
                        db.execute(
                            "SELECT value FROM metadata WHERE key='embedding_identity'"
                        ).fetchone()["value"],
                        server.EMBEDDING_IDENTITY,
                    )
                    db.execute(
                        "INSERT INTO chunks_fts(chunk_id,title,author,path,location,text) "
                        "VALUES('1','Refactoring','Martin Fowler','book.pdf','PDF p. 5','Extract method')"
                    )
                    self.assertEqual(
                        db.execute(
                            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'Refactoring'"
                        ).fetchone()[0],
                        1,
                    )
            finally:
                server.DATA_DIR, server.DB_PATH = original_data_dir, original_db_path

    @patch("server.EMBEDDING_PROVIDER", "local")
    @patch("server.EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    @patch("server.EMBEDDING_IDENTITY", "local|BAAI/bge-small-en-v1.5")
    def test_legacy_local_index_identity_is_migrated(self):
        with tempfile.TemporaryDirectory() as temp:
            original_data_dir, original_db_path = server.DATA_DIR, server.DB_PATH
            try:
                server.DATA_DIR = Path(temp)
                server.DB_PATH = Path(temp) / "index.sqlite3"
                legacy_db = sqlite3.connect(server.DB_PATH)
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

                with server.connect_db() as db:
                    self.assertEqual(
                        db.execute(
                            "SELECT value FROM metadata WHERE key='embedding_identity'"
                        ).fetchone()["value"],
                        "local|BAAI/bge-small-en-v1.5",
                    )
            finally:
                server.DATA_DIR, server.DB_PATH = original_data_dir, original_db_path


if __name__ == "__main__":
    unittest.main()

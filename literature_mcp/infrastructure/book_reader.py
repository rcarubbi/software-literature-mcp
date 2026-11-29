from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

from pypdf import PdfReader

from literature_mcp.domain.models import TextSegment
from literature_mcp.domain.text import clean_text


def decode_text(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace")


class EpubTextParser(HTMLParser):
    BLOCK_TAGS = {
        "address", "article", "blockquote", "br", "dd", "div", "dl", "dt",
        "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p",
        "pre", "section", "table", "td", "th", "tr", "ul",
    }
    SKIP_TAGS = {"script", "style", "svg", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.headings: list[str] = []
        self.skip_depth = 0
        self.heading_depth = 0
        self.heading_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3"}:
            self.heading_depth += 1
            self.heading_text = []
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3"} and self.heading_depth:
            heading = " ".join("".join(self.heading_text).split())
            if heading:
                self.headings.append(heading)
            self.heading_depth -= 1
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)
            if self.heading_depth:
                self.heading_text.append(data)

    @property
    def text(self) -> str:
        return clean_text("".join(self.parts))


class LocalBookReader:
    def extract(self, path: Path) -> tuple[str, str | None, list[TextSegment]]:
        if path.suffix.lower() == ".pdf":
            title, author, segments = self._read_pdf(path)
        elif path.suffix.lower() == ".epub":
            title, author, segments = self._read_epub(path)
        else:
            raise ValueError("Only PDF and EPUB files are supported.")
        if not segments:
            raise ValueError("No extractable text found; scanned PDFs need OCR.")
        return title or path.stem, author, segments

    @staticmethod
    def _read_pdf(path: Path) -> tuple[str, str | None, list[TextSegment]]:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as error:
                raise ValueError("PDF is password-protected.") from error
            if not decrypted:
                raise ValueError("PDF is password-protected.")
        metadata = reader.metadata
        title = clean_text(str(metadata.title)) if metadata and metadata.title else path.stem
        author = clean_text(str(metadata.author)) if metadata and metadata.author else None
        segments = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                segments.append(TextSegment(f"PDF p. {page_no}", text))
        return title, author, segments

    @staticmethod
    def _read_epub(path: Path) -> tuple[str, str | None, list[TextSegment]]:
        with zipfile.ZipFile(path) as epub:
            container = ET.fromstring(epub.read("META-INF/container.xml"))
            rootfile = next(
                (node.attrib.get("full-path") for node in container.iter() if node.tag.endswith("rootfile")),
                None,
            )
            if not rootfile:
                raise ValueError("EPUB container has no package document.")
            opf = ET.fromstring(epub.read(rootfile))
            namespace = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
            title_node = opf.find(".//dc:title", namespace)
            author_node = opf.find(".//dc:creator", namespace)
            title = clean_text(title_node.text or "") if title_node is not None else path.stem
            author = clean_text(author_node.text or "") if author_node is not None else None
            manifest: dict[str, str] = {}
            for item in opf.findall(".//opf:manifest/opf:item", namespace):
                item_id = item.attrib.get("id")
                href = item.attrib.get("href")
                media_type = item.attrib.get("media-type", "")
                if item_id and href and (
                    "html" in media_type or href.lower().endswith((".xhtml", ".html", ".htm"))
                ):
                    href = unquote(href.split("#", 1)[0].split("?", 1)[0])
                    manifest[item_id] = posixpath.normpath(
                        posixpath.join(posixpath.dirname(rootfile), href)
                    )
            item_ids = [
                item.attrib.get("idref")
                for item in opf.findall(".//opf:spine/opf:itemref", namespace)
            ]
            segments = []
            for item_id in item_ids:
                href = manifest.get(item_id or "")
                if not href:
                    continue
                parser = EpubTextParser()
                parser.feed(decode_text(epub.read(href)))
                if parser.text:
                    location = parser.headings[0] if parser.headings else Path(href).stem
                    segments.append(TextSegment(f"EPUB chapter: {location}", parser.text))
        if not segments:
            raise ValueError("EPUB contains no readable chapter text.")
        return title or path.stem, author, segments

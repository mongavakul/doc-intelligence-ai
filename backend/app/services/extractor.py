"""Document text extraction preserving page numbers and document metadata."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import docx
import pymupdf


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single logical or physical page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    """Complete extraction output for a document."""

    pages: list[ExtractedPage]
    page_count: int
    total_characters: int


class DocumentExtractor:
    """Extracts text page-by-page from PDF, DOCX, and TXT files."""

    def extract_from_bytes(self, content: bytes, file_type: str) -> ExtractionResult:
        """Extract text from raw file bytes based on normalized file extension."""
        if not content:
            raise ValueError("Uploaded file is empty.")

        normalized_type = file_type.lower().lstrip(".")
        if normalized_type == "pdf":
            pages = self._extract_pdf(content)
        elif normalized_type == "docx":
            pages = self._extract_docx(content)
        elif normalized_type == "txt":
            pages = self._extract_txt(content)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        non_empty_pages = [p for p in pages if p.text.strip()]
        if not non_empty_pages:
            raise ValueError(
                "No extractable text found in document. "
                "If this is a scanned image PDF, OCR is required before indexing."
            )

        total_chars = sum(len(p.text) for p in non_empty_pages)
        return ExtractionResult(
            pages=non_empty_pages,
            page_count=max(len(pages), len(non_empty_pages)),
            total_characters=total_chars,
        )

    def extract_from_file(self, file_path: Path, file_type: str | None = None) -> ExtractionResult:
        """Extract text from a file on disk."""
        resolved_type = file_type or file_path.suffix.lower().lstrip(".")
        return self.extract_from_bytes(file_path.read_bytes(), resolved_type)

    def _extract_pdf(self, content: bytes) -> list[ExtractedPage]:
        pages: list[ExtractedPage] = []
        with pymupdf.open(stream=content, filetype="pdf") as pdf_doc:
            for page_index, page in enumerate(pdf_doc, start=1):
                text = page.get_text("text") or ""
                pages.append(ExtractedPage(page_number=page_index, text=text))
        return pages

    def _extract_docx(self, content: bytes) -> list[ExtractedPage]:
        doc = docx.Document(BytesIO(content))
        pages: list[ExtractedPage] = []
        current_lines: list[str] = []
        current_page = 1

        for paragraph in doc.paragraphs:
            has_page_break = self._paragraph_has_page_break(paragraph)
            text = paragraph.text.strip()
            if text:
                current_lines.append(text)
            if has_page_break:
                pages.append(
                    ExtractedPage(page_number=current_page, text="\n".join(current_lines))
                )
                current_lines = []
                current_page += 1

        for table in doc.tables:
            table_rows: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    table_rows.append(" | ".join(cells))
            if table_rows:
                current_lines.append("\n".join(table_rows))

        if current_lines or not pages:
            pages.append(
                ExtractedPage(page_number=current_page, text="\n".join(current_lines))
            )

        return pages

    @staticmethod
    def _paragraph_has_page_break(paragraph: docx.text.paragraph.Paragraph) -> bool:
        """Detect explicit Word page breaks in paragraph XML."""
        xml = paragraph._p.xml
        return 'w:type="page"' in xml or "<w:lastRenderedPageBreak" in xml

    def _extract_txt(self, content: bytes) -> list[ExtractedPage]:
        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError:
            decoded = content.decode("latin-1", errors="replace")

        raw_pages = decoded.split("\f")
        return [
            ExtractedPage(page_number=idx, text=page_text)
            for idx, page_text in enumerate(raw_pages, start=1)
        ]

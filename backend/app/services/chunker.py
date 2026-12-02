"""Text cleaning and overlapping chunk generation."""

from dataclasses import dataclass
import re

from backend.app.services.extractor import ExtractedPage

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class TextChunk:
    """Cleaned text chunk with full provenance metadata."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    upload_timestamp: str


def clean_text(text: str) -> str:
    """Normalize line endings, strip control characters, and collapse excess whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def split_text_with_overlap(
    text: str, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Split text into overlapping chunks, preferring natural sentence/word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            end = _find_split_boundary(cleaned, start, end)

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            # Guarantee forward progress even if no clean boundary was found
            next_start = start + max(1, chunk_size - chunk_overlap)
        start = next_start

    return chunks


def _find_split_boundary(text: str, start: int, end: int) -> int:
    """Look back from `end` for a paragraph, sentence, or whitespace boundary."""
    min_cut = start + int((end - start) * 0.5)
    window = text[min_cut:end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "):
        idx = window.rfind(sep)
        if idx != -1:
            candidate = min_cut + idx + len(sep)
            if candidate > start:
                return candidate
    return end


def build_document_chunks(
    pages: list[ExtractedPage],
    document_id: str,
    filename: str,
    upload_timestamp: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Clean and split extracted pages into overlapping TextChunk objects."""
    result: list[TextChunk] = []
    global_index = 0

    for page in pages:
        page_chunks = split_text_with_overlap(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for chunk_text in page_chunks:
            chunk_id = f"{document_id}_chunk_{global_index:04d}"
            result.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=global_index,
                    text=chunk_text,
                    upload_timestamp=upload_timestamp,
                )
            )
            global_index += 1

    return result

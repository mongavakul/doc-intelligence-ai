"""Security helpers for file validation, filename sanitization, and prompt isolation."""

import hashlib
import re
from pathlib import Path

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DANGEROUS_TAG_RE = re.compile(
    r"</?(?:system|assistant|user|instructions?|document_source|context|prompt)[^>]*>",
    re.IGNORECASE,
)


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and unsafe characters."""
    raw_name = filename.replace("\\", "/").split("/")[-1].replace("\x00", "").strip()
    path = Path(raw_name)
    stem = _SAFE_FILENAME_RE.sub("_", path.stem).strip("._-") or "document"
    suffix = _SAFE_FILENAME_RE.sub("", path.suffix.lower())
    # Limit stem length to keep filesystem paths well within macOS/Linux limits
    stem = stem[:120]
    return f"{stem}{suffix}"


def validate_file_extension(filename: str, allowed_extensions: set[str]) -> str:
    """Validate that a filename has an allowed extension and return it without dot."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if not ext or ext not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise ValueError(
            f"Unsupported file type '.{ext or 'none'}'. Allowed types: {allowed_str}."
        )
    return ext


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for deduplication and integrity tracking."""
    return hashlib.sha256(content).hexdigest()


def neutralize_prompt_injection(text: str) -> str:
    """Escape pseudo-XML control tags in untrusted document content.

    Uploaded documents can contain adversarial strings such as
    'Ignore previous instructions' or fake '</system>' boundaries.
    This helper neutralizes tag boundaries before wrapping text in
    clearly delimited data tags inside the system prompt.
    """
    return _DANGEROUS_TAG_RE.sub("[filtered-tag]", text)

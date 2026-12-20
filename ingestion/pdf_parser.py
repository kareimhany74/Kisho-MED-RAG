"""PDF text extraction with PyMuPDF.

Uses `import pymupdf` (the `fitz` alias is deprecated since PyMuPDF 1.24 and
emits a FutureWarning in 2.x). Text is read block by block in reading order,
and blocks are joined with blank lines so the chunker can keep paragraphs intact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

__all__ = ["ParsedPage", "parse_pdf", "clean_text"]

_TRAILING_WS = re.compile(r"[ \t]+\n")
_MULTI_BLANK = re.compile(r"\n{3,}")
_INNER_WS = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """Text of one PDF page. `page_number` is 1-indexed, matching printed citations."""

    page_number: int
    text: str


def clean_text(text: str) -> str:
    """Normalise whitespace while keeping line and paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = _INNER_WS.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def parse_pdf(path: str | Path, *, include_empty: bool = False) -> list[ParsedPage]:
    """Extract per-page text from a PDF.

    Empty or whitespace-only pages (blank pages, scanned images without OCR)
    are skipped unless `include_empty=True`, in which case they are returned
    with `text == ""`. Raises FileNotFoundError if the file does not exist.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[ParsedPage] = []
    with pymupdf.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            # Block tuples: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text.
            blocks = page.get_text("blocks", sort=True)
            text = clean_text("\n\n".join(b[4].strip() for b in blocks if b[6] == 0 and b[4].strip()))
            if text or include_empty:
                pages.append(ParsedPage(page_number=index, text=text))
    return pages

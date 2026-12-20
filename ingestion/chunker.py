"""Section-aware chunker for medical reference text.

Pure and deterministic: `list[ParsedPage]` in, `list[ChunkDraft]` out.

Rules:
- Headings set the current `section_type`, which carries across pages until
  the next heading. Strong headings (markdown `#`, `**bold**` lines, short
  ALL-CAPS lines) always start a new section; one with no clinical keyword
  starts a `general` section. Weak headings (short lines ending in ':' or
  numbered lines) only count when they match a clinical keyword, so list
  lead-ins such as "Ask about:" stay in the body.
- A chunk never spans a page or section boundary, so `page_number` and
  `section_type` are exact for every chunk.
- Paragraphs are packed up to `max_chars`; longer paragraphs are split at
  sentences, then words. Consecutive chunks of the same segment share up to
  `overlap_chars` characters (cut at a word boundary). No chunk exceeds
  `max_chars`.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ingestion.pdf_parser import ParsedPage
from orchestrator.schemas import SectionType

__all__ = ["ChunkDraft", "classify_heading", "detect_heading", "split_text", "chunk_pages"]

_CHUNK_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "med-copilot.medical_chunks")
_SPECIALTY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")

# Order matters: first match wins ("red flags in the history" -> red_flags,
# "differential diagnosis" -> ddx before "diagnosis" -> workup).
_SECTION_RULES: tuple[tuple[SectionType, re.Pattern[str]], ...] = (
    ("red_flags", re.compile(
        r"\b(red[\s-]?flags?|warning signs?|danger signs?|alarm (signs?|symptoms?|features?)"
        r"|when to (refer|escalate)|emergenc(y|ies))\b", re.I)),
    ("ddx", re.compile(r"\b(differentials?|differential diagnos[ie]s|ddx|d/d)\b", re.I)),
    ("history_questions", re.compile(
        r"\b(history|history[\s-]taking|questions?( to ask)?|anamnesis)\b", re.I)),
    ("workup", re.compile(
        r"\b(work[\s-]?up|investigations?|diagnos[ie]s|diagnostic|evaluation"
        r"|laborator(y|ies)|labs|imaging)\b", re.I)),
    ("management", re.compile(
        r"\b(management|treatments?|therap(y|ies|eutics?)|pharmacotherapy|disposition)\b", re.I)),
)

_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_BOLD_HEADING = re.compile(r"^\*\*(.+?)\*\*:?$")
_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.|[IVX]+\.)\s+(\S.*)$")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+|\n")
_MAX_HEADING_CHARS = 80
_MAX_HEADING_WORDS = 8


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """A chunk ready for embedding and upsert into `public.medical_chunks`."""

    specialty: str
    source_title: str
    page_number: int
    section_type: SectionType
    content: str
    chunk_index: int
    metadata: Mapping[str, Any] = field(default_factory=dict)
    embedding: tuple[float, ...] | None = None

    @property
    def chunk_id(self) -> str:
        """Deterministic UUID, so re-ingesting identical text upserts instead of duplicating."""
        digest = hashlib.sha256(self.content.encode()).hexdigest()[:16]
        key = f"{self.specialty}|{self.source_title}|{self.page_number}|{self.chunk_index}|{digest}"
        return str(uuid.uuid5(_CHUNK_NAMESPACE, key))

    @property
    def embedding_text(self) -> str:
        """Text sent to the embedding model: section heading (if any) + content."""
        heading = self.metadata.get("section_heading")
        return f"{heading}\n\n{self.content}" if heading else self.content

    def with_embedding(self, vector: Sequence[float]) -> ChunkDraft:
        return replace(self, embedding=tuple(float(x) for x in vector))


def classify_heading(heading: str) -> SectionType | None:
    """Map a heading to a SectionType by clinical keywords, or None if nothing matches."""
    for section, pattern in _SECTION_RULES:
        if pattern.search(heading):
            return section
    return None


def detect_heading(line: str) -> tuple[str, bool] | None:
    """Return (heading_text, is_strong) if `line` looks like a heading, else None."""
    s = line.strip()
    if not s:
        return None
    for pattern in (_MD_HEADING, _BOLD_HEADING):
        if m := pattern.match(s):
            return m.group(1).strip().rstrip(":").strip(), True
    if len(s) > _MAX_HEADING_CHARS or len(s.split()) > _MAX_HEADING_WORDS:
        return None
    if s.isupper() and sum(c.isalpha() for c in s) >= 3 and not s.endswith("."):
        return s.rstrip(":").strip(), True
    if s.endswith(":"):
        return s[:-1].strip(), False
    if (m := _NUMBERED.match(s)) and not s.endswith("."):
        return m.group(1).strip(), False
    return None


def _hard_split(text: str, limit: int) -> list[str]:
    """Split at word boundaries; slice words longer than `limit`."""
    out: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > limit:
            if current:
                out.append(current)
                current = ""
            out.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= limit:
            current = candidate
        else:
            out.append(current)
            current = word
    if current:
        out.append(current)
    return out


def _split_long(paragraph: str, limit: int) -> list[str]:
    """Split one paragraph into pieces of at most `limit` chars, at sentences then words."""
    if len(paragraph) <= limit:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for sentence in (s.strip() for s in _SENTENCE_BREAK.split(paragraph)):
        if not sentence:
            continue
        for part in _hard_split(sentence, limit) if len(sentence) > limit else [sentence]:
            candidate = f"{current} {part}" if current else part
            if len(candidate) <= limit:
                current = candidate
            else:
                pieces.append(current)
                current = part
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, n: int) -> str:
    """Last <= n chars of `text`, starting at a word boundary."""
    if n <= 0:
        return ""
    if len(text) <= n:
        return text.strip()
    tail = text[-n:]
    if not text[-n - 1].isspace():
        cut = re.search(r"\s", tail)
        tail = tail[cut.end():] if cut else tail
    return tail.strip()


def split_text(paragraphs: Sequence[str], *, max_chars: int = 1200, overlap_chars: int = 150) -> list[str]:
    """Pack paragraphs into chunks of at most `max_chars`, with overlap between chunks."""
    _validate_sizes(max_chars, overlap_chars)
    separator = "\n\n"
    unit_limit = max_chars - (overlap_chars + len(separator) if overlap_chars else 0)

    units = [u for p in paragraphs if p.strip() for u in _split_long(p.strip(), unit_limit)]
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}{separator}{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        tail = _tail(current, overlap_chars)
        current = f"{tail}{separator}{unit}" if tail else unit
    if current:
        chunks.append(current)
    return chunks


def _validate_sizes(max_chars: int, overlap_chars: int) -> None:
    if max_chars < 200:
        raise ValueError("max_chars must be >= 200")
    if overlap_chars < 0 or overlap_chars > max_chars // 2:
        raise ValueError("overlap_chars must be between 0 and max_chars // 2")


def chunk_pages(
    pages: Sequence[ParsedPage],
    *,
    specialty: str,
    source_title: str,
    max_chars: int = 1200,
    overlap_chars: int = 150,
    base_metadata: Mapping[str, Any] | None = None,
) -> list[ChunkDraft]:
    """Convert parsed pages into section-tagged chunks."""
    if not _SPECIALTY_PATTERN.fullmatch(specialty):
        raise ValueError(f"specialty must be snake_case (got {specialty!r})")
    if not source_title.strip():
        raise ValueError("source_title must not be empty")
    _validate_sizes(max_chars, overlap_chars)

    drafts: list[ChunkDraft] = []
    section: SectionType = "general"
    heading: str | None = None

    def flush(page_number: int, paragraphs: list[str]) -> None:
        for text in split_text(paragraphs, max_chars=max_chars, overlap_chars=overlap_chars):
            drafts.append(
                ChunkDraft(
                    specialty=specialty,
                    source_title=source_title.strip(),
                    page_number=page_number,
                    section_type=section,
                    content=text,
                    chunk_index=len(drafts),
                    metadata={**(base_metadata or {}), "section_heading": heading, "chunk_index": len(drafts)},
                )
            )

    for page in sorted(pages, key=lambda p: p.page_number):
        paragraphs: list[str] = []
        lines: list[str] = []
        for raw in page.text.split("\n") + [""]:
            found = detect_heading(raw)
            target = classify_heading(found[0]) if found else None
            if found and (found[1] or target is not None):
                if lines:
                    paragraphs.append("\n".join(lines))
                    lines = []
                flush(page.page_number, paragraphs)
                paragraphs = []
                heading, section = found[0], target or "general"
            elif raw.strip():
                lines.append(raw.strip())
            elif lines:
                paragraphs.append("\n".join(lines))
                lines = []
        flush(page.page_number, paragraphs)

    return drafts

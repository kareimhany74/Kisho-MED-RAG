"""Embed chunks with Gemini and upsert them into `public.medical_chunks`.

CLI (from the project root):
    uv run python -m ingestion.embed_and_upsert --pdf path/to/book.pdf \\
        --specialty some_specialty --source-title "Book Title, 2nd ed." [--dry-run] [--replace] [--start-from 0]

--dry-run parses and chunks only, prints stats, and never touches Gemini or Supabase.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from google.genai import types
from google.genai.errors import ClientError

from ingestion.chunker import ChunkDraft, chunk_pages
from ingestion.pdf_parser import parse_pdf

__all__ = [
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "embed_texts",
    "embed_chunks",
    "upsert_chunks",
    "delete_source",
    "ingest_pdf",
    "main",
]

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768  # must match `medical_chunks.embedding vector(768)`
MAX_EMBED_BATCH = 25
TABLE = "medical_chunks"


def _embed_batch_with_retry(
    client: Any,
    *,
    model: str,
    batch: list[str],
    config: types.EmbedContentConfig,
    max_retries: int = 8,
) -> Any:
    for attempt in range(max_retries):
        try:
            return client.models.embed_content(model=model, contents=batch, config=config)
        except ClientError as exc:
            if getattr(exc, "code", None) == 429 and attempt < max_retries - 1:
                wait = min(65, 15 * (attempt + 1))
                print(f"  [429 rate limit] waiting {wait}s before retry ({attempt + 1}/{max_retries})...", flush=True)
                time.sleep(wait)
                continue
            raise


def embed_texts(
    texts: Sequence[str],
    *,
    client: Any,
    model: str = EMBEDDING_MODEL,
    output_dim: int = EMBEDDING_DIM,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = MAX_EMBED_BATCH,
) -> list[list[float]]:
    """Embed `texts` and return one L2-normalised 768-d vector per text.

    gemini-embedding-001 returns 3072-d vectors by default; truncated outputs
    (768) are not unit-length, so every vector is normalised here. Use
    task_type="RETRIEVAL_QUERY" for search queries.
    Raises ValueError on empty input, wrong dimensions, or zero/non-finite vectors.
    """
    if output_dim != EMBEDDING_DIM:
        raise ValueError(f"output_dim must be {EMBEDDING_DIM} to match the database schema")
    if not 1 <= batch_size <= MAX_EMBED_BATCH:
        raise ValueError(f"batch_size must be between 1 and {MAX_EMBED_BATCH}")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("texts must be non-empty strings")

    config = types.EmbedContentConfig(output_dimensionality=output_dim, task_type=task_type)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        response = _embed_batch_with_retry(client, model=model, batch=batch, config=config)
        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise ValueError(f"Expected {len(batch)} embeddings, got {len(embeddings)}")
        for embedding in embeddings:
            arr = np.asarray(embedding.values, dtype=np.float64)
            if arr.shape != (output_dim,):
                raise ValueError(f"Expected a {output_dim}-d embedding, got shape {arr.shape}")
            norm = float(np.linalg.norm(arr))
            if not np.isfinite(norm) or norm == 0.0:
                raise ValueError("Embedding has zero or non-finite norm")
            vectors.append((arr / norm).tolist())
    return vectors


def embed_chunks(chunks: Sequence[ChunkDraft], *, client: Any) -> list[ChunkDraft]:
    """Return copies of `chunks` with document embeddings attached."""
    vectors = embed_texts([c.embedding_text for c in chunks], client=client)
    return [c.with_embedding(v) for c, v in zip(chunks, vectors, strict=True)]


def _to_row(chunk: ChunkDraft) -> dict[str, Any]:
    if chunk.embedding is None or len(chunk.embedding) != EMBEDDING_DIM:
        raise ValueError(f"Chunk {chunk.chunk_id} has no {EMBEDDING_DIM}-d embedding")
    return {
        "id": chunk.chunk_id,
        "specialty": chunk.specialty,
        "source_title": chunk.source_title,
        "page_number": chunk.page_number,
        "section_type": chunk.section_type,
        "content": chunk.content,
        "metadata": dict(chunk.metadata),
        "embedding": list(chunk.embedding),
        # `fts` and `created_at` are generated/defaulted by Postgres.
    }


def upsert_chunks(chunks: Sequence[ChunkDraft], *, supabase_client: Any, batch_size: int = 50) -> int:
    """Upsert embedded chunks on `id` (deterministic), in batches. Returns rows sent."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    rows = [_to_row(c) for c in chunks]  # validate everything before writing anything
    for start in range(0, len(rows), batch_size):
        supabase_client.table(TABLE).upsert(rows[start : start + batch_size], on_conflict="id").execute()
    return len(rows)


def delete_source(*, supabase_client: Any, specialty: str, source_title: str) -> None:
    """Delete all chunks for one (specialty, source_title), e.g. before re-ingesting a new edition."""
    supabase_client.table(TABLE).delete().eq("specialty", specialty).eq("source_title", source_title).execute()


def _stats(pages_count: int, chunks: Sequence[ChunkDraft]) -> dict[str, Any]:
    lengths = [len(c.content) for c in chunks]
    return {
        "pages_with_text": pages_count,
        "chunks": len(chunks),
        "by_section_type": dict(sorted(Counter(c.section_type for c in chunks).items())),
        "chars": {
            "min": min(lengths, default=0),
            "mean": round(statistics.fmean(lengths), 1) if lengths else 0,
            "max": max(lengths, default=0),
        },
    }


def ingest_pdf(
    pdf: str | Path,
    *,
    specialty: str,
    source_title: str,
    dry_run: bool = False,
    replace: bool = False,
    max_chars: int = 1200,
    overlap_chars: int = 150,
    start_from: int = 0,
    genai_client: Any = None,
    supabase_client: Any = None,
) -> dict[str, Any]:
    """Parse -> chunk -> (embed -> upsert in streaming batches). Returns stats."""
    pages = parse_pdf(pdf)
    chunks = chunk_pages(
        pages,
        specialty=specialty,
        source_title=source_title,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        base_metadata={"source_file": Path(pdf).name},
    )
    stats = _stats(len(pages), chunks)
    if dry_run or not chunks:
        stats["upserted"] = 0
        return stats

    from ingestion.clients import get_genai_client, get_supabase_client

    genai_client = genai_client or get_genai_client()
    supabase_client = supabase_client or get_supabase_client()
    if replace:
        delete_source(supabase_client=supabase_client, specialty=specialty, source_title=source_title)

    total = len(chunks)
    total_upserted = 0
    for start in range(start_from, total, MAX_EMBED_BATCH):
        chunk_batch = chunks[start : start + MAX_EMBED_BATCH]
        embedded_batch = embed_chunks(chunk_batch, client=genai_client)
        total_upserted += upsert_chunks(embedded_batch, supabase_client=supabase_client)
        print(f"  progress: {start + len(chunk_batch)}/{total} chunks embedded & upserted", flush=True)
        if start + MAX_EMBED_BATCH < total:
            time.sleep(1.0)

    stats["upserted"] = total_upserted
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a PDF into medical_chunks.")
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--specialty", required=True, help="snake_case; must match the SpecialtySpec name")
    parser.add_argument("--source-title", required=True)
    parser.add_argument("--dry-run", action="store_true", help="parse + chunk only; no Gemini/Supabase calls")
    parser.add_argument("--replace", action="store_true", help="delete existing rows for this source first")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-chars", type=int, default=150)
    parser.add_argument("--start-from", type=int, default=0, help="chunk index to resume from")
    args = parser.parse_args(argv)

    if not args.dry_run:
        from dotenv import load_dotenv

        load_dotenv()

    stats = ingest_pdf(
        args.pdf,
        specialty=args.specialty,
        source_title=args.source_title,
        dry_run=args.dry_run,
        replace=args.replace,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        start_from=args.start_from,
    )
    print(json.dumps({"dry_run": args.dry_run, **stats}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
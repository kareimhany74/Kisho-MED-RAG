"""Plug-and-play specialty MCP server template.

To add a specialty, run this module with a different SPECIALTY_NAME (or copy
the package) and register a matching `SpecialtySpec` in the orchestrator.

Run from the project root:
    SPECIALTY_NAME=<snake_case_name> uv run python -m mcp_servers.specialty_template.server

SPECIALTY_NAME must equal the `medical_chunks.specialty` value this server
searches and the `SpecialtySpec.name` it is registered under.
Requires GEMINI_API_KEY, SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY at call time
(read from the environment / .env when run as a script, never at import).
"""

from __future__ import annotations

import os
import re
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field

from ingestion.clients import get_genai_client, get_supabase_client
from ingestion.embed_and_upsert import embed_texts
from orchestrator.schemas import KnowledgeHit, SectionType

__all__ = [
    "SPECIALTY_NAME",
    "SearchRequest",
    "KnowledgeHit",
    "mcp",
    "search_specialty_knowledge",
    "HYBRID_SEARCH_RPC",
]

DEFAULT_SPECIALTY_NAME = "template_specialty"
HYBRID_SEARCH_RPC = "hybrid_search_medical_chunks"
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def _load_specialty_name() -> str:
    name = os.environ.get("SPECIALTY_NAME", DEFAULT_SPECIALTY_NAME).strip()
    if not _NAME_PATTERN.fullmatch(name):
        raise ValueError(f"SPECIALTY_NAME must be snake_case (got {name!r})")
    return name


SPECIALTY_NAME = _load_specialty_name()

TOP_K_MIN, TOP_K_MAX = 1, 20


class SearchRequest(BaseModel):
    """Validated input to `search_specialty_knowledge`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    section_type: SectionType | None = None
    top_k: int = Field(default=5, ge=TOP_K_MIN, le=TOP_K_MAX)


mcp = FastMCP(f"{SPECIALTY_NAME}_mcp")


def _row_to_hit(row: dict[str, Any]) -> KnowledgeHit:
    return KnowledgeHit(
        chunk_id=str(row["id"]),
        source_title=row["source_title"],
        page_number=row.get("page_number"),
        section_type=row["section_type"],
        content=row["content"],
        score=float(row["score"]),
        metadata=row.get("metadata") or {},
    )


@mcp.tool()
def search_specialty_knowledge(
    query: Annotated[str, Field(min_length=1, max_length=2000, description="Clinical question or keywords.")],
    section_type: Annotated[
        SectionType | None,
        Field(description="Restrict results to one section type; omit to search all sections."),
    ] = None,
    top_k: Annotated[int, Field(ge=TOP_K_MIN, le=TOP_K_MAX, description="Number of chunks to return.")] = 5,
) -> list[dict]:
    """Search this specialty's knowledge base (hybrid full-text + vector search).

    Use to retrieve citable source chunks for history questions, red flags,
    differential diagnosis, workup or management within this specialty.

    Returns up to `top_k` dicts matching `KnowledgeHit`, best first:
    chunk_id, source_title, page_number, section_type, content, score, metadata.
    An empty list means nothing relevant was found; do not answer without citations.
    """
    request = SearchRequest(query=query, section_type=section_type, top_k=top_k)

    [query_embedding] = embed_texts(
        [request.query], client=get_genai_client(), task_type="RETRIEVAL_QUERY"
    )
    response = (
        get_supabase_client()
        .rpc(
            HYBRID_SEARCH_RPC,
            {
                "query_text": request.query,
                "query_embedding": query_embedding,
                "p_specialty": SPECIALTY_NAME,
                "p_section_type": request.section_type,
                "match_count": request.top_k,
            },
        )
        .execute()
    )
    return [_row_to_hit(row).model_dump(mode="json") for row in (response.data or [])]


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    mcp.run()

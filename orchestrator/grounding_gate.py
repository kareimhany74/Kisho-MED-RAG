"""Deterministic grounding gate: every citation must point at a chunk that was actually retrieved.

No LLM, no network. Checks:
1. Every `chunk_id` cited in `response.citations` or in any `DDxItem.citations`
   is in `retrieved_chunks` (otherwise -> `unverified_chunk_ids`).
2. Every DDx citation also appears in `response.citations`
   (otherwise -> `missing_top_level_citations`).
3. A non-empty DDx with no retrieved chunks fails outright.
4. A citation's `source_title`, `page_number` and `section_type` must match the
   retrieved chunk with that id, so a real id cannot carry an invented page.

Scope: this verifies that citations are real and consistent. It does not check
that the cited text actually supports each claim (that needs semantic review),
and free-text fields such as `summary`, `red_flag_alerts` and
`recommended_workup` carry no citations to verify.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.schemas import Citation, GroundedResponse, KnowledgeHit

__all__ = ["GroundingReport", "GroundingError", "verify_grounded_response", "enforce_grounding"]


class GroundingReport(BaseModel):
    """Outcome of the grounding check. `passed` is True only when every list is empty."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    unverified_chunk_ids: list[str] = Field(default_factory=list)
    missing_top_level_citations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class GroundingError(ValueError):
    """Raised by `enforce_grounding` when a response is not fully grounded."""

    def __init__(self, report: GroundingReport):
        self.report = report
        super().__init__("Response failed grounding: " + "; ".join(report.errors))


def _unique(ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def _mismatches(citation: Citation, chunk: KnowledgeHit) -> list[str]:
    fields = ("source_title", "page_number", "section_type")
    return [
        f"citation {citation.chunk_id} has {name}={getattr(citation, name)!r} "
        f"but the retrieved chunk has {getattr(chunk, name)!r}"
        for name in fields
        if getattr(citation, name) != getattr(chunk, name)
    ]


def verify_grounded_response(
    response: GroundedResponse,
    retrieved_chunks: Sequence[KnowledgeHit],
) -> GroundingReport:
    """Check every citation in `response` against `retrieved_chunks`. Never raises."""
    chunks = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    top_level_ids = {c.chunk_id for c in response.citations}
    ddx_citations = [(item.condition, c) for item in response.ddx for c in item.citations]
    errors: list[str] = []

    if response.ddx and not retrieved_chunks:
        errors.append(
            f"DDx has {len(response.ddx)} item(s) but no chunks were retrieved; "
            "a differential cannot be grounded without sources"
        )

    all_citations = list(response.citations) + [c for _, c in ddx_citations]
    unverified = _unique(c.chunk_id for c in all_citations if c.chunk_id not in chunks)
    if unverified:
        errors.append(f"{len(unverified)} cited chunk id(s) were not retrieved: {', '.join(unverified)}")

    missing_top = _unique(c.chunk_id for _, c in ddx_citations if c.chunk_id not in top_level_ids)
    for condition, citation in ddx_citations:
        if citation.chunk_id in missing_top:
            errors.append(f"DDx item {condition!r} cites {citation.chunk_id}, which is missing from response.citations")

    for citation in all_citations:
        if (chunk := chunks.get(citation.chunk_id)) is not None:
            errors.extend(_mismatches(citation, chunk))

    errors = _unique(errors)
    return GroundingReport(
        passed=not (unverified or missing_top or errors),
        unverified_chunk_ids=unverified,
        missing_top_level_citations=missing_top,
        errors=errors,
    )


def enforce_grounding(
    response: GroundedResponse,
    retrieved_chunks: Sequence[KnowledgeHit],
) -> GroundedResponse:
    """Return `response` unchanged if grounded; otherwise raise `GroundingError` (with `.report`)."""
    report = verify_grounded_response(response, retrieved_chunks)
    if not report.passed:
        raise GroundingError(report)
    return response

"""Core typed contracts for med-copilot.

These models are the single source of truth for data passed between the
orchestrator, MCP servers and the API layer. They contain no I/O and no
specialty-specific logic.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "SectionType",
    "SECTION_TYPES",
    "RouteMode",
    "ROUTE_MODES",
    "Sex",
    "Priority",
    "PatientState",
    "RouterDecision",
    "Citation",
    "KnowledgeHit",
    "DDxItem",
    "GroundedResponse",
]

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

SectionType = Literal[
    "history_questions",
    "red_flags",
    "ddx",
    "workup",
    "management",
    "general",
]
"""Chunk section types. Must match the CHECK constraint on `medical_chunks.section_type`."""

SECTION_TYPES: tuple[str, ...] = get_args(SectionType)

RouteMode = Literal["rag_only", "ml_only", "calc_needed", "hybrid", "intake_needed"]
"""How the orchestrator fulfils a query.

- ``rag_only``: answer from retrieved knowledge chunks.
- ``ml_only``: answer from an ML predictor tool.
- ``calc_needed``: run one or more clinical calculators.
- ``hybrid``: combine retrieval with ML and/or calculator tools.
- ``intake_needed``: too little patient data; ask follow-up questions first.
"""

ROUTE_MODES: tuple[str, ...] = get_args(RouteMode)

Sex = Literal["male", "female", "other", "unknown"]
Priority = Literal["critical", "high", "moderate", "low"]

NonEmptyStr = Annotated[str, Field(min_length=1)]


class _Base(BaseModel):
    """Shared config: reject unknown keys, trim strings, re-validate on assignment."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


# ---------------------------------------------------------------------------
# Patient state
# ---------------------------------------------------------------------------


class PatientState(_Base):
    """Structured clinical picture accumulated across a session.

    Persisted as JSON in `patient_sessions.state`. Every field is optional or
    defaults to empty, so a state can be built up incrementally during intake.
    """

    age: int | None = Field(default=None, ge=0, le=130, description="Age in years.")
    sex: Sex | None = None
    chief_complaint: str | None = None
    vitals: dict[str, int | float | str] = Field(
        default_factory=dict,
        description='Free-form vitals, e.g. {"hr": 112, "bp": "90/60", "temp_c": 38.4}.',
    )
    labs: dict[str, int | float | str] = Field(
        default_factory=dict,
        description="Lab values, e.g. {'sodium': 138, 'bun_mg_dl': 22}.",
    )
    past_medical_history: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    positives: list[str] = Field(default_factory=list, description="Positive findings/symptoms.")
    pertinent_negatives: list[str] = Field(default_factory=list)
    detected_red_flags: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Information still needed before a safe recommendation can be made.",
    )


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


class RouterDecision(_Base):
    """Output of the orchestrator's routing step.

    Specialty names are plain strings resolved against `SpecialtyRegistry`
    at runtime; this model deliberately knows no specialty names.
    """

    primary_specialty: NonEmptyStr
    secondary_specialty: str | None = Field(
        default=None,
        description="Optional second registered specialty when the case genuinely spans two.",
    )
    confidence: float = Field(ge=0.0, le=1.0)
    route_mode: RouteMode
    requested_calculators: list[str] = Field(default_factory=list)
    reasoning: NonEmptyStr = Field(description="Brief justification for the routing choice.")


# ---------------------------------------------------------------------------
# Grounded output
# ---------------------------------------------------------------------------


class Citation(_Base):
    """Pointer to a single `medical_chunks` row backing a claim."""

    chunk_id: str = Field(description="`medical_chunks.id` as a canonical lowercase UUID string.")
    source_title: NonEmptyStr
    page_number: int | None = Field(default=None, ge=1)
    section_type: SectionType

    @field_validator("chunk_id")
    @classmethod
    def _validate_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except ValueError as exc:
            raise ValueError("chunk_id must be a valid UUID string") from exc


class KnowledgeHit(Citation):
    """One retrieval result: a `Citation` plus the chunk text, its fused (RRF) score,
    and chunk metadata (e.g. ``section_heading``)."""

    content: NonEmptyStr
    score: float = Field(description="Hybrid (FTS + vector) RRF relevance score; higher is better.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Chunk metadata from `medical_chunks.metadata`, e.g. section_heading.",
    )


class DDxItem(_Base):
    """One differential diagnosis. Must cite at least one retrieved chunk."""

    condition: NonEmptyStr
    priority: Priority
    supporting_evidence: list[str]
    citations: list[Citation] = Field(min_length=1)


class GroundedResponse(_Base):
    """Final answer returned to the user. All clinical content must be citable."""

    summary: NonEmptyStr
    follow_up_questions: list[str] = Field(default_factory=list)
    red_flag_alerts: list[str] = Field(default_factory=list)
    ddx: list[DDxItem] = Field(default_factory=list)
    recommended_workup: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)

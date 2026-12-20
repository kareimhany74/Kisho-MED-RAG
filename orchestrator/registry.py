"""Plug-and-play specialty registry.

Specialties are registered at startup (e.g. from config or by each MCP server
package). Nothing is registered by default, so the core makes no assumption
about which specialties exist.

Example (not executed)::

    registry = SpecialtyRegistry()
    registry.register(
        SpecialtySpec(
            name="example_specialty",
            display_name="Example Specialty",
            description="What this specialty covers and when to route to it.",
            mcp_server_name="example_specialty_mcp",
            keywords=["keyword one", "keyword two"],
        )
    )
"""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["SpecialtySpec", "SpecialtyRegistry", "DuplicateSpecialtyError"]


class DuplicateSpecialtyError(ValueError):
    """Raised when registering a specialty whose `name` already exists."""


class SpecialtySpec(BaseModel):
    """Declarative description of one specialty MCP server."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]*$",
        description="Stable snake_case id; matches `medical_chunks.specialty` and router output.",
    )
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1, description="Scope, written for the router LLM.")
    mcp_server_name: str = Field(min_length=1)
    enabled: bool = True
    keywords: tuple[str, ...] = Field(default=(), description="Routing hints.")


class SpecialtyRegistry:
    """In-memory registry of specialties, keyed by `SpecialtySpec.name`."""

    def __init__(self) -> None:
        self._specs: dict[str, SpecialtySpec] = {}

    def register(self, spec: SpecialtySpec, *, replace: bool = False) -> None:
        """Add a specialty. Raises `DuplicateSpecialtyError` unless `replace=True`."""
        if spec.name in self._specs and not replace:
            raise DuplicateSpecialtyError(f"Specialty '{spec.name}' is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> SpecialtySpec | None:
        """Return the spec for `name`, or None if it is not registered."""
        return self._specs.get(name)

    def list_enabled(self) -> list[SpecialtySpec]:
        """Enabled specs, sorted by name for deterministic prompts."""
        return sorted((s for s in self._specs.values() if s.enabled), key=lambda s: s.name)

    def to_router_prompt_context(self) -> str:
        """Render enabled specialties as a block the router LLM can choose from.

        The router must return one of the listed `name` values verbatim.
        """
        enabled = self.list_enabled()
        if not enabled:
            return "AVAILABLE SPECIALTIES: none are enabled."

        lines = ["AVAILABLE SPECIALTIES (use the `name` value exactly):"]
        for spec in enabled:
            lines.append(f"- name: {spec.name}")
            lines.append(f"  display_name: {spec.display_name}")
            lines.append(f"  description: {spec.description}")
            if spec.keywords:
                lines.append(f"  keywords: {', '.join(spec.keywords)}")
        return "\n".join(lines)

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[SpecialtySpec]:
        return iter(self._specs.values())

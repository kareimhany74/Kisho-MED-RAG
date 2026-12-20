"""Unit tests for core schemas and the specialty registry (no I/O)."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from orchestrator.registry import DuplicateSpecialtyError, SpecialtyRegistry, SpecialtySpec
from orchestrator.schemas import (
    SECTION_TYPES,
    Citation,
    DDxItem,
    GroundedResponse,
    PatientState,
    RouterDecision,
)

SCHEMA_SQL = Path(__file__).resolve().parents[1] / "db" / "schema.sql"


def _citation(**overrides) -> dict:
    data = {
        "chunk_id": str(uuid.uuid4()),
        "source_title": "Test Source",
        "page_number": 12,
        "section_type": "ddx",
    }
    data.update(overrides)
    return data


def _spec(name: str = "spec_a", **overrides) -> SpecialtySpec:
    data = {
        "name": name,
        "display_name": name.replace("_", " ").title(),
        "description": f"Test specialty {name}.",
        "mcp_server_name": f"{name}_mcp",
    }
    data.update(overrides)
    return SpecialtySpec.model_validate(data)


# --- SectionType -----------------------------------------------------------


def test_section_types_match_db_check_constraint():
    sql = SCHEMA_SQL.read_text()
    block = re.search(r"section_type\s+in\s*\((.*?)\)", sql, re.S | re.I)
    assert block, "CHECK constraint not found in schema.sql"
    db_values = re.findall(r"'([a-z_]+)'", block.group(1))
    assert tuple(db_values) == SECTION_TYPES


# --- PatientState ----------------------------------------------------------


def test_patient_state_defaults_are_empty_and_independent():
    a, b = PatientState(), PatientState()
    assert a.age is None and a.vitals == {} and a.positives == []
    a.positives.append("fever")
    assert b.positives == []


def test_patient_state_valid():
    state = PatientState.model_validate(
        {
            "age": 34,
            "sex": "female",
            "chief_complaint": "  abdominal pain  ",
            "vitals": {"hr": 112, "temp_c": 38.4, "bp": "90/60"},
            "allergies": ["penicillin"],
        }
    )
    assert state.chief_complaint == "abdominal pain"
    assert state.vitals == {"hr": 112, "temp_c": 38.4, "bp": "90/60"}


@pytest.mark.parametrize("age", [-1, 131])
def test_patient_state_rejects_out_of_range_age(age):
    with pytest.raises(ValidationError):
        PatientState(age=age)


def test_patient_state_rejects_bad_sex_and_unknown_fields():
    with pytest.raises(ValidationError):
        PatientState.model_validate({"sex": "f"})
    with pytest.raises(ValidationError):
        PatientState.model_validate({"weight": 70})


def test_patient_state_validates_on_assignment():
    state = PatientState()
    with pytest.raises(ValidationError):
        state.age = 200


# --- RouterDecision --------------------------------------------------------


def _decision(**overrides) -> dict:
    data = {
        "primary_specialty": "spec_a",
        "confidence": 0.8,
        "route_mode": "rag_only",
        "reasoning": "Test routing.",
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_router_decision_accepts_confidence_bounds(confidence):
    assert RouterDecision.model_validate(_decision(confidence=confidence)).confidence == confidence


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_router_decision_rejects_confidence_out_of_bounds(confidence):
    with pytest.raises(ValidationError):
        RouterDecision.model_validate(_decision(confidence=confidence))


def test_router_decision_rejects_unknown_route_mode():
    with pytest.raises(ValidationError):
        RouterDecision.model_validate(_decision(route_mode="web_search"))


# --- Citation / DDxItem / GroundedResponse --------------------------------


def test_citation_normalizes_uuid_and_rejects_garbage():
    raw = uuid.uuid4()
    assert Citation.model_validate(_citation(chunk_id=str(raw).upper())).chunk_id == str(raw)
    with pytest.raises(ValidationError):
        Citation.model_validate(_citation(chunk_id="not-a-uuid"))
    with pytest.raises(ValidationError):
        Citation.model_validate(_citation(section_type="treatment"))


def test_ddx_item_requires_at_least_one_citation():
    base = {"condition": "Condition X", "priority": "high", "supporting_evidence": ["finding"]}
    with pytest.raises(ValidationError):
        DDxItem.model_validate({**base, "citations": []})
    item = DDxItem.model_validate({**base, "citations": [_citation()]})
    assert len(item.citations) == 1


def test_grounded_response_round_trips_json():
    resp = GroundedResponse.model_validate(
        {
            "summary": "Test summary.",
            "ddx": [
                {
                    "condition": "Condition X",
                    "priority": "critical",
                    "supporting_evidence": ["finding"],
                    "citations": [_citation()],
                }
            ],
        }
    )
    assert GroundedResponse.model_validate_json(resp.model_dump_json()) == resp


# --- SpecialtyRegistry -----------------------------------------------------


def test_registry_is_empty_by_default():
    registry = SpecialtyRegistry()
    assert len(registry) == 0
    assert registry.list_enabled() == []
    assert "none are enabled" in registry.to_router_prompt_context()


def test_registry_register_and_get():
    registry = SpecialtyRegistry()
    spec = _spec("spec_a")
    registry.register(spec)
    assert registry.get("spec_a") is spec
    assert "spec_a" in registry
    assert registry.get("missing") is None


def test_registry_duplicate_handling():
    registry = SpecialtyRegistry()
    registry.register(_spec("spec_a"))
    with pytest.raises(DuplicateSpecialtyError):
        registry.register(_spec("spec_a"))
    replacement = _spec("spec_a", display_name="Replaced")
    registry.register(replacement, replace=True)
    assert registry.get("spec_a").display_name == "Replaced"
    assert len(registry) == 1


def test_registry_list_enabled_filters_and_sorts():
    registry = SpecialtyRegistry()
    registry.register(_spec("spec_c"))
    registry.register(_spec("spec_a"))
    registry.register(_spec("spec_b", enabled=False))
    assert [s.name for s in registry.list_enabled()] == ["spec_a", "spec_c"]


def test_registry_prompt_context_lists_only_enabled():
    registry = SpecialtyRegistry()
    registry.register(_spec("spec_a", keywords=["alpha", "beta"]))
    registry.register(_spec("spec_b", enabled=False))
    ctx = registry.to_router_prompt_context()
    assert "name: spec_a" in ctx and "keywords: alpha, beta" in ctx
    assert "spec_b" not in ctx


def test_specialty_spec_validation():
    with pytest.raises(ValidationError):
        _spec("Not Snake Case")
    spec = _spec("spec_a")
    with pytest.raises(ValidationError):
        spec.enabled = False  # frozen

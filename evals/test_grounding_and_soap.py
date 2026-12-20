"""Offline tests for the grounding gate, the SOAP formatter and the `labs` field."""

from __future__ import annotations

import pytest

from orchestrator.grounding_gate import (
    GroundingError,
    GroundingReport,
    enforce_grounding,
    verify_grounded_response,
)
from orchestrator.schemas import GroundedResponse, KnowledgeHit, PatientState, RouterDecision
from orchestrator.soap_formatter import DISCLAIMER, NOT_DOCUMENTED, build_soap_dict, format_soap_note
from orchestrator.state_graph import calc_node, initial_state

ID_A = "11111111-1111-4111-8111-111111111111"
ID_B = "22222222-2222-4222-8222-222222222222"
ID_FAKE = "99999999-9999-4999-8999-999999999999"

CHUNK_A = KnowledgeHit(
    chunk_id=ID_A, source_title="Book A", page_number=12, section_type="red_flags",
    content="Thunderclap onset is a red flag.", score=0.033, metadata={"section_heading": "Red Flags"},
)
CHUNK_B = KnowledgeHit(
    chunk_id=ID_B, source_title="Book B", page_number=None, section_type="ddx",
    content="Differential includes condition X and Y.", score=0.031,
)
RETRIEVED = [CHUNK_A, CHUNK_B]


def cite(chunk: KnowledgeHit, **overrides) -> dict:
    data = {
        "chunk_id": chunk.chunk_id, "source_title": chunk.source_title,
        "page_number": chunk.page_number, "section_type": chunk.section_type,
    }
    data.update(overrides)
    return data


def response(**overrides) -> GroundedResponse:
    data = {
        "summary": "Acute presentation requiring urgent evaluation.",
        "follow_up_questions": ["When exactly did it start?"],
        "red_flag_alerts": ["Thunderclap onset"],
        "ddx": [
            {"condition": "Condition Y", "priority": "moderate", "supporting_evidence": ["finding 2"],
             "citations": [cite(CHUNK_B)]},
            {"condition": "Condition X", "priority": "critical", "supporting_evidence": ["finding 1", "finding 3"],
             "citations": [cite(CHUNK_A), cite(CHUNK_B)]},
        ],
        "recommended_workup": ["Urgent imaging"],
        "citations": [cite(CHUNK_A), cite(CHUNK_B)],
    }
    data.update(overrides)
    return GroundedResponse.model_validate(data)


# ---------------------------------------------------------------------------
# verify_grounded_response
# ---------------------------------------------------------------------------


def test_passes_when_all_citations_match():
    report = verify_grounded_response(response(), RETRIEVED)
    assert report == GroundingReport(passed=True)


def test_passes_with_uppercase_ids_after_normalisation():
    upper = response(citations=[cite(CHUNK_A, chunk_id=ID_A.upper()), cite(CHUNK_B)])
    assert verify_grounded_response(upper, RETRIEVED).passed


def test_passes_for_citation_free_response_without_ddx():
    intake_only = GroundedResponse(summary="Need more information.", follow_up_questions=["Age?"])
    assert verify_grounded_response(intake_only, []).passed


def test_fails_on_fabricated_top_level_chunk_id():
    report = verify_grounded_response(
        response(citations=[cite(CHUNK_A), cite(CHUNK_B), cite(CHUNK_B, chunk_id=ID_FAKE)]), RETRIEVED
    )
    assert not report.passed
    assert report.unverified_chunk_ids == [ID_FAKE]
    assert report.missing_top_level_citations == []
    assert any("not retrieved" in e for e in report.errors)


def test_fails_on_fabricated_ddx_chunk_id():
    bad_ddx = [{"condition": "Condition Z", "priority": "high", "supporting_evidence": [],
                "citations": [cite(CHUNK_A, chunk_id=ID_FAKE)]}]
    report = verify_grounded_response(response(ddx=bad_ddx), RETRIEVED)
    assert not report.passed
    assert report.unverified_chunk_ids == [ID_FAKE]
    assert report.missing_top_level_citations == [ID_FAKE]


def test_fails_when_ddx_citation_missing_from_top_level():
    report = verify_grounded_response(response(citations=[cite(CHUNK_A)]), RETRIEVED)
    assert not report.passed
    assert report.unverified_chunk_ids == []
    assert report.missing_top_level_citations == [ID_B]
    assert sum("missing from response.citations" in e for e in report.errors) == 2  # cited by both DDx items


def test_fails_when_ddx_present_but_nothing_retrieved():
    report = verify_grounded_response(response(), [])
    assert not report.passed
    assert report.errors[0].startswith("DDx has 2 item(s) but no chunks were retrieved")
    assert set(report.unverified_chunk_ids) == {ID_A, ID_B}


@pytest.mark.parametrize(
    "override",
    [{"page_number": 99}, {"source_title": "Another Book"}, {"section_type": "management"}],
)
def test_fails_when_real_id_carries_wrong_metadata(override):
    report = verify_grounded_response(response(citations=[cite(CHUNK_A, **override), cite(CHUNK_B)]), RETRIEVED)
    assert not report.passed
    assert report.unverified_chunk_ids == [] and report.missing_top_level_citations == []
    assert any("but the retrieved chunk has" in e for e in report.errors)


def test_enforce_grounding_returns_response_when_grounded():
    resp = response()
    assert enforce_grounding(resp, RETRIEVED) is resp


def test_enforce_grounding_raises_with_report():
    with pytest.raises(GroundingError) as info:
        enforce_grounding(response(), [])
    assert isinstance(info.value, ValueError)
    assert info.value.report.passed is False
    assert "no chunks were retrieved" in str(info.value)


# ---------------------------------------------------------------------------
# format_soap_note
# ---------------------------------------------------------------------------

FULL_PATIENT = PatientState(
    age=58, sex="female", chief_complaint="sudden severe headache",
    vitals={"hr": 104, "bp": "168/95", "temp_c": 37.2},
    labs={"sodium": 138, "bun_mg_dl": 22.5},
    positives=["vomiting", "neck stiffness"], pertinent_negatives=["fever"],
    past_medical_history=["hypertension"], medications=["amlodipine"], allergies=["penicillin"],
    detected_red_flags=["thunderclap onset", "Neck stiffness with headache"],
)

CALC_RESULTS = [
    {"calculator": "calc_anion_gap", "status": "ok", "result": {
        "calculator": "anion_gap", "value": 12.0, "unit": "mEq/L", "risk_category": "normal",
        "interpretation": "AG 12 mEq/L is within the reference range (4-12)."}},
    {"calculator": "calc_curb65", "status": "missing_inputs", "missing_inputs": ["bun_mg_dl", "age"]},
]


def test_soap_full_layout_and_order():
    note = format_soap_note(FULL_PATIENT, response(), CALC_RESULTS)
    headers = ["# SOAP Note", "## Red-Flag Alerts", "## S - Subjective", "## O - Objective",
               "## A - Assessment", "## P - Plan", "## References"]
    positions = [note.index(h) for h in headers]
    assert positions == sorted(positions)  # red flags first, then S, O, A, P, references
    assert note.rstrip().endswith(f"*{DISCLAIMER}*")


def test_soap_red_flags_merged_and_deduplicated():
    note = format_soap_note(FULL_PATIENT, response(), CALC_RESULTS)
    red_block = note.split("## Red-Flag Alerts")[1].split("## S - Subjective")[0]
    assert red_block.count("> - **") == 2  # "Thunderclap onset" (case-insensitive dup) + neck stiffness
    assert "Thunderclap onset" in red_block and "Neck stiffness with headache" in red_block


def test_soap_subjective_and_objective_content():
    note = format_soap_note(FULL_PATIENT, response(), CALC_RESULTS)
    assert "**Patient:** 58-year-old, female" in note
    assert "**Chief complaint:** sudden severe headache" in note
    assert "**Pertinent negatives:** fever" in note
    assert "**Allergies:** penicillin" in note
    assert "**Vitals:** HR 104; BP 168/95; Temp (°C) 37.2" in note
    assert "**Labs:** Sodium 138; BUN (mg/dL) 22.5" in note
    assert ("- **anion_gap:** 12 mEq/L (normal) - AG 12 mEq/L is within the reference range (4-12).") in note
    assert "- **calc_curb65:** not calculated (missing_inputs: bun_mg_dl, age)" in note


def test_soap_assessment_ddx_priority_and_inline_citations():
    note = format_soap_note(FULL_PATIENT, response(), CALC_RESULTS)
    assert "1. **Condition X** - *critical* [Book A, p. 12] [Book B]" in note
    assert "2. **Condition Y** - *moderate* [Book B]" in note
    assert "   - finding 1" in note and "   - finding 3" in note


def test_soap_plan_and_unique_references():
    note = format_soap_note(FULL_PATIENT, response(), CALC_RESULTS)
    plan = note.split("## P - Plan")[1].split("## References")[0]
    assert "- Urgent imaging" in plan and "- When exactly did it start?" in plan
    refs = note.split("## References")[1].split("---")[0]
    assert refs.count("\n1. ") == 1 and refs.count("\n2. ") == 1 and "\n3. " not in refs
    assert "Book A, p. 12 - red_flags (chunk `11111111`)" in refs
    assert "Book B - ddx (chunk `22222222`)" in refs


def test_soap_minimal_patient_and_response():
    note = format_soap_note(PatientState(), GroundedResponse(summary="Insufficient information."))
    assert "## Red-Flag Alerts" not in note and "## References" not in note
    assert "Clinical calculators" not in note and "Differential diagnosis" not in note
    assert "**Patient:** Age not documented, sex not documented" in note
    assert f"**Chief complaint:** {NOT_DOCUMENTED}" in note
    assert f"**Medications:** {NOT_DOCUMENTED}" in note
    assert f"**Vitals:** {NOT_DOCUMENTED}" in note and f"**Labs:** {NOT_DOCUMENTED}" in note
    assert "## P - Plan\n\nNot documented" in note
    for header in ("## S - Subjective", "## O - Objective", "## A - Assessment", "## P - Plan"):
        assert header in note


def test_soap_escapes_markup_and_flattens_newlines():
    patient = PatientState(chief_complaint="pain <script>alert(1)</script>\n## injected header")
    note = format_soap_note(patient, GroundedResponse(summary="ok"))
    assert "<script>" not in note and "&lt;script&gt;" in note
    assert "\n## injected header" not in note


def test_soap_accepts_bare_calculator_result_dicts():
    bare = [{"calculator": "wells_pe", "value": 4.5, "unit": "points", "risk_category": "moderate",
             "interpretation": "Wells PE 4.5."}]
    note = format_soap_note(PatientState(), GroundedResponse(summary="s"), bare)
    assert "- **wells_pe:** 4.5 points (moderate) - Wells PE 4.5." in note


def test_build_soap_dict_structure():
    data = build_soap_dict(FULL_PATIENT, response(), CALC_RESULTS)
    assert set(data) == {"red_flags", "subjective", "objective", "assessment", "plan", "references"}
    assert [d["condition"] for d in data["assessment"]["ddx"]] == ["Condition X", "Condition Y"]
    assert [r["chunk_id"] for r in data["references"]] == [ID_A, ID_B]
    assert data["objective"]["calculators"][1] == {
        "calculator": "calc_curb65", "status": "missing_inputs", "problems": ["bun_mg_dl", "age"],
    }


# ---------------------------------------------------------------------------
# labs field
# ---------------------------------------------------------------------------


def test_patient_state_labs_is_optional_and_backwards_compatible():
    assert PatientState().labs == {}
    assert PatientState.model_validate({"vitals": {"hr": 80}}).labs == {}


def _anion_gap(patient: PatientState) -> dict:
    state = initial_state("q", patient)
    state["router_decision"] = RouterDecision(
        primary_specialty="spec_a", confidence=0.9, route_mode="calc_needed",
        requested_calculators=["calc_anion_gap"], reasoning="r",
    )
    return calc_node(state)["calculator_results"][0]


def test_calc_node_reads_labs_first_then_vitals():
    from_labs = _anion_gap(PatientState(labs={"sodium": 140, "chloride": 104, "bicarbonate": 24}))
    assert from_labs["status"] == "ok" and from_labs["result"]["value"] == 12.0

    mixed = _anion_gap(PatientState(labs={"sodium": 140}, vitals={"chloride": 104, "bicarbonate": 24}))
    assert mixed["result"]["value"] == 12.0  # falls back to vitals for keys not in labs

    precedence = _anion_gap(PatientState(
        labs={"sodium": 140, "chloride": 104, "bicarbonate": 24}, vitals={"sodium": 130}))
    assert precedence["result"]["inputs"]["sodium"] == 140.0  # labs win

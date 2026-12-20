"""Offline tests for the router and the LangGraph orchestration.

The router LLM, specialty search and synthesizer are fakes; calculators are
the real deterministic functions. `conftest.py` blocks network access.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from orchestrator.registry import SpecialtyRegistry, SpecialtySpec
from orchestrator.router import (
    REGISTRY_EMPTY_NOTE,
    RoutingError,
    UnknownCalculatorError,
    UnknownSpecialtyError,
    build_router_prompt,
    route_query,
)
from orchestrator.schemas import KnowledgeHit, PatientState, RouterDecision
from orchestrator.state_graph import (
    CALCULATOR_NAMES,
    CALCULATORS,
    build_copilot_graph,
    calc_node,
    initial_state,
    intake_node,
    retrieve_node,
)

# ---------------------------------------------------------------------------
# Fixtures & fakes
# ---------------------------------------------------------------------------


def _spec(name: str, enabled: bool = True) -> SpecialtySpec:
    return SpecialtySpec(
        name=name, display_name=name.upper(), description=f"Scope of {name}.",
        mcp_server_name=f"{name}_mcp", enabled=enabled, keywords=(f"{name}_kw",),
    )


@pytest.fixture
def registry() -> SpecialtyRegistry:
    reg = SpecialtyRegistry()
    for spec in (_spec("spec_a"), _spec("spec_b"), _spec("spec_c", enabled=False)):
        reg.register(spec)
    return reg


def decision(**overrides) -> dict:
    data = {
        "primary_specialty": "spec_a",
        "secondary_specialty": None,
        "confidence": 0.9,
        "route_mode": "rag_only",
        "requested_calculators": [],
        "reasoning": "Test decision.",
    }
    data.update(overrides)
    return data


class FakeLLM:
    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def __call__(self, prompt: str):
        self.prompts.append(prompt)
        return self.outputs[min(len(self.prompts), len(self.outputs)) - 1]


def hit(chunk_n: int, score: float, specialty_tag: str = "a") -> dict:
    return {
        "chunk_id": f"00000000-0000-4000-8000-{chunk_n:012d}", "source_title": f"Book {specialty_tag}",
        "page_number": chunk_n, "section_type": "ddx", "content": f"Chunk {chunk_n}.", "score": score,
        "metadata": {"section_heading": "Differential Diagnosis"},
    }


class FakeSearch:
    def __init__(self, by_specialty=None, fail_for=()):
        self.by_specialty, self.fail_for, self.calls = by_specialty or {}, set(fail_for), []

    def __call__(self, *, specialty, query, section_type, top_k):
        self.calls.append({"specialty": specialty, "query": query, "section_type": section_type, "top_k": top_k})
        if specialty in self.fail_for:
            raise ConnectionError("search backend unavailable")
        return self.by_specialty.get(specialty, [])


class FakeSynth:
    def __init__(self, text: str = "Draft answer."):
        self.text, self.calls = text, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.text


def run(graph, message="Test question", patient=None):
    """Return (visited node names in order, final state)."""
    visited, state = [], None
    for update in graph.stream(initial_state(message, patient), stream_mode="updates"):
        visited.extend(update)
    state = graph.invoke(initial_state(message, patient))
    return visited, state


# ---------------------------------------------------------------------------
# build_router_prompt
# ---------------------------------------------------------------------------


def test_prompt_lists_enabled_specialties_and_calculators(registry):
    prompt = build_router_prompt(
        "Patient with cough", PatientState(age=70, chief_complaint="cough"), registry, list(CALCULATOR_NAMES)
    )
    assert "name: spec_a" in prompt and "name: spec_b" in prompt
    assert "spec_c" not in prompt  # disabled
    for name in CALCULATOR_NAMES:
        assert f"- {name}" in prompt
    assert "<user_message>\nPatient with cough\n</user_message>" in prompt
    assert '"age":70' in prompt
    for mode in ("intake_needed", "rag_only", "calc_needed", "hybrid", "ml_only"):
        assert mode in prompt


def test_prompt_with_no_calculators_or_specialties():
    prompt = build_router_prompt("q", PatientState(), SpecialtyRegistry(), [])
    assert "none are enabled" in prompt and "(none available)" in prompt


# ---------------------------------------------------------------------------
# route_query
# ---------------------------------------------------------------------------


def test_route_query_accepts_dict_and_fenced_json(registry):
    d1 = route_query("q", PatientState(), registry, CALCULATOR_NAMES, llm_callable=FakeLLM(decision()))
    fenced = '```json\n{"primary_specialty": "spec_b", "confidence": 0.7, "route_mode": "calc_needed", ' \
             '"requested_calculators": ["calc_curb65"], "reasoning": "r"}\n```'
    d2 = route_query("q", PatientState(), registry, CALCULATOR_NAMES, llm_callable=FakeLLM(fenced))
    assert isinstance(d1, RouterDecision) and d1.primary_specialty == "spec_a"
    assert (d2.primary_specialty, d2.route_mode, d2.requested_calculators) == ("spec_b", "calc_needed", ["calc_curb65"])


@pytest.mark.parametrize(
    "bad",
    [
        decision(primary_specialty="unknown_specialty"),
        decision(primary_specialty="spec_c"),           # disabled
        decision(secondary_specialty="unknown_specialty"),
    ],
)
def test_route_query_rejects_unknown_specialty(registry, bad):
    llm = FakeLLM(bad)
    with pytest.raises(UnknownSpecialtyError):
        route_query("q", PatientState(), registry, CALCULATOR_NAMES, llm_callable=llm)
    assert len(llm.prompts) == 2  # one retry with feedback


def test_route_query_rejects_unknown_calculator(registry):
    with pytest.raises(UnknownCalculatorError, match="calc_made_up"):
        route_query("q", PatientState(), registry, CALCULATOR_NAMES,
                    llm_callable=FakeLLM(decision(route_mode="calc_needed", requested_calculators=["calc_made_up"])))


@pytest.mark.parametrize(
    "bad",
    [
        decision(confidence=1.5),
        decision(route_mode="web_search"),
        decision(route_mode="calc_needed", requested_calculators=[]),
        "not json at all",
        {"primary_specialty": "spec_a"},
    ],
)
def test_route_query_rejects_invalid_output(registry, bad):
    with pytest.raises(RoutingError):
        route_query("q", PatientState(), registry, CALCULATOR_NAMES, llm_callable=FakeLLM(bad))


def test_route_query_retries_once_with_error_feedback(registry):
    llm = FakeLLM("{broken", decision(route_mode="hybrid", requested_calculators=["calc_anion_gap"]))
    result = route_query("q", PatientState(), registry, CALCULATOR_NAMES, llm_callable=llm)
    assert result.route_mode == "hybrid"
    assert "PREVIOUS ANSWER WAS INVALID" not in llm.prompts[0]
    assert "PREVIOUS ANSWER WAS INVALID" in llm.prompts[1]


def test_route_query_normalises_decision(registry):
    out = route_query("q", PatientState(), registry, CALCULATOR_NAMES, llm_callable=FakeLLM(decision(
        secondary_specialty="spec_a", route_mode="calc_needed",
        requested_calculators=["calc_curb65", "calc_curb65", "calc_anion_gap"])))
    assert out.secondary_specialty is None
    assert out.requested_calculators == ["calc_curb65", "calc_anion_gap"]


def test_route_query_empty_registry_falls_back_with_explicit_reasoning():
    out = route_query("q", PatientState(), SpecialtyRegistry(), CALCULATOR_NAMES,
                      llm_callable=FakeLLM(decision(primary_specialty="anything")))
    assert out.primary_specialty == "anything"
    assert REGISTRY_EMPTY_NOTE in out.reasoning


def test_route_query_rejects_empty_message(registry):
    with pytest.raises(RoutingError):
        route_query("   ", PatientState(), registry, CALCULATOR_NAMES, llm_callable=FakeLLM(decision()))


def test_default_gemini_router_is_lazy_and_needs_credentials(registry, monkeypatch):
    from ingestion import clients

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    clients.get_genai_client.cache_clear()
    with pytest.raises(clients.MissingConfigError):
        route_query("q", PatientState(), registry, CALCULATOR_NAMES)
    clients.get_genai_client.cache_clear()


# ---------------------------------------------------------------------------
# Graph routing paths
# ---------------------------------------------------------------------------


def make_graph(registry, router_output, *, search=None, synth=None, **kwargs):
    search = search if search is not None else FakeSearch({"spec_a": [hit(1, 0.03), hit(2, 0.02)]})
    synth = synth or FakeSynth()
    graph = build_copilot_graph(
        registry=registry, router_llm=FakeLLM(router_output), search_callable=search,
        synthesizer_callable=synth, **kwargs,
    )
    return graph, search, synth


CURB_PATIENT = PatientState(
    age=70, chief_complaint="cough and fever",
    vitals={"bun_mg_dl": 25, "respiratory_rate": 32, "bp": "85/50"}, positives=["confusion"],
)


def test_path_intake_needed(registry):
    graph, search, synth = make_graph(registry, decision(route_mode="intake_needed"))
    visited, state = run(graph, patient=PatientState(missing_fields=["age", "vitals", "onset_timing"]))
    assert visited == ["route_node", "intake_node"]
    assert state["follow_up_questions"] == [
        "How old is the patient?",
        "What are the current vital signs (HR, BP, RR, temperature, SpO2)?",
        "Please provide: onset timing.",
    ]
    assert state["draft_answer"] is None and search.calls == [] and synth.calls == []


def test_path_rag_only(registry):
    graph, search, synth = make_graph(registry, decision(route_mode="rag_only"), retrieve_top_k=7)
    visited, state = run(graph, message="what next?", patient=PatientState(chief_complaint="cough"))
    assert visited == ["route_node", "retrieve_node", "synthesize_node"]
    assert search.calls[0] == {"specialty": "spec_a", "query": "cough. what next?", "section_type": None, "top_k": 7}
    assert [h.score for h in state["retrieved_chunks"]] == [0.03, 0.02]
    assert all(isinstance(h, KnowledgeHit) for h in state["retrieved_chunks"])
    assert state["retrieved_chunks"][0].metadata["section_heading"] == "Differential Diagnosis"
    assert state["calculator_results"] == [] and state["draft_answer"] == "Draft answer."
    kwargs = synth.calls[-1]
    assert set(kwargs) == {"user_message", "patient_state", "router_decision", "retrieved_chunks", "calculator_results"}


def test_path_calc_needed(registry):
    graph, search, _ = make_graph(registry, decision(route_mode="calc_needed", requested_calculators=["calc_curb65"]))
    visited, state = run(graph, patient=CURB_PATIENT)
    assert visited == ["route_node", "calc_node", "synthesize_node"]
    assert search.calls == []
    [res] = state["calculator_results"]
    assert res["status"] == "ok" and res["result"]["value"] == 5


def test_path_hybrid_with_calculators(registry):
    graph, search, synth = make_graph(
        registry, decision(route_mode="hybrid", requested_calculators=["calc_curb65"]))
    visited, state = run(graph, patient=CURB_PATIENT)
    assert visited == ["route_node", "retrieve_node", "calc_node", "synthesize_node"]
    assert state["retrieved_chunks"] and state["calculator_results"][0]["status"] == "ok"
    assert synth.calls[-1]["calculator_results"] == state["calculator_results"]


def test_path_hybrid_without_calculators_skips_calc(registry):
    graph, _, _ = make_graph(registry, decision(route_mode="hybrid", requested_calculators=[]))
    visited, _ = run(graph)
    assert visited == ["route_node", "retrieve_node", "synthesize_node"]


def test_path_ml_only(registry):
    graph, search, synth = make_graph(registry, decision(route_mode="ml_only"))
    visited, state = run(graph)
    assert visited == ["route_node", "synthesize_node"]
    assert search.calls == [] and state["retrieved_chunks"] == [] and state["draft_answer"]


def test_router_error_propagates_from_graph(registry):
    graph, _, synth = make_graph(registry, decision(primary_specialty="unknown_specialty"))
    with pytest.raises(UnknownSpecialtyError):
        graph.invoke(initial_state("q"))
    assert synth.calls == []


def test_build_graph_rejects_unimplemented_calculator(registry):
    with pytest.raises(ValueError):
        build_copilot_graph(registry=registry, synthesizer_callable=FakeSynth(),
                            available_calculators=["calc_made_up"])


def test_synthesizer_must_return_text(registry):
    graph, _, _ = make_graph(registry, decision(route_mode="ml_only"), synth=FakeSynth(text="  "))
    with pytest.raises(ValueError, match="non-empty"):
        graph.invoke(initial_state("q"))


# ---------------------------------------------------------------------------
# retrieve_node
# ---------------------------------------------------------------------------


def _state_with(decision_dict, patient=None, message="q"):
    state = initial_state(message, patient)
    state["router_decision"] = RouterDecision.model_validate(decision_dict)
    return state


def test_retrieve_searches_secondary_and_dedupes_by_best_score():
    search = FakeSearch({"spec_a": [hit(1, 0.01), hit(2, 0.02)], "spec_b": [hit(1, 0.05, "b"), hit(3, 0.03, "b")]})
    out = retrieve_node(
        _state_with(decision(secondary_specialty="spec_b")), search_callable=search,
        section_types=(None, "red_flags"),
    )
    assert [(c["specialty"], c["section_type"]) for c in search.calls] == [
        ("spec_a", None), ("spec_a", "red_flags"), ("spec_b", None), ("spec_b", "red_flags"),
    ]
    assert [(h.page_number, h.score) for h in out["retrieved_chunks"]] == [(1, 0.05), (3, 0.03), (2, 0.02)]


def test_retrieve_failure_is_recorded_not_raised():
    search = FakeSearch({"spec_b": [hit(3, 0.03)]}, fail_for={"spec_a"})
    out = retrieve_node(_state_with(decision(secondary_specialty="spec_b")), search_callable=search)
    assert [h.page_number for h in out["retrieved_chunks"]] == [3]
    assert out["errors"] == ["retrieval failed for specialty 'spec_a': ConnectionError: search backend unavailable"]


def test_retrieve_without_search_callable():
    out = retrieve_node(_state_with(decision()), search_callable=None)
    assert out["retrieved_chunks"] == [] and "no search callable" in out["errors"][0]


def test_graph_records_retrieval_error_and_still_synthesises(registry):
    graph, _, synth = make_graph(registry, decision(), search=FakeSearch(fail_for={"spec_a"}))
    _, state = run(graph)
    assert state["retrieved_chunks"] == [] and state["errors"] and state["draft_answer"]
    assert synth.calls[-1]["retrieved_chunks"] == []


# ---------------------------------------------------------------------------
# intake_node
# ---------------------------------------------------------------------------


def test_intake_uses_empty_core_fields_then_generic():
    out = intake_node(initial_state("q", PatientState(age=40, sex="female")))
    assert out["follow_up_questions"] == [
        "What is the main presenting complaint, and when did it start?",
        "What are the current vital signs (HR, BP, RR, temperature, SpO2)?",
    ]
    full = PatientState(age=40, sex="male", chief_complaint="cough", vitals={"hr": 80})
    generic = intake_node(initial_state("q", full))["follow_up_questions"]
    assert len(generic) == 4 and generic[0].startswith("What is the main presenting complaint")


def test_intake_caps_questions():
    fields = [f"field_{i}" for i in range(10)]
    assert len(intake_node(initial_state("q", PatientState(missing_fields=fields)))["follow_up_questions"]) == 5


# ---------------------------------------------------------------------------
# calc_node (real deterministic calculators)
# ---------------------------------------------------------------------------


def _calc(names, patient):
    return calc_node(_state_with(decision(route_mode="calc_needed", requested_calculators=names), patient))


def test_calc_node_runs_real_curb65():
    out = _calc(["calc_curb65"], CURB_PATIENT)
    [res] = out["calculator_results"]
    assert res["status"] == "ok"
    assert res["result"]["calculator"] == "curb65" and res["result"]["value"] == 5
    assert res["result"]["inputs"]["sbp"] == 85 and res["result"]["inputs"]["dbp"] == 50  # parsed from "85/50"
    assert out["follow_up_questions"] == []


def test_calc_node_pertinent_negative_counts_as_false():
    patient = CURB_PATIENT.model_copy(update={"positives": [], "pertinent_negatives": ["Confusion"]})
    assert _calc(["calc_curb65"], patient)["calculator_results"][0]["result"]["value"] == 4


def test_calc_node_missing_inputs_do_not_crash():
    out = _calc(["calc_curb65"], PatientState(vitals={"respiratory_rate": 22}))
    [res] = out["calculator_results"]
    assert res["status"] == "missing_inputs"
    assert res["missing_inputs"] == ["bun_mg_dl", "sbp", "dbp", "confusion", "age"]
    assert out["follow_up_questions"] == [
        "To calculate CURB-65, please provide: BUN (mg/dL), systolic BP (mmHg), diastolic BP (mmHg), "
        "new confusion (yes/no), age (years)."
    ]


def test_calc_node_anion_gap_with_optional_albumin():
    base = PatientState(vitals={"sodium": 140, "chloride": 104, "bicarbonate": "24"})
    without = _calc(["calc_anion_gap"], base)["calculator_results"][0]
    with_alb = _calc(["calc_anion_gap"], base.model_copy(update={"vitals": {**base.vitals, "albumin_g_dl": 2.0}}))[
        "calculator_results"][0]
    assert without["status"] == "ok" and without["result"]["value"] == 12.0
    assert with_alb["result"]["details"]["corrected_anion_gap"] == 17.0


def test_calc_node_invalid_and_out_of_range_inputs():
    not_numeric = _calc(["calc_anion_gap"], PatientState(vitals={"sodium": "high", "chloride": 104, "bicarbonate": 24}))
    assert not_numeric["calculator_results"][0]["status"] == "invalid_inputs"
    out_of_range = _calc(["calc_cockcroft_gault"], PatientState(
        age=50, sex="male", vitals={"weight_kg": 70, "serum_creatinine_mg_dl": 0}))
    res = out_of_range["calculator_results"][0]
    assert res["status"] == "invalid_inputs" and "serum_creatinine_mg_dl" in res["invalid_inputs"][0]


def test_calc_node_conflicting_and_unknown_sex():
    conflict = _calc(["calc_cha2ds2_vasc"], PatientState(
        age=70, sex="unknown", positives=["hypertension"], pertinent_negatives=["hypertension"]))
    res = conflict["calculator_results"][0]
    assert res["status"] == "missing_inputs"
    assert res["conflicting_inputs"] == ["hypertension"]
    assert "sex" in res["missing_inputs"]
    assert any("clarify" in q for q in conflict["follow_up_questions"])


def test_calc_node_wells_derives_hr_flag():
    negatives = ["clinical signs dvt", "previous-pe-dvt", "immobilization_or_surgery", "hemoptysis", "malignancy"]
    out = _calc(["calc_wells_pe"], PatientState(vitals={"hr": 118}, positives=["pe_most_likely"], pertinent_negatives=negatives))
    res = out["calculator_results"][0]
    assert res["status"] == "ok" and res["result"]["value"] == 4.5
    assert res["result"]["details"]["two_tier"] == "pe_likely"


def test_calc_node_runs_multiple_and_reports_unknown():
    out = calc_node(
        _state_with(decision(route_mode="calc_needed", requested_calculators=["calc_curb65"])),
        calculators={},  # nothing implemented
    )
    assert out["calculator_results"] == [{"calculator": "calc_curb65", "status": "unknown_calculator"}]
    both = _calc(["calc_curb65", "calc_anion_gap"], CURB_PATIENT)
    assert [r["status"] for r in both["calculator_results"]] == ["ok", "missing_inputs"]


def test_calculator_bridge_covers_all_calculators():
    assert set(CALCULATORS) == {
        "calc_curb65", "calc_wells_pe", "calc_cha2ds2_vasc", "calc_anion_gap", "calc_cockcroft_gault",
    }


# ---------------------------------------------------------------------------
# Constraint: no real specialty names hard-coded in orchestrator/
# ---------------------------------------------------------------------------


def test_orchestrator_hardcodes_no_specialty_names():
    pattern = re.compile(
        r"cardiolog|neurolog|obstetric|gyn(a)?ecolog|pa?ediatric|psychiatr|dermatolog|nephrolog|pulmonolog"
        r"|gastroenterolog|oncolog|orthop(a)?edic|internal medicine|emergency medicine|urolog|surgery dep",
        re.I,
    )
    root = Path(__file__).resolve().parents[1] / "orchestrator"
    offenders = [p.name for p in root.glob("*.py") if pattern.search(p.read_text())]
    assert offenders == []

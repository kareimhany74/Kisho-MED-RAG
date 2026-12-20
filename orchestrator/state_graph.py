"""LangGraph orchestration for med-copilot.

    START -> route_node --intake_needed--> intake_node -> END
                        --rag_only-----> retrieve_node -> synthesize_node -> END
                        --hybrid-------> retrieve_node -> calc_node* -> synthesize_node -> END
                        --calc_needed--> calc_node -> synthesize_node -> END
                        --ml_only------> synthesize_node -> END   (placeholder: no ML server yet)
    * hybrid visits calc_node only when requested_calculators is non-empty.

Every node takes its LLM/tool dependencies as arguments, so the graph runs
fully offline with fakes. Calculators are called directly from
`mcp_servers.clinical_calc_mcp.calculators` (deterministic, no MCP transport).

Calculator inputs come from `PatientState`, never guessed:
- numeric inputs by canonical key (e.g. "respiratory_rate", "bun_mg_dl", "sodium"),
  looked up in `labs` first, then `vitals`; "sbp"/"dbp" may be derived from "bp": "120/80";
- yes/no criteria by exact (case/space-insensitive) token: present if listed in
  `positives`, `past_medical_history` or `detected_red_flags`, absent if listed in
  `pertinent_negatives`; "hr_gt_100" may be derived from vitals "hr";
- `age` and `sex` (male/female) from the top-level fields.
Anything not stated is reported as a missing input, never assumed false.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from mcp_servers.clinical_calc_mcp import calculators as calc
from orchestrator.registry import SpecialtyRegistry
from orchestrator.router import LLMCallable, route_query
from orchestrator.schemas import KnowledgeHit, PatientState, RouterDecision, SectionType

__all__ = [
    "CopilotGraphState",
    "CalculatorSpec",
    "CALCULATORS",
    "CALCULATOR_NAMES",
    "SearchCallable",
    "SynthesizerCallable",
    "initial_state",
    "resolve_calculator_inputs",
    "route_node",
    "intake_node",
    "retrieve_node",
    "calc_node",
    "synthesize_node",
    "build_copilot_graph",
]

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class CopilotGraphState(TypedDict):
    user_message: str
    patient_state: PatientState
    router_decision: RouterDecision | None
    retrieved_chunks: list[KnowledgeHit]
    calculator_results: list[dict[str, Any]]
    follow_up_questions: Annotated[list[str], operator.add]
    draft_answer: str | None
    errors: Annotated[list[str], operator.add]  # non-fatal problems (e.g. a failed search)


def initial_state(user_message: str, patient_state: PatientState | None = None) -> CopilotGraphState:
    return CopilotGraphState(
        user_message=user_message,
        patient_state=patient_state or PatientState(),
        router_decision=None,
        retrieved_chunks=[],
        calculator_results=[],
        follow_up_questions=[],
        draft_answer=None,
        errors=[],
    )


SearchCallable = Callable[..., Sequence["KnowledgeHit | Mapping[str, Any]"]]
"""search_callable(*, specialty, query, section_type, top_k) -> hits."""

SynthesizerCallable = Callable[..., str]
"""synthesizer_callable(*, user_message, patient_state, router_decision,
retrieved_chunks, calculator_results) -> draft answer text."""

# ---------------------------------------------------------------------------
# Calculator bridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalculatorSpec:
    func: Callable[..., calc.CalculatorResult]
    label: str
    numeric: tuple[str, ...] = ()
    optional_numeric: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    needs_age: bool = False
    needs_sex: bool = False


CALCULATORS: dict[str, CalculatorSpec] = {
    "calc_curb65": CalculatorSpec(
        calc.calc_curb65, "CURB-65",
        numeric=("bun_mg_dl", "respiratory_rate", "sbp", "dbp"), flags=("confusion",), needs_age=True,
    ),
    "calc_wells_pe": CalculatorSpec(
        calc.calc_wells_pe, "Wells score for PE",
        flags=("clinical_signs_dvt", "pe_most_likely", "hr_gt_100", "immobilization_or_surgery",
               "previous_pe_dvt", "hemoptysis", "malignancy"),
    ),
    "calc_cha2ds2_vasc": CalculatorSpec(
        calc.calc_cha2ds2_vasc, "CHA2DS2-VASc",
        flags=("chf", "hypertension", "diabetes", "stroke_tia_te", "vascular_disease"),
        needs_age=True, needs_sex=True,
    ),
    "calc_anion_gap": CalculatorSpec(
        calc.calc_anion_gap, "anion gap",
        numeric=("sodium", "chloride", "bicarbonate"), optional_numeric=("albumin_g_dl",),
    ),
    "calc_cockcroft_gault": CalculatorSpec(
        calc.calc_cockcroft_gault, "Cockcroft-Gault creatinine clearance",
        numeric=("weight_kg", "serum_creatinine_mg_dl"), needs_age=True, needs_sex=True,
    ),
}
CALCULATOR_NAMES: tuple[str, ...] = tuple(CALCULATORS)

_LABELS = {
    "bun_mg_dl": "BUN (mg/dL)", "respiratory_rate": "respiratory rate (/min)",
    "sbp": "systolic BP (mmHg)", "dbp": "diastolic BP (mmHg)", "sodium": "sodium (mEq/L)",
    "chloride": "chloride (mEq/L)", "bicarbonate": "bicarbonate (mEq/L)", "weight_kg": "weight (kg)",
    "serum_creatinine_mg_dl": "serum creatinine (mg/dL)", "age": "age (years)", "sex": "sex (male/female)",
    "confusion": "new confusion (yes/no)", "clinical_signs_dvt": "clinical signs of DVT (yes/no)",
    "pe_most_likely": "whether PE is the most likely diagnosis (yes/no)", "hr_gt_100": "heart rate > 100 (yes/no)",
    "immobilization_or_surgery": "immobilisation >= 3 days or surgery in last 4 weeks (yes/no)",
    "previous_pe_dvt": "previous PE/DVT (yes/no)", "hemoptysis": "haemoptysis (yes/no)",
    "malignancy": "active malignancy (yes/no)", "chf": "heart failure (yes/no)",
    "hypertension": "hypertension (yes/no)", "diabetes": "diabetes (yes/no)",
    "stroke_tia_te": "prior stroke/TIA/thromboembolism (yes/no)", "vascular_disease": "vascular disease (yes/no)",
}

_BP = re.compile(r"^\s*(\d{2,3}(?:\.\d+)?)\s*/\s*(\d{2,3}(?:\.\d+)?)\s*$")


def _norm(token: str) -> str:
    return re.sub(r"[\s\-]+", "_", token.strip().lower())


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


@dataclass
class _Resolved:
    kwargs: dict[str, Any]
    missing: list[str]
    conflicting: list[str]
    invalid: list[str]


def resolve_calculator_inputs(spec: CalculatorSpec, ps: PatientState) -> _Resolved:
    """Map PatientState onto a calculator's arguments, listing anything missing or unclear."""
    out = _Resolved({}, [], [], [])
    # Labs take precedence over vitals for the same key (labs are the canonical home for lab values).
    vitals = {**{_norm(k): v for k, v in ps.vitals.items()}, **{_norm(k): v for k, v in ps.labs.items()}}

    def numeric(key: str) -> tuple[float | None, bool]:  # (value, present)
        if key in vitals:
            return _number(vitals[key]), True
        if key in ("sbp", "dbp") and "bp" in vitals and (m := _BP.match(str(vitals["bp"]))):
            return float(m.group(1 if key == "sbp" else 2)), True
        return None, False

    for key in spec.numeric + spec.optional_numeric:
        value, present = numeric(key)
        if not present:
            if key in spec.numeric:
                out.missing.append(key)
        elif value is None:
            out.invalid.append(f"{key}={vitals.get(key, vitals.get('bp'))!r} is not numeric")
        else:
            out.kwargs[key] = value

    present_tokens = {_norm(x) for x in ps.positives + ps.past_medical_history + ps.detected_red_flags}
    absent_tokens = {_norm(x) for x in ps.pertinent_negatives}
    for flag in spec.flags:
        yes, no = flag in present_tokens, flag in absent_tokens
        if yes and no:
            out.conflicting.append(flag)
        elif yes or no:
            out.kwargs[flag] = yes
        elif flag == "hr_gt_100" and (hr := _number(vitals.get("hr", vitals.get("heart_rate")))) is not None:
            out.kwargs[flag] = hr > 100
        else:
            out.missing.append(flag)

    if spec.needs_age:
        if ps.age is None:
            out.missing.append("age")
        else:
            out.kwargs["age"] = ps.age
    if spec.needs_sex:
        if ps.sex in ("male", "female"):
            out.kwargs["sex"] = ps.sex
        else:
            out.missing.append("sex")
    return out


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def route_node(
    state: CopilotGraphState,
    *,
    registry: SpecialtyRegistry,
    available_calculators: Sequence[str],
    llm_callable: LLMCallable | None = None,
) -> dict[str, Any]:
    decision = route_query(
        state["user_message"], state["patient_state"], registry, available_calculators,
        llm_callable=llm_callable,
    )
    return {"router_decision": decision}


_FIELD_QUESTIONS = {
    "age": "How old is the patient?",
    "sex": "What is the patient's sex?",
    "chief_complaint": "What is the main presenting complaint, and when did it start?",
    "vitals": "What are the current vital signs (HR, BP, RR, temperature, SpO2)?",
    "past_medical_history": "What is the relevant past medical history?",
    "medications": "What medications is the patient currently taking?",
    "allergies": "Does the patient have any drug allergies?",
    "positives": "What other symptoms or examination findings are present?",
    "pertinent_negatives": "Which important symptoms or findings are absent?",
}
_GENERIC_QUESTIONS = (
    "What is the main presenting complaint, and when did it start?",
    "How has it progressed, and what makes it better or worse?",
    "Are there any associated symptoms?",
    "What are the patient's age, sex, relevant medical history, medications and allergies?",
)
MAX_INTAKE_QUESTIONS = 5


def intake_node(state: CopilotGraphState) -> dict[str, Any]:
    """Targeted questions for `missing_fields`; else for empty core fields; else generic."""
    ps = state["patient_state"]
    fields = list(ps.missing_fields)
    if not fields:
        core = {"chief_complaint": ps.chief_complaint, "age": ps.age, "sex": ps.sex, "vitals": ps.vitals}
        fields = [name for name, value in core.items() if value in (None, {}, "")]
    questions = [_FIELD_QUESTIONS.get(_norm(f), f"Please provide: {f.replace('_', ' ')}.") for f in fields]
    questions = list(dict.fromkeys(questions)) or list(_GENERIC_QUESTIONS)
    return {"follow_up_questions": questions[:MAX_INTAKE_QUESTIONS]}


def retrieve_node(
    state: CopilotGraphState,
    *,
    search_callable: SearchCallable | None,
    top_k: int = 5,
    section_types: Sequence[SectionType | None] = (None,),
) -> dict[str, Any]:
    """Search the primary (and secondary) specialty; merge by chunk_id keeping the best score."""
    decision = state["router_decision"]
    if decision is None:
        return {"retrieved_chunks": [], "errors": ["retrieval skipped: no router decision"]}
    if search_callable is None:
        return {"retrieved_chunks": [], "errors": ["retrieval skipped: no search callable configured"]}

    ps = state["patient_state"]
    query = state["user_message"]
    if ps.chief_complaint and ps.chief_complaint.lower() not in query.lower():
        query = f"{ps.chief_complaint}. {query}"

    specialties = [decision.primary_specialty]
    if decision.secondary_specialty:
        specialties.append(decision.secondary_specialty)

    best: dict[str, KnowledgeHit] = {}
    errors: list[str] = []
    for specialty in specialties:
        for section_type in section_types:
            try:
                results = search_callable(specialty=specialty, query=query, section_type=section_type, top_k=top_k)
                hits = [r if isinstance(r, KnowledgeHit) else KnowledgeHit.model_validate(r) for r in results]
            except Exception as exc:  # degrade: synthesis/grounding sees no chunks for this search
                errors.append(f"retrieval failed for specialty {specialty!r}: {type(exc).__name__}: {exc}")
                continue
            for hit in hits:
                if hit.chunk_id not in best or hit.score > best[hit.chunk_id].score:
                    best[hit.chunk_id] = hit

    ranked = sorted(best.values(), key=lambda h: (-h.score, h.chunk_id))
    return {"retrieved_chunks": ranked, "errors": errors}


def calc_node(
    state: CopilotGraphState,
    *,
    calculators: Mapping[str, CalculatorSpec] = CALCULATORS,
) -> dict[str, Any]:
    """Run each requested calculator deterministically. Never raises for bad patient data."""
    decision = state["router_decision"]
    requested = decision.requested_calculators if decision else []
    results: list[dict[str, Any]] = []
    questions: list[str] = []

    for name in requested:
        spec = calculators.get(name)
        if spec is None:
            results.append({"calculator": name, "status": "unknown_calculator"})
            continue
        resolved = resolve_calculator_inputs(spec, state["patient_state"])
        if resolved.missing or resolved.conflicting or resolved.invalid:
            status = "missing_inputs" if resolved.missing or resolved.conflicting else "invalid_inputs"
            entry: dict[str, Any] = {"calculator": name, "status": status, "missing_inputs": resolved.missing}
            if resolved.conflicting:
                entry["conflicting_inputs"] = resolved.conflicting
                questions.append(
                    f"For {spec.label}, please clarify (recorded as both present and absent): "
                    + ", ".join(_LABELS.get(k, k) for k in resolved.conflicting) + "."
                )
            if resolved.invalid:
                entry["invalid_inputs"] = resolved.invalid
            if resolved.missing:
                questions.append(
                    f"To calculate {spec.label}, please provide: "
                    + ", ".join(_LABELS.get(k, k) for k in resolved.missing) + "."
                )
            results.append(entry)
            continue
        try:
            result = spec.func(**resolved.kwargs)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            results.append({"calculator": name, "status": "invalid_inputs", "invalid_inputs": problems})
            continue
        results.append({"calculator": name, "status": "ok", "result": result.model_dump(mode="json")})

    return {"calculator_results": results, "follow_up_questions": questions}


def synthesize_node(state: CopilotGraphState, *, synthesizer_callable: SynthesizerCallable) -> dict[str, Any]:
    draft = synthesizer_callable(
        user_message=state["user_message"],
        patient_state=state["patient_state"],
        router_decision=state["router_decision"],
        retrieved_chunks=state["retrieved_chunks"],
        calculator_results=state["calculator_results"],
    )
    if not isinstance(draft, str) or not draft.strip():
        raise ValueError("synthesizer_callable must return a non-empty string")
    return {"draft_answer": draft}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

_ROUTE_TO_NODE = {
    "intake_needed": "intake_node",
    "rag_only": "retrieve_node",
    "hybrid": "retrieve_node",
    "calc_needed": "calc_node",
    "ml_only": "synthesize_node",
}


def _after_route(state: CopilotGraphState) -> str:
    return state["router_decision"].route_mode


def _after_retrieve(state: CopilotGraphState) -> str:
    decision = state["router_decision"]
    return "calc_node" if decision.route_mode == "hybrid" and decision.requested_calculators else "synthesize_node"


def build_copilot_graph(
    *,
    registry: SpecialtyRegistry,
    synthesizer_callable: SynthesizerCallable,
    search_callable: SearchCallable | None = None,
    router_llm: LLMCallable | None = None,
    calculators: Mapping[str, CalculatorSpec] = CALCULATORS,
    available_calculators: Sequence[str] | None = None,
    retrieve_top_k: int = 5,
    section_types: Sequence[SectionType | None] = (None,),
):
    """Compile the copilot StateGraph. `router_llm=None` uses Gemini lazily at run time."""
    available = list(available_calculators if available_calculators is not None else calculators)
    if unknown := [c for c in available if c not in calculators]:
        raise ValueError(f"available_calculators not implemented: {unknown}")

    graph = StateGraph(CopilotGraphState)
    graph.add_node("route_node", partial(
        route_node, registry=registry, available_calculators=available, llm_callable=router_llm))
    graph.add_node("intake_node", intake_node)
    graph.add_node("retrieve_node", partial(
        retrieve_node, search_callable=search_callable, top_k=retrieve_top_k, section_types=section_types))
    graph.add_node("calc_node", partial(calc_node, calculators=calculators))
    graph.add_node("synthesize_node", partial(synthesize_node, synthesizer_callable=synthesizer_callable))

    graph.add_edge(START, "route_node")
    graph.add_conditional_edges("route_node", _after_route, _ROUTE_TO_NODE)
    graph.add_edge("intake_node", END)
    graph.add_conditional_edges(
        "retrieve_node", _after_retrieve, {"calc_node": "calc_node", "synthesize_node": "synthesize_node"}
    )
    graph.add_edge("calc_node", "synthesize_node")
    graph.add_edge("synthesize_node", END)
    return graph.compile()

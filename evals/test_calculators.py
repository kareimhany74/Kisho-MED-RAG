"""Tests for clinical calculators, the calculators MCP server and the specialty template.

All in-process: no network, no database.
"""

from __future__ import annotations

import asyncio
import importlib
import json

import pytest
from pydantic import ValidationError

from mcp_servers.clinical_calc_mcp.calculators import (
    calc_anion_gap,
    calc_cha2ds2_vasc,
    calc_cockcroft_gault,
    calc_curb65,
    calc_wells_pe,
)
from orchestrator import schemas

RESULT_KEYS = {
    "calculator", "value", "unit", "risk_category", "interpretation",
    "components", "inputs", "formula", "reference", "details",
}


def _run(coro):
    return asyncio.run(coro)


# --- CURB-65 ---------------------------------------------------------------

CURB_NORMAL = dict(confusion=False, bun_mg_dl=10, respiratory_rate=18, sbp=120, dbp=80, age=40)


@pytest.mark.parametrize(
    ("overrides", "score", "category"),
    [
        ({}, 0, "low"),
        ({"age": 70}, 1, "low"),
        ({"age": 70, "bun_mg_dl": 25}, 2, "moderate"),
        ({"confusion": True, "respiratory_rate": 30, "age": 65}, 3, "high"),
        ({"confusion": True, "bun_mg_dl": 25, "respiratory_rate": 32, "sbp": 85, "dbp": 50, "age": 70}, 5, "high"),
    ],
)
def test_curb65_scores(overrides, score, category):
    r = calc_curb65(**{**CURB_NORMAL, **overrides})
    assert (r.value, r.risk_category, r.unit) == (score, category, "points")


@pytest.mark.parametrize(
    ("overrides", "score"),
    [
        ({"bun_mg_dl": 19}, 0),        # BUN must be > 19
        ({"respiratory_rate": 29}, 0),
        ({"sbp": 90}, 0),               # SBP must be < 90
        ({"dbp": 60}, 1),               # DBP <= 60 scores
        ({"age": 64}, 0),
    ],
)
def test_curb65_thresholds(overrides, score):
    assert calc_curb65(**{**CURB_NORMAL, **overrides}).value == score


def test_curb65_icu_wording_only_at_4_plus():
    r3 = calc_curb65(**{**CURB_NORMAL, "confusion": True, "respiratory_rate": 30, "age": 65})
    r4 = calc_curb65(**{**CURB_NORMAL, "confusion": True, "respiratory_rate": 30, "age": 65, "sbp": 80})
    assert "4-5" not in r3.interpretation and "4-5" in r4.interpretation


# --- Wells PE --------------------------------------------------------------

WELLS_NONE = dict(
    clinical_signs_dvt=False, pe_most_likely=False, hr_gt_100=False,
    immobilization_or_surgery=False, previous_pe_dvt=False, hemoptysis=False, malignancy=False,
)


@pytest.mark.parametrize(
    ("flags", "score", "three_tier", "two_tier"),
    [
        ([], 0.0, "low", "pe_unlikely"),
        (["hr_gt_100"], 1.5, "low", "pe_unlikely"),
        (["hemoptysis", "malignancy"], 2.0, "moderate", "pe_unlikely"),
        (["pe_most_likely", "hemoptysis"], 4.0, "moderate", "pe_unlikely"),
        (["pe_most_likely", "hr_gt_100"], 4.5, "moderate", "pe_likely"),
        (["clinical_signs_dvt", "pe_most_likely"], 6.0, "moderate", "pe_likely"),
        (["clinical_signs_dvt", "pe_most_likely", "hr_gt_100"], 7.5, "high", "pe_likely"),
        (list(WELLS_NONE), 12.5, "high", "pe_likely"),
    ],
)
def test_wells_pe(flags, score, three_tier, two_tier):
    r = calc_wells_pe(**{**WELLS_NONE, **{f: True for f in flags}})
    assert r.value == score
    assert r.risk_category == three_tier
    assert r.details == {"three_tier": three_tier, "two_tier": two_tier}


# --- CHA2DS2-VASc ----------------------------------------------------------

CHA_NONE = dict(chf=False, hypertension=False, diabetes=False, stroke_tia_te=False, vascular_disease=False)


@pytest.mark.parametrize(
    ("age", "sex", "extra", "score", "category"),
    [
        (50, "male", {}, 0, "low"),
        (50, "female", {}, 1, "low"),            # sex point alone stays low
        (70, "male", {}, 1, "intermediate"),
        (70, "female", {}, 2, "intermediate"),
        (76, "male", {}, 2, "high"),
        (50, "male", {"stroke_tia_te": True}, 2, "high"),
        (80, "female", {k: True for k in CHA_NONE}, 9, "high"),
    ],
)
def test_cha2ds2_vasc(age, sex, extra, score, category):
    r = calc_cha2ds2_vasc(**{**CHA_NONE, **extra}, age=age, sex=sex)
    assert (r.value, r.risk_category) == (score, category)


@pytest.mark.parametrize(("age", "points"), [(64, 0), (65, 1), (74, 1), (75, 2)])
def test_cha2ds2_vasc_age_bands(age, points):
    assert calc_cha2ds2_vasc(**CHA_NONE, age=age, sex="male").value == points


# --- Anion gap -------------------------------------------------------------


@pytest.mark.parametrize(
    ("na", "cl", "hco3", "ag", "category"),
    [(140, 104, 24, 12.0, "normal"), (140, 100, 12, 28.0, "elevated"), (135, 110, 23, 2.0, "low")],
)
def test_anion_gap_uncorrected(na, cl, hco3, ag, category):
    r = calc_anion_gap(na, cl, hco3)
    assert (r.value, r.risk_category, r.unit) == (ag, category, "mEq/L")
    assert r.details["corrected_anion_gap"] is None
    assert "albumin_corrected_anion_gap" not in r.components


def test_anion_gap_albumin_correction_unmasks_elevated_gap():
    r = calc_anion_gap(140, 104, 24, albumin_g_dl=2.0)
    assert r.value == 12.0                                   # raw AG still reported
    assert r.components["albumin_corrected_anion_gap"] == 17.0   # 12 + 2.5 * (4.0 - 2.0)
    assert r.risk_category == "elevated"


def test_anion_gap_normal_albumin_no_change():
    r = calc_anion_gap(140, 104, 24, albumin_g_dl=4.0)
    assert r.details["corrected_anion_gap"] == r.value == 12.0


def test_anion_gap_rejects_implausible_values():
    with pytest.raises(ValidationError):
        calc_anion_gap(14, 104, 24)  # sodium typo


# --- Cockcroft-Gault -------------------------------------------------------


@pytest.mark.parametrize(
    ("age", "weight", "scr", "sex", "crcl", "category"),
    [
        (40, 72, 1.0, "male", 100.0, "normal_or_high"),
        (40, 72, 1.0, "female", 85.0, "mildly_decreased"),
        (30, 70, 1.2, "male", 89.1, "mildly_decreased"),
        (60, 60, 1.6, "female", 35.4, "moderately_decreased"),
        (80, 60, 2.0, "male", 25.0, "severely_decreased"),
        (90, 50, 4.0, "female", 7.4, "kidney_failure_range"),
    ],
)
def test_cockcroft_gault(age, weight, scr, sex, crcl, category):
    r = calc_cockcroft_gault(age=age, weight_kg=weight, serum_creatinine_mg_dl=scr, sex=sex)
    assert (r.value, r.risk_category, r.unit) == (crcl, category, "mL/min")


@pytest.mark.parametrize(
    "bad",
    [
        {"serum_creatinine_mg_dl": 0},
        {"serum_creatinine_mg_dl": -1.0},
        {"weight_kg": 0},
        {"weight_kg": -5},
        {"age": -1},
        {"age": 10},          # adults only
        {"sex": "unknown"},
    ],
)
def test_cockcroft_gault_rejects_invalid(bad):
    args = dict(age=40, weight_kg=72, serum_creatinine_mg_dl=1.0, sex="male")
    with pytest.raises(ValidationError):
        calc_cockcroft_gault(**{**args, **bad})


# --- Shared result contract -----------------------------------------------


def test_all_results_share_json_contract():
    results = [
        calc_curb65(**CURB_NORMAL),
        calc_wells_pe(**WELLS_NONE),
        calc_cha2ds2_vasc(**CHA_NONE, age=50, sex="male"),
        calc_anion_gap(140, 104, 24, 3.0),
        calc_cockcroft_gault(40, 72, 1.0, "male"),
    ]
    for r in results:
        dumped = r.model_dump(mode="json")
        assert set(dumped) == RESULT_KEYS
        json.dumps(dumped)  # serialisable


# --- clinical_calc_mcp server (in-process, no transport) -------------------


def test_calc_server_exposes_five_tools():
    from mcp_servers.clinical_calc_mcp.server import mcp

    names = {t.name for t in _run(mcp.list_tools())}
    assert names == {
        "calc_curb65", "calc_wells_pe", "calc_cha2ds2_vasc", "calc_anion_gap", "calc_cockcroft_gault",
    }
    for tool in _run(mcp.list_tools()):
        assert tool.description and tool.inputSchema["properties"]


def test_calc_server_call_tool_returns_structured_dict():
    from mcp_servers.clinical_calc_mcp.server import mcp

    _, structured = _run(mcp.call_tool("calc_anion_gap", {"sodium": 140, "chloride": 104, "bicarbonate": 24, "albumin_g_dl": 2.0}))
    assert set(structured) == RESULT_KEYS
    assert structured["details"]["corrected_anion_gap"] == 17.0


def test_calc_server_rejects_invalid_arguments():
    from mcp.server.fastmcp.exceptions import ToolError

    from mcp_servers.clinical_calc_mcp.server import mcp

    with pytest.raises(ToolError):
        _run(mcp.call_tool("calc_cockcroft_gault", {"age": 50, "weight_kg": 70, "serum_creatinine_mg_dl": 0, "sex": "male"}))


# --- specialty_template ----------------------------------------------------


@pytest.fixture
def template(monkeypatch):
    import mcp_servers.specialty_template.server as module

    monkeypatch.delenv("SPECIALTY_NAME", raising=False)
    yield importlib.reload(module)
    monkeypatch.delenv("SPECIALTY_NAME", raising=False)
    importlib.reload(module)


def test_template_reuses_section_type(template):
    assert template.SectionType is schemas.SectionType


def test_template_default_name(template):
    assert template.SPECIALTY_NAME == "template_specialty"
    assert template.mcp.name == "template_specialty_mcp"


def test_template_name_from_env(template, monkeypatch):
    monkeypatch.setenv("SPECIALTY_NAME", "some_specialty")
    module = importlib.reload(template)
    assert module.SPECIALTY_NAME == "some_specialty"
    assert module.mcp.name == "some_specialty_mcp"


def test_template_rejects_invalid_env_name(template, monkeypatch):
    monkeypatch.setenv("SPECIALTY_NAME", "Bad Name")
    with pytest.raises(ValueError):
        importlib.reload(template)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "chest pain", "top_k": 0},
        {"query": "chest pain", "top_k": 21},
        {"query": "chest pain", "section_type": "treatment"},
        {"query": "   "},
    ],
)
def test_template_search_validates_inputs(template, kwargs):
    with pytest.raises(ValidationError):
        template.search_specialty_knowledge(**kwargs)


@pytest.mark.parametrize("top_k", [1, 5, 20])
def test_template_search_without_credentials_fails_cleanly(template, monkeypatch, top_k):
    # Step 4 replaced the NotImplementedError stub; with no env vars the call must
    # fail with a clear config error before any network access.
    from ingestion import clients

    for var in ("GEMINI_API_KEY", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    clients.get_genai_client.cache_clear()
    clients.get_supabase_client.cache_clear()
    with pytest.raises(clients.MissingConfigError, match="GEMINI_API_KEY"):
        template.search_specialty_knowledge("chest pain", section_type="red_flags", top_k=top_k)
    clients.get_genai_client.cache_clear()


def test_template_tool_schema_matches_contract(template):
    (tool,) = _run(template.mcp.list_tools())
    props = tool.inputSchema["properties"]
    assert tool.name == "search_specialty_knowledge"
    assert tool.inputSchema["required"] == ["query"]
    enum = next(o["enum"] for o in props["section_type"]["anyOf"] if "enum" in o)
    assert tuple(enum) == schemas.SECTION_TYPES
    assert (props["top_k"]["minimum"], props["top_k"]["maximum"], props["top_k"]["default"]) == (1, 20, 5)


def test_template_knowledge_hit_extends_citation(template):
    hit = template.KnowledgeHit(
        chunk_id="0b9a3c52-5a39-4f5b-9a3e-2d1c6f0e8a11",
        source_title="Source",
        page_number=3,
        section_type="ddx",
        content="Chunk text.",
        score=0.42,
    )
    assert isinstance(hit, schemas.Citation)
    assert set(hit.model_dump()) == {
        "chunk_id", "source_title", "page_number", "section_type", "content", "score", "metadata",
    }
    assert hit.metadata == {}  # backwards compatible: metadata is optional

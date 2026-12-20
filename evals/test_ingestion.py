"""Offline tests for ingestion and the wired specialty template.

Gemini and Supabase are replaced by in-memory fakes; `conftest.py` fails any
test that opens a network connection.
"""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from pydantic import ValidationError

from ingestion.chunker import chunk_pages, classify_heading, detect_heading, split_text
from ingestion.embed_and_upsert import EMBEDDING_DIM, embed_chunks, embed_texts, main, upsert_chunks
from ingestion.pdf_parser import ParsedPage, parse_pdf
from orchestrator.schemas import SECTION_TYPES, KnowledgeHit

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeGenAI:
    """Mimics `client.models.embed_content`; returns un-normalised vectors."""

    def __init__(self, dim: int = EMBEDDING_DIM, *, drop: int = 0):
        self.dim, self.drop, self.calls = dim, drop, []
        self.models = self

    def embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        vecs = [[float(i + 1)] * self.dim for i in range(len(contents) - self.drop)]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vecs])


class _Query:
    def __init__(self, log, kind, payload=None, data=None):
        self.log, self.kind, self.payload, self.data, self.filters = log, kind, payload, data, []

    def upsert(self, rows, **kwargs):
        return _Query(self.log, "upsert", {"rows": rows, **kwargs})

    def delete(self):
        return _Query(self.log, "delete")

    def eq(self, col, val):
        self.filters.append((col, val))
        return self

    def execute(self):
        self.log.append((self.kind, self.payload, self.filters))
        return SimpleNamespace(data=self.data)


class FakeSupabase:
    def __init__(self, rpc_rows=None):
        self.log, self.rpc_calls, self.rpc_rows = [], [], [dict(r) for r in rpc_rows or []]

    def table(self, name):
        assert name == "medical_chunks"
        return _Query(self.log, "table")

    def rpc(self, name, params):
        self.rpc_calls.append((name, params))
        return _Query(self.log, "rpc", params, data=self.rpc_rows)


class ExplodingClient:
    """Fails the test if touched."""

    def __getattr__(self, name):
        raise AssertionError(f"client should not be used (accessed {name!r})")


# ---------------------------------------------------------------------------
# pdf_parser
# ---------------------------------------------------------------------------


def _make_pdf(path, pages: list[str]):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    doc.save(path)
    doc.close()


def test_parse_pdf_skips_blank_pages_and_is_one_indexed(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, ["RED FLAGS\n\nSudden severe headache.", "", "   ", "MANAGEMENT\n\nAnalgesia."])
    pages = parse_pdf(pdf)
    assert [p.page_number for p in pages] == [1, 4]
    assert "Sudden severe headache." in pages[0].text
    assert [p.page_number for p in parse_pdf(pdf, include_empty=True)] == [1, 2, 3, 4]


def test_parse_pdf_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "nope.pdf")


# ---------------------------------------------------------------------------
# chunker: heading detection & classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("History Taking", "history_questions"),
        ("Key questions to ask", "history_questions"),
        ("Red Flags", "red_flags"),
        ("Warning signs", "red_flags"),
        ("Red flags in the history", "red_flags"),
        ("Differential Diagnosis", "ddx"),
        ("DDx", "ddx"),
        ("Investigations", "workup"),
        ("Diagnostic work-up", "workup"),
        ("Management", "management"),
        ("Treatment options", "management"),
        ("Overview", None),
    ],
)
def test_classify_heading(heading, expected):
    assert classify_heading(heading) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("## Red Flags", ("Red Flags", True)),
        ("**Management**", ("Management", True)),
        ("DIFFERENTIAL DIAGNOSIS", ("DIFFERENTIAL DIAGNOSIS", True)),
        ("Investigations:", ("Investigations", False)),
        ("3.2 Management", ("Management", False)),
        ("The patient was given analgesia and observed overnight.", None),
        ("1. Fever above 38.5 C.", None),
        ("", None),
    ],
)
def test_detect_heading(line, expected):
    assert detect_heading(line) == expected


SAMPLE = """Intro text before any heading.

## History
Onset, duration, character.
Ask about:
- photophobia
- neck stiffness

## Red Flags
Thunderclap onset.

## Differential Diagnosis
Migraine, tension-type headache.

## Investigations
CT head; lumbar puncture if CT negative.

## Management
Analgesia; neurosurgical referral if SAH.

## Pathophysiology
Background text."""


def test_chunk_pages_covers_all_six_section_types():
    chunks = chunk_pages([ParsedPage(7, SAMPLE)], specialty="spec_a", source_title="Book A")
    by_section = {c.section_type: c for c in chunks}
    assert set(by_section) == set(SECTION_TYPES)
    assert by_section["red_flags"].content == "Thunderclap onset."
    assert by_section["red_flags"].metadata["section_heading"] == "Red Flags"
    # weak, unclassified "Ask about:" stays in the History body
    assert "Ask about:" in by_section["history_questions"].content
    # unclassified strong heading -> general, and text before any heading -> general
    generals = [c for c in chunks if c.section_type == "general"]
    assert [c.metadata["section_heading"] for c in generals] == [None, "Pathophysiology"]
    assert all(c.page_number == 7 and c.specialty == "spec_a" and c.source_title == "Book A" for c in chunks)


def test_section_carries_across_pages_and_page_numbers_preserved():
    pages = [ParsedPage(1, "## Management\nStep one."), ParsedPage(2, "Step two continues.")]
    chunks = chunk_pages(pages, specialty="spec_a", source_title="Book A")
    assert [(c.page_number, c.section_type, c.content) for c in chunks] == [
        (1, "management", "Step one."),
        (2, "management", "Step two continues."),
    ]
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1]


# ---------------------------------------------------------------------------
# chunker: splitting & overlap
# ---------------------------------------------------------------------------


def _long_paragraph(n_sentences: int) -> str:
    return " ".join(f"Sentence number {i} describes a clinical finding in detail." for i in range(n_sentences))


@pytest.mark.parametrize(("max_chars", "overlap"), [(1200, 150), (400, 80), (300, 0)])
def test_split_respects_max_chars_and_overlap(max_chars, overlap):
    chunks = split_text([_long_paragraph(80)], max_chars=max_chars, overlap_chars=overlap)
    assert len(chunks) > 1
    assert all(len(c) <= max_chars for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        head = nxt.split("\n\n")[0]
        if overlap:
            assert 0 < len(head) <= overlap and prev.endswith(head)
        else:
            assert not prev.endswith(head)


def test_split_keeps_paragraphs_whole_when_they_fit():
    paras = ["Para one is short.", "Para two is short too.", "Para three."]
    assert split_text(paras, max_chars=200, overlap_chars=0) == ["\n\n".join(paras)]


def test_split_handles_unbreakable_token():
    chunks = split_text(["x" * 1000], max_chars=300, overlap_chars=0)
    assert all(len(c) <= 300 for c in chunks) and "".join(chunks) == "x" * 1000


def test_chunk_pages_long_section_splits_with_overlap_same_page():
    chunks = chunk_pages(
        [ParsedPage(3, "## Workup\n" + _long_paragraph(60))],
        specialty="spec_a", source_title="Book A", max_chars=500, overlap_chars=100,
    )
    assert len(chunks) > 2
    assert {(c.page_number, c.section_type) for c in chunks} == {(3, "workup")}
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize(
    "kwargs",
    [{"specialty": "Bad Name"}, {"source_title": "  "}, {"max_chars": 100}, {"overlap_chars": 700}, {"overlap_chars": -1}],
)
def test_chunk_pages_rejects_bad_config(kwargs):
    args = {"specialty": "spec_a", "source_title": "Book A", **kwargs}
    with pytest.raises(ValueError):
        chunk_pages([ParsedPage(1, "text")], **args)


def test_chunk_ids_are_deterministic():
    a = chunk_pages([ParsedPage(1, SAMPLE)], specialty="spec_a", source_title="Book A")
    b = chunk_pages([ParsedPage(1, SAMPLE)], specialty="spec_a", source_title="Book A")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


# ---------------------------------------------------------------------------
# embed_and_upsert
# ---------------------------------------------------------------------------


def test_embed_texts_requests_768_and_normalises():
    client = FakeGenAI()
    vectors = embed_texts(["a", "b", "c"], client=client)
    cfg = client.calls[0]["config"]
    assert cfg.output_dimensionality == 768
    assert cfg.task_type == "RETRIEVAL_DOCUMENT"
    assert client.calls[0]["model"] == "gemini-embedding-001"
    assert len(vectors) == 3
    for v in vectors:
        assert len(v) == 768
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-9)


def test_embed_texts_batches():
    client = FakeGenAI()
    embed_texts([f"t{i}" for i in range(250)], client=client, batch_size=100)
    assert [len(c["contents"]) for c in client.calls] == [100, 100, 50]


@pytest.mark.parametrize("dim", [767, 3072])
def test_embed_texts_rejects_dimension_mismatch(dim):
    with pytest.raises(ValueError, match="768"):
        embed_texts(["a"], client=FakeGenAI(dim=dim))


def test_embed_texts_rejects_non_768_config_and_bad_inputs():
    with pytest.raises(ValueError):
        embed_texts(["a"], client=ExplodingClient(), output_dim=3072)
    with pytest.raises(ValueError):
        embed_texts(["ok", "  "], client=ExplodingClient())
    with pytest.raises(ValueError, match="Expected 2 embeddings"):
        embed_texts(["a", "b"], client=FakeGenAI(drop=1))


def test_embed_texts_rejects_zero_vector():
    class Zero(FakeGenAI):
        def embed_content(self, **kw):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0] * 768)])

    with pytest.raises(ValueError, match="norm"):
        embed_texts(["a"], client=Zero())


def test_embed_chunks_uses_heading_context():
    client = FakeGenAI()
    [chunk] = chunk_pages([ParsedPage(1, "## Red Flags\nThunderclap onset.")], specialty="spec_a", source_title="B")
    [embedded] = embed_chunks([chunk], client=client)
    assert client.calls[0]["contents"] == ["Red Flags\n\nThunderclap onset."]
    assert embedded.embedding is not None and len(embedded.embedding) == 768


def test_upsert_chunks_batches_rows_on_id():
    chunks = chunk_pages([ParsedPage(1, SAMPLE)], specialty="spec_a", source_title="Book A")
    embedded = embed_chunks(chunks, client=FakeGenAI())
    sb = FakeSupabase()
    sent = upsert_chunks(embedded, supabase_client=sb, batch_size=3)
    upserts = [payload for kind, payload, _ in sb.log if kind == "upsert"]
    assert sent == len(chunks)
    assert [len(u["rows"]) for u in upserts] == [3, 3, 1]
    assert all(u["on_conflict"] == "id" for u in upserts)
    row = upserts[0]["rows"][0]
    assert set(row) == {"id", "specialty", "source_title", "page_number", "section_type", "content", "metadata", "embedding"}
    assert row["id"] == embedded[0].chunk_id and len(row["embedding"]) == 768
    json.dumps(row)


def test_upsert_chunks_refuses_unembedded_chunks_before_writing():
    [chunk] = chunk_pages([ParsedPage(1, "text")], specialty="spec_a", source_title="B")
    sb = FakeSupabase()
    with pytest.raises(ValueError, match="embedding"):
        upsert_chunks([chunk], supabase_client=sb)
    assert sb.log == []


def test_cli_dry_run_never_creates_clients(tmp_path, monkeypatch, capsys):
    from ingestion import clients

    monkeypatch.setattr(clients, "get_genai_client", lambda: pytest.fail("Gemini client created"))
    monkeypatch.setattr(clients, "get_supabase_client", lambda: pytest.fail("Supabase client created"))
    pdf = tmp_path / "book.pdf"
    _make_pdf(pdf, ["RED FLAGS\n\nSudden severe headache.", "MANAGEMENT\n\nAnalgesia and rest."])
    assert main(["--pdf", str(pdf), "--specialty", "spec_a", "--source-title", "Book", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["upserted"] == 0
    assert out["pages_with_text"] == 2
    assert out["by_section_type"] == {"management": 1, "red_flags": 1}


# ---------------------------------------------------------------------------
# specialty_template wired search
# ---------------------------------------------------------------------------

RPC_ROWS = [
    {"id": "0B9A3C52-5A39-4F5B-9A3E-2D1C6F0E8A11", "source_title": "Book A", "page_number": 12,
     "section_type": "red_flags", "content": "Thunderclap headache.", "metadata": {"section_heading": "Red Flags"},
     "score": 0.0325},
    {"id": "1c2d3e4f-0000-4000-8000-000000000002", "source_title": "Book A", "page_number": None,
     "section_type": "ddx", "content": "Migraine.", "metadata": {}, "score": 0.0161},
]


@pytest.fixture
def template(monkeypatch):
    import mcp_servers.specialty_template.server as module

    monkeypatch.setenv("SPECIALTY_NAME", "spec_a")
    module = importlib.reload(module)
    genai, sb = FakeGenAI(), FakeSupabase(rpc_rows=RPC_ROWS)
    monkeypatch.setattr(module, "get_genai_client", lambda: genai)
    monkeypatch.setattr(module, "get_supabase_client", lambda: sb)
    yield SimpleNamespace(module=module, genai=genai, sb=sb)
    monkeypatch.delenv("SPECIALTY_NAME", raising=False)
    importlib.reload(module)


def test_knowledge_hit_lives_in_schemas(template):
    assert template.module.KnowledgeHit is KnowledgeHit


def test_search_calls_rpc_and_returns_knowledge_hits(template):
    hits = template.module.search_specialty_knowledge("thunderclap headache", section_type="red_flags", top_k=7)

    assert [KnowledgeHit.model_validate(h) for h in hits]  # every dict is a valid KnowledgeHit
    assert hits[0] == {
        "chunk_id": "0b9a3c52-5a39-4f5b-9a3e-2d1c6f0e8a11", "source_title": "Book A", "page_number": 12,
        "section_type": "red_flags", "content": "Thunderclap headache.", "score": 0.0325,
        "metadata": {"section_heading": "Red Flags"},
    }
    assert hits[1]["page_number"] is None and hits[1]["metadata"] == {}

    [(name, params)] = template.sb.rpc_calls
    assert name == "hybrid_search_medical_chunks"
    assert params["p_specialty"] == "spec_a"
    assert params["p_section_type"] == "red_flags"
    assert params["match_count"] == 7
    assert params["query_text"] == "thunderclap headache"
    assert len(params["query_embedding"]) == 768
    assert np.linalg.norm(params["query_embedding"]) == pytest.approx(1.0)
    assert template.genai.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert template.genai.calls[0]["config"].output_dimensionality == 768


def test_search_empty_result(template):
    template.sb.rpc_rows.clear()
    assert template.module.search_specialty_knowledge("anything") == []
    assert template.sb.rpc_calls[0][1]["p_section_type"] is None
    assert template.sb.rpc_calls[0][1]["match_count"] == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "q", "top_k": 0},
        {"query": "q", "top_k": 21},
        {"query": "q", "section_type": "treatment"},
        {"query": ""},
    ],
)
def test_search_validates_before_any_client_call(template, kwargs):
    with pytest.raises(ValidationError):
        template.module.search_specialty_knowledge(**kwargs)
    assert template.genai.calls == [] and template.sb.rpc_calls == []


def test_search_rejects_malformed_rpc_rows(template):
    template.sb.rpc_rows[:] = [{**RPC_ROWS[0], "section_type": "not_a_section"}]
    with pytest.raises(ValidationError):
        template.module.search_specialty_knowledge("q")

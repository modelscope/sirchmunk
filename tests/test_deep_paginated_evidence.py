"""Offline generalization tests for DEEP-mode paginated evidence recording.

Covers the SIRCHMUNK_DEEP_PDF_EVIDENCE contract (Switchyard spec §4.1):
per-page evidence in the three paginated extraction branches, exact-route
mark_read, per-file snippet aggregation with caps/dedupe, the fallback
cluster raw-snippet surface, D6 fallback file ordering, and switch-off
parity with the pre-fix behaviour.

Generalization discipline: synthetic multi-page documents with fictional
entities in mixed English/Chinese, a non-financial domain, and no names
borrowed from any benchmark corpus. Page extraction, page counting, page
selection and outline building are all monkeypatched — zero network, zero
real models.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import sirchmunk.search as search_module
from sirchmunk.search import AgenticSearch, DataRequirements, SearchContext
from sirchmunk.utils.document_extractor import DocumentExtractor
from sirchmunk.renderers.search_response import render_search_response


class _FakeLogger:
    async def info(self, _message: str) -> None:
        return None

    async def warning(self, _message: str) -> None:
        return None


class _FakeReader:
    """Stands in for pypdf.PdfReader: N blank pages, any file."""

    def __init__(self, total_pages: int) -> None:
        self.pages = [SimpleNamespace() for _ in range(total_pages)]


def _page(number: int, content: str) -> SimpleNamespace:
    return SimpleNamespace(page_number=number, content=content)


def _page_extractor(texts: dict[int, str]):
    """extract_pages replacement: returns recorded text for requested pages."""

    def _extract(_file_path, page_numbers):
        return [
            _page(number, texts.get(number, ""))
            for number in page_numbers
        ]

    return _extract


def _make_search() -> AgenticSearch:
    search = object.__new__(AgenticSearch)
    search._logger = _FakeLogger()
    search._get_tree_indexer = lambda: None
    search.work_path = None
    return search


def _reqs() -> DataRequirements:
    return DataRequirements(
        data_points=[], likely_sources=[], formula=None, time_period=None,
        intent="lookup", expected_answer_type="", target_slot="",
    )


def _patch_reader(monkeypatch, total_pages: int) -> None:
    monkeypatch.setattr("pypdf.PdfReader", lambda _path: _FakeReader(total_pages))


def _telemetry(context: SearchContext) -> dict:
    return getattr(context, "telemetry", {}) or {}


def _log_sources(context: SearchContext) -> list[str]:
    return [
        log.metadata.get("source")
        for log in context.retrieval_logs
        if isinstance(log.metadata, dict) and log.metadata.get("source")
    ]


# ---------------------------------------------------------------------------
# Short-document branch (paginated_short)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_short_doc_records_per_page_evidence(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "观测日志.pdf"
    texts = {1: "alpha station reading", 2: "beta station 设备巡检记录", 3: "gamma reading"}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 3)
    search = _make_search()
    context = SearchContext()

    result = await search._agentic_retrieve(
        "station readings", _reqs(), [str(doc)], context, paths=None,
    )

    assert str(doc) in context.read_file_ids
    expected = [f"[观测日志.pdf p.{n}]\n{texts[n]}" for n in (1, 2, 3)]
    assert _telemetry(context)["evidence_snippets"] == expected
    assert _telemetry(context)["evidence_snippets_by_file"][str(doc)] == expected
    sources = _log_sources(context)
    assert "paginated_short" in sources
    short_logs = [
        log for log in context.retrieval_logs
        if log.metadata.get("source") == "paginated_short"
    ]
    assert len(short_logs) == 1
    assert short_logs[0].tool_name == "deep_file_extract"
    assert short_logs[0].metadata["pages"] == [1, 2, 3]
    assert "p.2" in result.evidence and "设备巡检记录" in result.evidence


@pytest.mark.asyncio
async def test_short_doc_prefers_pages_matching_grep_lines(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "ledger.pdf"
    texts = {
        1: "opening remarks",
        2: "inventory count",
        3: "the meridian-470 calibration value is stored here",
        4: "closing remarks",
    }
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 4)
    search = _make_search()
    context = SearchContext()

    await search._agentic_retrieve(
        "calibration value", _reqs(), [str(doc)], context, paths=None,
        match_snippets={str(doc): ["meridian-470 calibration value"]},
    )

    by_file = _telemetry(context)["evidence_snippets_by_file"][str(doc)]
    assert by_file[0].startswith("[ledger.pdf p.3]")
    # Non-matching pages keep page order after the overlapping one.
    assert [entry.split("\n")[0] for entry in by_file] == [
        "[ledger.pdf p.3]", "[ledger.pdf p.1]",
        "[ledger.pdf p.2]", "[ledger.pdf p.4]",
    ]


@pytest.mark.asyncio
async def test_short_doc_without_match_signal_keeps_page_order(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "manual.pdf"
    texts = {1: "intro", 2: "操作步骤", 3: "appendix"}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 3)
    search = _make_search()
    context = SearchContext()

    await search._agentic_retrieve(
        "操作", _reqs(), [str(doc)], context, paths=None,
        match_snippets={str(doc): ["zzz no overlap here"]},
    )

    by_file = _telemetry(context)["evidence_snippets_by_file"][str(doc)]
    assert [entry.split("\n")[0] for entry in by_file] == [
        "[manual.pdf p.1]", "[manual.pdf p.2]", "[manual.pdf p.3]",
    ]


# ---------------------------------------------------------------------------
# Outline loop branch (paginated_outline) and broad fallback (paginated_fallback)
# ---------------------------------------------------------------------------


def _patch_outline_pipeline(monkeypatch, search, selected_pages: set) -> None:
    async def _outline(_fp, _tp):
        return ("虚构大纲: 第2页 章节甲", [])

    async def _select(_query, _reqs, _outline, _combined, _fetched, **_kwargs):
        return set(selected_pages)

    async def _check(_query, _reqs, _combined):
        return True, []

    search._build_outline_from_toc_pages = _outline
    search._select_pages_for_data = _select
    search._check_data_requirements = _check


@pytest.mark.asyncio
async def test_outline_branch_records_selected_pages(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "field_notes.pdf"
    texts = {2: "观测点甲 数据记录", 5: "观测点乙 数据记录"}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 40)
    search = _make_search()
    _patch_outline_pipeline(monkeypatch, search, selected_pages={2, 5})
    context = SearchContext()

    result = await search._agentic_retrieve(
        "观测点数据", _reqs(), [str(doc)], context, paths=None,
    )

    assert str(doc) in context.read_file_ids
    by_file = _telemetry(context)["evidence_snippets_by_file"][str(doc)]
    assert by_file == [
        "[field_notes.pdf p.2]\n观测点甲 数据记录",
        "[field_notes.pdf p.5]\n观测点乙 数据记录",
    ]
    outline_logs = [
        log for log in context.retrieval_logs
        if log.metadata.get("source") == "paginated_outline"
    ]
    assert len(outline_logs) == 1
    assert outline_logs[0].metadata["pages"] == [2, 5]
    assert result.pages_extracted[str(doc)] == [2, 5]


@pytest.mark.asyncio
async def test_broad_fallback_records_fallback_pages(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "survey.pdf"
    texts = {1: "调查摘要 记录"}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 45)
    search = _make_search()
    _patch_outline_pipeline(monkeypatch, search, selected_pages=set())

    def _fallback(_files, **_kwargs):
        return {str(doc): [1]}

    search._broad_fallback_pages = _fallback
    context = SearchContext()

    await search._agentic_retrieve(
        "调查摘要", _reqs(), [str(doc)], context, paths=None,
    )

    assert str(doc) in context.read_file_ids
    by_file = _telemetry(context)["evidence_snippets_by_file"][str(doc)]
    assert by_file == ["[survey.pdf p.1]\n调查摘要 记录"]
    assert "paginated_fallback" in _log_sources(context)


# ---------------------------------------------------------------------------
# Caps, dedupe, negative cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_per_file_cap_and_global_cap(monkeypatch, tmp_path) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    texts = {n: f"page content {n}" for n in range(1, 13)}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 12)
    search = _make_search()
    context = SearchContext()

    await search._agentic_retrieve(
        "content", _reqs(), [str(first), str(second)], context, paths=None,
    )

    by_file = _telemetry(context)["evidence_snippets_by_file"]
    assert len(by_file[str(first)]) == AgenticSearch._EVIDENCE_SNIPPET_MAX_PER_FILE
    assert len(by_file[str(second)]) == AgenticSearch._EVIDENCE_SNIPPET_MAX_PER_FILE
    assert sum(len(v) for v in by_file.values()) <= AgenticSearch._EVIDENCE_SNIPPET_MAX_COUNT
    assert len(_telemetry(context)["evidence_snippets"]) <= AgenticSearch._EVIDENCE_SNIPPET_MAX_COUNT


@pytest.mark.asyncio
async def test_identical_page_bodies_stay_distinct_by_page_prefix(
    monkeypatch, tmp_path,
) -> None:
    doc = tmp_path / "repeated.pdf"
    texts = {1: "same identical line", 2: "same identical line"}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 2)
    search = _make_search()
    context = SearchContext()

    await search._agentic_retrieve(
        "identical", _reqs(), [str(doc)], context, paths=None,
    )

    # Per-page provenance prefixes make same-body pages distinct entries;
    # dedupe applies to identical recorded text (see next test).
    by_file = _telemetry(context)["evidence_snippets_by_file"][str(doc)]
    assert by_file == [
        "[repeated.pdf p.1]\nsame identical line",
        "[repeated.pdf p.2]\nsame identical line",
    ]


def test_identical_recorded_text_deduped_per_file(tmp_path) -> None:
    doc = str(tmp_path / "twice.md")
    context = SearchContext()

    AgenticSearch._record_file_snippet(context, doc, "identical recorded text")
    AgenticSearch._record_file_snippet(context, doc, "identical recorded text")
    AgenticSearch._record_file_snippet(context, doc, "different text")

    by_file = _telemetry(context)["evidence_snippets_by_file"][doc]
    assert by_file == ["identical recorded text", "different text"]


@pytest.mark.asyncio
async def test_blank_pages_record_nothing(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "blank.pdf"
    monkeypatch.setattr(
        DocumentExtractor, "extract_pages",
        lambda _fp, pages: [_page(n, "   ") for n in pages],
    )
    _patch_reader(monkeypatch, 3)
    search = _make_search()
    context = SearchContext()

    await search._agentic_retrieve(
        "anything", _reqs(), [str(doc)], context, paths=None,
    )

    assert str(doc) not in context.read_file_ids
    assert "evidence_snippets_by_file" not in _telemetry(context)
    assert not _telemetry(context).get("evidence_snippets")
    assert not [
        log for log in context.retrieval_logs
        if log.tool_name == "deep_file_extract"
    ]


@pytest.mark.asyncio
async def test_extraction_failure_records_nothing(monkeypatch, tmp_path) -> None:
    doc = tmp_path / "broken.pdf"

    def _boom(_fp, _pages):
        raise OSError("extractor unavailable")

    monkeypatch.setattr(DocumentExtractor, "extract_pages", _boom)
    _patch_reader(monkeypatch, 4)
    search = _make_search()
    _patch_outline_pipeline(monkeypatch, search, selected_pages=set())

    async def _no_outline(_fp, _tp):
        return ("", [])

    async def _no_content(_fp, _query, **_kwargs):
        return None

    search._build_sampled_outline = _no_outline
    search._extract_non_paginated_content = _no_content

    def _no_fallback(_files, **_kwargs):
        return {}

    search._broad_fallback_pages = _no_fallback
    context = SearchContext()

    await search._agentic_retrieve(
        "anything", _reqs(), [str(doc)], context, paths=None,
    )

    assert str(doc) not in context.read_file_ids
    assert "evidence_snippets_by_file" not in _telemetry(context)
    assert not _telemetry(context).get("evidence_snippets")


# ---------------------------------------------------------------------------
# Exact route and non-exact route (D7)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_exact_route_marks_file_read_and_records_block(tmp_path) -> None:
    doc = tmp_path / "notes.md"
    block = "[notes.md exact matches]\n记录条目 Vela-2231 归档编号 88"
    search = _make_search()
    context = SearchContext()

    evidence = await search._build_prior_observations(
        "Vela-2231 的归档编号", [str(doc)],
        {str(doc): ["记录条目 Vela-2231 归档编号 88"]},
        context, exact_snippets_only=True,
    )

    assert "Vela-2231" in evidence
    assert str(doc) in context.read_file_ids
    assert _telemetry(context)["evidence_snippets_by_file"][str(doc)] == [block]


@pytest.mark.asyncio
async def test_non_exact_route_does_not_mark_grep_only_files(
    monkeypatch, tmp_path,
) -> None:
    grep_only = tmp_path / "grep_only.md"
    search = _make_search()

    async def _extract(_fp, _query, **_kwargs):
        # The file surfaces in grep results but yields no extractable text,
        # so it is never actually read during retrieval.
        return None

    search._extract_non_paginated_content = _extract
    context = SearchContext()

    evidence = await search._build_prior_observations(
        "matched line", [str(grep_only)],
        {str(grep_only): ["matched line in file"]},
        context, exact_snippets_only=False,
    )

    # Grep blocks are preserved in the warm-start evidence...
    assert "matched line in file" in evidence
    # ...but D7 holds: a grep-hit file that was never extracted stays out of
    # read_file_ids and the per-file aggregation.
    assert str(grep_only) not in context.read_file_ids
    assert str(grep_only) not in _telemetry(context).get("evidence_snippets_by_file", {})


# ---------------------------------------------------------------------------
# Loop delta provenance rules and _record_evidence_snippet gating
# ---------------------------------------------------------------------------


def test_loop_delta_file_path_gating(tmp_path) -> None:
    """The loop delta passes file_path only for non-paginated files.

    The call site selects ``file_path=None`` for paginated harvests (whole
    document re-extraction is not page-level evidence) and ``file_path=fp``
    otherwise; this pins the gating behaviour of the shared recorder.
    """
    paginated = str(tmp_path / "report.pdf")
    plain = str(tmp_path / "minutes.txt")
    context = SearchContext()

    AgenticSearch._record_evidence_snippet(context, "pdf harvest", file_path=None)
    AgenticSearch._record_evidence_snippet(context, "txt harvest", file_path=plain)

    assert _telemetry(context)["evidence_snippets_by_file"] == {plain: ["txt harvest"]}
    assert _telemetry(context)["evidence_snippets"] == ["pdf harvest", "txt harvest"]
    assert not paginated.endswith(".txt")


# ---------------------------------------------------------------------------
# Fallback cluster raw snippets (SPE2) and D6 ordering
# ---------------------------------------------------------------------------


def test_answer_cluster_uses_raw_snippets_when_provided() -> None:
    cluster = AgenticSearch._make_answer_cluster(
        "query about readings", "synthesized answer", "DS",
        file_paths=["/c/first.pdf", "/c/second.txt"],
        file_snippets={
            "/c/second.txt": ["[second.txt p.1]\nraw second"],
        },
    )

    assert cluster.evidences[0].snippets == ["synthesized answer"]
    assert cluster.evidences[1].snippets == ["[second.txt p.1]\nraw second"]
    assert cluster.search_results == ["/c/first.pdf", "/c/second.txt"]


def test_answer_cluster_without_file_snippets_matches_original() -> None:
    cluster = AgenticSearch._make_answer_cluster(
        "query", "answer", "FS", file_paths=["/c/a.md", "/c/b.md"],
    )

    assert cluster.evidences[0].snippets == ["answer"]
    assert cluster.evidences[1].snippets == []
    assert cluster.evidences[0].summary == "answer"
    assert cluster.evidences[1].summary == "answer"


def test_answer_cluster_raw_wins_over_answer_for_first_file() -> None:
    cluster = AgenticSearch._make_answer_cluster(
        "query", "answer", "FS", file_paths=["/c/a.pdf"],
        file_snippets={"/c/a.pdf": ["[a.pdf p.4]\nraw a"]},
    )

    assert cluster.evidences[0].snippets == ["[a.pdf p.4]\nraw a"]


def test_order_fallback_files_evidence_order_then_dictionary_order() -> None:
    ordered = AgenticSearch._order_fallback_files(
        {"/c/zeta.md", "/c/alpha.md", "/c/delta.md"},
        {"/c/delta.md": ["raw"], "/c/alpha.md": []},
    )

    assert ordered == ["/c/delta.md", "/c/alpha.md", "/c/zeta.md"]


def test_order_fallback_files_without_evidence_is_deterministic() -> None:
    first = AgenticSearch._order_fallback_files(
        {"/c/zeta.md", "/c/alpha.md"}, {},
    )
    second = AgenticSearch._order_fallback_files(
        {"/c/alpha.md", "/c/zeta.md"}, {},
    )

    assert first == second == ["/c/alpha.md", "/c/zeta.md"]


# ---------------------------------------------------------------------------
# Rich rendering shows raw quotes, not the empty-evidence notice
# ---------------------------------------------------------------------------


def test_renderer_shows_raw_page_quotes() -> None:
    context = SearchContext()
    context.answer = "synthesized answer"
    context.cluster = AgenticSearch._make_answer_cluster(
        "query", "synthesized answer", "DS", file_paths=["/c/report.pdf"],
        file_snippets={"/c/report.pdf": ["[report.pdf p.7]\n原始页面文字"]},
    )

    rendered = render_search_response(context, max_evidence=5)

    assert "[report.pdf p.7]" in rendered
    assert "原始页面文字" in rendered
    assert "No source snippet was recorded in the search context." not in rendered


def test_renderer_without_evidence_keeps_notice() -> None:
    context = SearchContext()
    context.answer = "answer"
    context.cluster = None

    rendered = render_search_response(context, max_evidence=5)

    assert "No source snippet was recorded in the search context." in rendered


# ---------------------------------------------------------------------------
# Switch-off parity with pre-fix behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_switch_off_restores_pre_fix_paginated_behaviour(
    monkeypatch, tmp_path,
) -> None:
    doc = tmp_path / "legacy.pdf"
    texts = {1: "legacy page one", 2: "legacy page two"}
    monkeypatch.setattr(DocumentExtractor, "extract_pages", _page_extractor(texts))
    _patch_reader(monkeypatch, 2)
    monkeypatch.setattr(search_module, "_DEEP_PAGINATED_EVIDENCE", False)
    search = _make_search()
    context = SearchContext()

    result = await search._agentic_retrieve(
        "legacy", _reqs(), [str(doc)], context, paths=None,
    )

    # Evidence string still carries the pages (unchanged), but no read
    # marking, no snippet telemetry, no by_file aggregation, no log.
    assert "legacy page one" in result.evidence
    assert str(doc) not in context.read_file_ids
    assert "evidence_snippets_by_file" not in _telemetry(context)
    assert not _telemetry(context).get("evidence_snippets")
    assert not [log for log in context.retrieval_logs if log.tool_name == "deep_file_extract"]


@pytest.mark.asyncio
async def test_switch_off_restores_pre_fix_exact_behaviour(
    monkeypatch, tmp_path,
) -> None:
    doc = tmp_path / "legacy.md"
    search = _make_search()
    monkeypatch.setattr(search_module, "_DEEP_PAGINATED_EVIDENCE", False)
    context = SearchContext()

    await search._build_prior_observations(
        "legacy query", [str(doc)],
        {str(doc): ["legacy matched line"]},
        context, exact_snippets_only=True,
    )

    assert str(doc) not in context.read_file_ids
    assert "evidence_snippets_by_file" not in _telemetry(context)
    assert context.retrieval_logs[0].tool_name == "exact_match_snippet"


def test_switch_off_flag_defaults_to_true() -> None:
    assert search_module._DEEP_PAGINATED_EVIDENCE is True
    assert search_module._ANSWER_CLUSTER_RAW_SNIPPETS is True

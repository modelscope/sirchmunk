# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import ast
import contextlib
import contextvars
import hashlib
import json
import logging
import math
import os
import re
import statistics
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

from sirchmunk.answer_policy import (
    DEFAULT_ANSWER_POLICY,
    AnswerPolicy,
)
from sirchmunk.base import BaseSearch
from sirchmunk.learnings.knowledge_base import KnowledgeBase
from sirchmunk.utils.document_extractor import DocumentExtractor
from sirchmunk.llm.openai_chat import OpenAIChat
from sirchmunk.llm.prompts import (
    KEYWORD_QUERY_PLACEHOLDER,
    generate_keyword_extraction_prompt,
    FAST_QUERY_ANALYSIS,
    FAST_QUERY_ANALYSIS_WITH_CATALOG,
    ROI_RESULT_SUMMARY,
    ROI_LOOKUP_SYNTHESIS,
    ROI_COMPUTATION_SYNTHESIS,
    ROI_COMPARISON_SYNTHESIS,
    DOC_SUMMARY,
    DOC_CHUNK_SUMMARY,
    DOC_MERGE_SUMMARIES,
    DEEP_DATA_REQUIREMENTS,
    DEEP_PAGE_SELECT,
    DEEP_CHECK_REQUIREMENTS,
    DEEP_TOC_ANALYSIS,
    QUERY_INTELLIGENCE_PROMPT,
)
from sirchmunk.schema.query_intelligence import QueryIntelligence
from sirchmunk.renderers.search_response import render_search_response
from sirchmunk.retrieve.confidence import (
    ConfidenceDecision,
    ConfidenceFusionPolicy,
    LexicalConfidenceFeatures,
    calibrate_lexical_features,
    calibrate_match_score,
)
from sirchmunk.retrieve.text_retriever import GrepRetriever
from sirchmunk.scheduler.evolver import KnowledgeEvolver
from sirchmunk.schema.knowledge import (
    AbstractionLevel,
    EvidenceUnit,
    KnowledgeCluster,
    Lifecycle,
)
from sirchmunk.schema.search_context import SearchContext
from sirchmunk.storage.knowledge_storage import KnowledgeStorage
from sirchmunk.utils.constants import DEFAULT_SIRCHMUNK_WORK_PATH, GREP_TIMEOUT
from sirchmunk.utils.embedding_util import EmbeddingUtil
from sirchmunk.utils.deps import check_dependencies
from sirchmunk.utils.access_policy import (
    cache_partition, cached_sources_allowed, current_policy, guard_source,
    open_source, read_source_text, require_source, scoped_search, source_allowed,
)
from sirchmunk.utils import create_logger, LogCallback
from loguru import logger as _loguru_logger
from sirchmunk.utils.install_rga import install_rga
from sirchmunk.utils.utils import (
    KeywordValidation,
    extract_fields,
)

# Only for quick simple-chat intent detection to reduce unnecessary LLM calls
_CHAT_QUERY_RE = re.compile(
    r"^("
    # Greetings (ZH / EN / pinyin / JA / KO)
    r"你好|您好|嗨|哈喽|喂|早上好|下午好|晚上好|早安|午安|晚安"
    r"|hello|hi|hey|howdy|greetings|yo"
    r"|nihao|ni\s*hao"
    r"|good\s*(morning|afternoon|evening|night)"
    r"|こんにちは|こんばんは|おはよう"
    r"|안녕하세요|안녕"
    # Identity / capability
    r"|who\s+are\s+you|what\s+are\s+you|你是谁|你是什么"
    r"|介绍.*你自己|tell\s+me\s+about\s+yourself"
    r"|what\s+can\s+you\s+do|你能做什么|你会什么"
    # Small talk
    r"|how\s+are\s+you|你好吗|你怎么样|what'?s\s+up"
    # Thanks
    r"|thank\s*you|thanks|谢谢|感谢|多谢"
    # Goodbye
    r"|bye|goodbye|再见|拜拜|see\s+you"
    # Ping / test
    r"|test(ing)?|ping"
    r")[\s!！？?。.，,~～…]*$",
    re.IGNORECASE,
)

_CHAT_RESPONSE_SYSTEM = (
    "You are Sirchmunk, an intelligent document search and analysis assistant. "
    "The user sent a conversational message (greeting, identity question, etc.) "
    "rather than a search query. Respond naturally and helpfully in 1-3 sentences. "
    "Reply in the same language as the user's message."
)

_NO_RESULTS_MESSAGE = "No results found."

# Soft-similarity threshold for gradient cluster reuse (P2)
_SOFT_SIM_THRESHOLD = 0.65


class _PathScope:
    """Immutable search-path scope for filtering compile artifacts.

    Resolves the provided search paths into absolute file paths and
    directory prefixes, then offers ``contains()`` to test whether a
    given artifact path falls within this scope.

    When the scope is empty (no paths provided), ``contains()`` always
    returns True — i.e. *no filtering* is applied.
    """

    __slots__ = ("_files", "_dirs", "_empty")

    def __init__(self, search_paths: Optional[List[str]] = None) -> None:
        files: Set[str] = set()
        dirs: List[str] = []
        if search_paths:
            for p in search_paths:
                resolved = str(Path(p).expanduser().resolve())
                if Path(resolved).is_file():
                    files.add(resolved)
                elif Path(resolved).is_dir():
                    dirs.append(
                        resolved if resolved.endswith(os.sep)
                        else resolved + os.sep
                    )
                else:
                    files.add(resolved)
        self._files = frozenset(files)
        self._dirs = tuple(dirs)
        self._empty = not files and not dirs

    def contains(self, file_path: str) -> bool:
        """Return True when *file_path* falls within the search scope."""
        if not source_allowed(file_path):
            return False
        if self._empty:
            return True
        if not file_path:
            return False
        resolved = str(Path(file_path).expanduser().resolve())
        if resolved in self._files:
            return True
        return any(resolved.startswith(d) for d in self._dirs)

    @property
    def is_empty(self) -> bool:
        return self._empty

# Pure tree search mode for ablation experiments.
# When enabled, search relies solely on tree index navigation, skipping rga keyword search.
_PURE_TREE_SEARCH: bool = os.getenv("SIRCHMUNK_PURE_TREE_SEARCH", "false").lower() == "true"


def _deep_retrieval_profile() -> str:
    """Return the per-search DEEP retrieval profile.

    Read dynamically because experiment arms switch the profile inside one
    Python process.  ``legacy_keyword`` is a true lexical-only ablation; all
    public output and answer-resolution behavior remains shared.
    """
    profile = os.getenv(
        "SIRCHMUNK_DEEP_RETRIEVAL_PROFILE", "multipath",
    ).strip().lower()
    return profile if profile in {"multipath", "legacy_keyword"} else "multipath"

# Prior-warmed agentic loop for DEEP synthesis. When enabled (default), the
# parallel prior (Phases 1-3) warm-starts a single stateful agent loop that
# both retrieves and answers, replacing the split extract-then-synthesize
# path (Phase 4 digestion + Phase 4.5 synthesis). Set to "false" to fall back
# to the legacy split pipeline for ablation/regression comparison.
_AGENTIC_LOOP_MODE: bool = os.getenv("SIRCHMUNK_AGENTIC_LOOP", "true").lower() == "true"

# Zero-hit rescue: when every retrieval probe returns empty, retry once with
# decomposed (unigram/bigram) keywords and a relaxed dir-scan acceptance level.
_ZERO_HIT_RESCUE: bool = os.getenv("LENS_ZERO_HIT_RESCUE", "true").lower() == "true"

# ReAct exploration fallback (SelfCorrect S5): when all recovery strategies are
# exhausted with zero evidence, run a bounded free-exploration ReAct session to
# discover candidate files, then re-extract evidence through the DEEP chain.
_REACT_EXPLORE_FALLBACK: bool = os.getenv("LENS_REACT_EXPLORE_FALLBACK", "true").lower() == "true"

# Answer span calibration: one lightweight LLM pass that replaces the final
# answer span with the minimal span copied verbatim from the gathered evidence.
_SPAN_CALIBRATION: bool = os.getenv("LENS_SPAN_CALIBRATION", "true").lower() == "true"

# Loop-mode answer resolution stack (Phase 4.9). The prior-warmed agentic loop
# bypasses the legacy split-path exit checks (Phases 4.6-4.8), so each layer
# below restores one exit discipline, re-anchored on the loop's own evidence.
# D0: reject chain-of-thought narration leaking into the final answer span.
_LOOP_ANSWER_HYGIENE: bool = os.getenv("LENS_LOOP_ANSWER_HYGIENE", "true").lower() == "true"
# D1: evidence-anchored answer resolution — re-select the final span verbatim
# from the evidence, at the granularity the question's target slot asks for.
_ANSWER_RESOLUTION: bool = os.getenv("LENS_ANSWER_RESOLUTION", "true").lower() == "true"
# D2: typed comparison verification — deterministic date/number comparison for
# comparison questions; the draft is overridden only on a clean parse.
_TYPED_COMPARISON: bool = os.getenv("LENS_TYPED_COMPARISON", "true").lower() == "true"
# D3: target-slot verification retry — one constrained re-ask when the slot
# verifier rejects the answer's type.
_SLOT_VERIFY_RETRY: bool = os.getenv("LENS_SLOT_VERIFY_RETRY", "true").lower() == "true"

# P0-1: evidence triage — reduce warm-start noise before agentic loop.
_EVIDENCE_TRIAGE: bool = os.getenv("LENS_EVIDENCE_TRIAGE", "true").lower() == "true"

# Plan E: computation trace verification. The answering LLM discloses the exact
# numeric operands and operation it used; Python re-computes deterministically
# and corrects the final number. This replaces corpus-specific row/column regex
# with a general "LLM extracts operands (semantic), code does arithmetic
# (mechanical)" division of labour, and stays grounded by requiring operands to
# appear in the evidence. Disable to fall back to inline-expression checking.
_COMPUTATION_TRACE: bool = os.getenv("LENS_COMPUTATION_TRACE", "true").lower() == "true"

# DEEP-mode paginated evidence recording. Paginated files (.pdf) go through
# page-extraction branches that historically bypassed evidence telemetry, so
# pages actually read never reached ``read_file_ids`` / ``evidence_snippets``
# and downstream consumers saw an empty evidence chain. When enabled, the
# three paginated extraction branches record per-page evidence, and the exact
# grep-snippet route marks its files read. Disable to fall back to the
# previous behaviour where paginated reads were invisible to telemetry.
_DEEP_PAGINATED_EVIDENCE: bool = os.getenv("LENS_DEEP_PAGINATED_EVIDENCE", "true").lower() == "true"

# Answer-cluster raw snippets. The unified fallback cluster historically
# stuffed the synthesized answer into ``evidences[0].snippets``. When
# enabled, per-file raw extraction snippets (``evidence_snippets_by_file``)
# replace the answer text so citations carry real document excerpts.
_ANSWER_CLUSTER_RAW_SNIPPETS: bool = os.getenv("LENS_ANSWER_CLUSTER_RAW_SNIPPETS", "true").lower() == "true"

# Phase 1A: Format-agnostic retrieval — use snippet content (not filename
# semantics) to score files and extract articles from JSON-lines shards.
# Fixes catastrophic recall failure on corpora with meaningless filenames
# (e.g. wiki_00, wiki_01) while preserving existing .txt-based behaviour.
_FORMAT_AGNOSTIC_RETRIEVAL: bool = os.getenv("LENS_FORMAT_AGNOSTIC_RETRIEVAL", "true").lower() == "true"

# Phase 2: Search Depth Enhancement + Hop-Aware Strategy. When enabled,
# multi-hop queries dynamically receive expanded search budgets (more files,
# more ReAct loops, more bridge probe rounds/terms), an evidence sufficiency
# check drives continued exploration, and bridge questions get a forced
# second-hop entity search. Disabling reverts all parameters to their
# original conservative defaults.
_SEARCH_DEPTH_ENHANCEMENT: bool = os.getenv("LENS_SEARCH_DEPTH_ENHANCEMENT", "true").lower() == "true"

# Phase 4.7: loop-path bridge re-search. The posterior-driven second-hop
# mechanism (_bridge_research) was reachable only from the legacy split path
# and never ran once the agentic loop became the default. When enabled, a
# bridge question whose loop answer may rest on an unresolved first hop gets
# one corpus-wide re-search for the bridging entity and a re-synthesis.
# Off by default: it spends extra oracle calls on every bridge question, so a
# consumer opts into that cost/quality trade explicitly.
_LOOP_BRIDGE_RESEARCH: bool = os.getenv("LENS_LOOP_BRIDGE_RESEARCH", "false").lower() == "true"

# Common English stop-words filtered out during keyword coverage computation.
_STOP_WORDS: frozenset = frozenset({
    "the", "is", "a", "an", "of", "in", "for", "to", "and", "or",
    "what", "how", "which", "does", "was", "were", "has", "have", "had",
    "do", "did", "are", "be", "been", "by", "with", "from", "this",
    "that", "it", "its", "on", "at", "as", "not", "no",
})


@dataclass
class SoftClusterHit:
    """Signals from clusters that are related but below the hard reuse threshold.

    Carries structured hints (keywords, file paths, background context) that
    downstream retrieval phases can exploit without short-circuiting the search.
    """

    patterns: List[str]
    file_paths: List[str]
    context_summary: str
    cluster_ids: List[str]


@dataclass
class KnowledgeProbeResult:
    """Rich result from knowledge cache probing (P3).

    Replaces the flat ``List[str]`` that ``_probe_knowledge_cache`` used to return.
    """

    file_paths: List[str]
    extra_keywords: List[str]
    background_context: str


@dataclass
class CompileHints:
    """Zero-LLM hints gathered from compile manifest and tree cache (P4)."""

    file_paths: List[str]
    extra_keywords: List[str]


@dataclass
class CompileArtifacts:
    """Compile artifact availability context for adaptive activation in FAST mode.

    Created once at the start of ``_search_fast()`` via
    ``_detect_compile_artifacts()`` and threaded through all pipeline steps.
    Each step checks the relevant field and falls back gracefully when the
    artifact is absent.
    """

    catalog: Optional[List[Dict[str, str]]]
    catalog_map: Dict[str, Dict[str, str]]  # path -> catalog entry for O(1) lookup
    tree_indexer: Optional[Any]  # DocumentTreeIndexer (lazy import)
    tree_available_paths: Set[str]  # file paths that have cached tree indices
    manifest_map: Dict[str, Any] = field(default_factory=dict)  # {path: FileManifestEntry}
    summary_index: Optional[Any] = None  # CompileSummaryIndex (lazy-loaded)
    topic_map: Optional[Any] = None  # CorpusTopicMap (tree-title cross-document routing)


@dataclass
class DataRequirements:
    """Pre-retrieval analysis of what data points a query needs."""

    data_points: List[str]
    likely_sources: List[str]
    formula: Optional[str]
    time_period: Optional[str]
    intent: str
    expected_answer_type: str = ""
    target_slot: str = ""
    answer_constraints: List[str] = field(default_factory=list)
    hop_type: str = "single"
    """Query hop structure: 'single', 'bridge', or 'comparison'."""


@dataclass
class RetrievalResult:
    """Output of the agentic retrieval loop."""

    evidence: str
    pages_extracted: Dict[str, List[int]]
    is_complete: bool
    rounds_used: int
    ledger: Optional[List[Dict[str, Any]]] = None
    """Per-requirement facts resolved during evidence digestion; each entry
    carries requirement, value, a verbatim support quote, and source file so
    synthesis can assemble the answer along a pre-digested reasoning chain
    instead of rebuilding it from the raw evidence pile."""


class _TreeNavCache:
    """Per-search-session cache for tree navigation results.

    Avoids duplicate LLM navigation calls for the same file+query pair.
    Created at the start of each ``_search_fast()`` invocation and reset
    per search session.
    """

    __slots__ = ("_store",)

    def __init__(self) -> None:
        self._store: Dict[str, Optional[List[Any]]] = {}

    @staticmethod
    def _key(file_path: str, query: str) -> str:
        import hashlib
        return hashlib.md5(cache_partition(f"{file_path}:{query}").encode()).hexdigest()

    def get(self, file_path: str, query: str) -> Optional[List[Any]]:
        """Retrieve cached navigation leaves for a file+query pair."""
        key = self._key(file_path, query)
        return self._store.get(key)

    def has(self, file_path: str, query: str) -> bool:
        """Check whether a cached result exists."""
        return self._key(file_path, query) in self._store

    def put(self, file_path: str, query: str, leaves: Optional[List[Any]]) -> None:
        """Store navigation leaves for a file+query pair."""
        self._store[self._key(file_path, query)] = leaves


class _PhaseTaggedUsageList(list):
    """A usage list that stamps each appended usage with the active phase.

    The DEEP pipeline appends LLM usage dicts from ~20 call sites. Rather than
    thread a phase label through every one, this list reads the owner's
    ``_current_phase`` at append time and attaches it as a ``_phase`` key on a
    shallow copy of the usage. Token accounting that sums ``total_tokens`` is
    unaffected; only an extra string key is added, enabling per-phase token
    attribution downstream. Non-dict usages are stored unchanged.
    """

    def __init__(self, owner: Any) -> None:
        super().__init__()
        self._owner = owner

    def append(self, usage: Any) -> None:  # type: ignore[override]
        phase = getattr(self._owner, "_current_phase", "unattributed")
        if isinstance(usage, dict):
            tagged = dict(usage)
            tagged.setdefault("_phase", phase)
            super().append(tagged)
        else:
            super().append(usage)


# Per-search usage/phase isolation. The searcher instance is shared across
# concurrently evaluated samples (each an asyncio Task), so an instance-level
# usage list and phase string are contaminated across tasks: one sample's
# token slice would swallow the appends of every concurrent sample, inflating
# reported tokens/calls by the concurrency degree. asyncio copies the
# contextvars context at task creation, so backing these with ContextVars and
# rebinding them at each ``search()`` entry gives every task its own isolated
# usage buffer and phase marker without touching the many append call sites.
_USAGE_CONTEXT: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "sirchmunk_llm_usages", default=None,
)
_PHASE_CONTEXT: contextvars.ContextVar = contextvars.ContextVar(
    "sirchmunk_current_phase", default="unattributed",
)


class AgenticSearch(BaseSearch):

    def __init__(
        self,
        llm: Optional[OpenAIChat] = None,
        embedding: Optional[EmbeddingUtil] = None,
        work_path: Optional[Union[str, Path]] = None,
        paths: Optional[Union[str, Path, List[str], List[Path]]] = None,
        verbose: bool = True,
        log_callback: LogCallback = None,
        reuse_knowledge: bool = True,
        enable_knowledge_evolution: bool = False,
        answer_policy: Optional[AnswerPolicy] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # How weak answers are reported is the caller's decision, not the
        # retrieval chain's: the default keeps the honest-refusal contract,
        # while an evaluation harness supplies a policy of its own.
        self.answer_policy: AnswerPolicy = answer_policy or DEFAULT_ANSWER_POLICY

        # Normalise and store default search paths
        if paths is not None:
            if isinstance(paths, (str, Path)):
                self.paths: Optional[List[str]] = [str(Path(paths).expanduser().resolve())]
            else:
                self.paths = [str(Path(p).expanduser().resolve()) for p in paths]
        else:
            self.paths = None

        _env_work = os.getenv("SIRCHMUNK_WORK_PATH")
        default_wp = os.path.expanduser(_env_work) if _env_work else DEFAULT_SIRCHMUNK_WORK_PATH
        work_path = work_path or default_wp
        self.work_path: Path = Path(work_path).expanduser().resolve()

        self.llm: OpenAIChat = llm or OpenAIChat(
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
            model=os.getenv("LLM_MODEL_NAME", "gpt-5.2"),
            log_callback=log_callback,
        )

        self.grep_retriever: GrepRetriever = GrepRetriever(work_path=self.work_path)
        self._confidence_policy = ConfidenceFusionPolicy()

        # Create bound logger with callback - returns AsyncLogger instance
        self._log_callback: LogCallback = log_callback
        self._logger = create_logger(log_callback=log_callback, enable_async=True)

        # Pass log_callback to KnowledgeBase so it can also log through the same callback
        self.knowledge_base = KnowledgeBase(
            llm=self.llm,
            work_path=self.work_path,
            log_callback=log_callback
        )

        # Initialize KnowledgeManager for persistent storage
        self.knowledge_storage = KnowledgeStorage(work_path=str(self.work_path))

        # Load historical knowledge clusters from cache
        self._load_historical_knowledge()

        self.verbose: bool = verbose

        # Phase-tagged, per-search-isolated usage accounting. The concrete
        # list and the active phase live in ContextVars (see module top), so
        # concurrent evaluation tasks never share a buffer. ``search()`` rebinds
        # a fresh list per call; the ``llm_usages`` / ``_current_phase``
        # properties resolve to the current task's values, keeping the ~20
        # append sites and token-slice logic unchanged.
        _USAGE_CONTEXT.set(_PhaseTaggedUsageList(self))
        _PHASE_CONTEXT.set("unattributed")

        # Maximum number of queries to keep per cluster (FIFO strategy)
        self.max_queries_per_cluster: int = 5

        # Initialize embedding client for cluster reuse.
        # EmbeddingUtil.__init__ is cheap (stores config only).
        # start_loading() is called immediately so the background thread
        # can download / construct the model while the first search runs.
        # By the time the search finishes and needs to persist the cluster
        # embedding, the model is typically ready.
        self.embedding_client = None
        self.cluster_sim_threshold: float = kwargs.pop('cluster_sim_threshold', 0.85)
        self.cluster_sim_top_k: int = kwargs.pop('cluster_sim_top_k', 3)
        if reuse_knowledge:
            try:
                # Use provided embedding instance if available
                if embedding is not None:
                    self.embedding_client = embedding
                    self.embedding_client.start_loading()
                    _loguru_logger.info(
                        f"Using provided embedding client (model={self.embedding_client.model_id or 'default'}, cache_dir={self.embedding_client._cache_dir or 'default'})"
                    )
                else:
                    embedding_cache = os.getenv("EMBEDDING_CACHE_DIR")
                    cache_dir = (
                        os.path.expanduser(embedding_cache)
                        if embedding_cache
                        else str(self.work_path / ".cache" / "models")
                    )
                    embedding_model_id = os.getenv("EMBEDDING_MODEL_ID")
                    self.embedding_client = EmbeddingUtil(
                        model_id=embedding_model_id,
                        cache_dir=cache_dir
                    )
                    self.embedding_client.start_loading()
                    _loguru_logger.info(
                        f"Embedding client created (model={embedding_model_id or 'default'}, cache_dir={cache_dir}), background model loading started"
                    )
            except Exception as e:
                _loguru_logger.error(
                    f"Failed to initialize embedding client: {e}. "
                    "Knowledge cluster embeddings will NOT be stored. "
                    "Ensure sentence-transformers, torch, and modelscope are installed."
                )
                self.embedding_client = None
        else:
            _loguru_logger.info(
                "Knowledge reuse disabled (reuse_knowledge=False). "
                "Embeddings will not be computed."
            )

        if not check_dependencies():
            _loguru_logger.info("Installing rga (ripgrep-all) and rg (ripgrep)...")
            install_rga()

        # Suppress noisy pypdf warnings about malformed PDF cross-references.
        # pypdf._reader emits logging.warning() for "Ignoring wrong pointing object".
        logging.getLogger("pypdf._reader").setLevel(logging.ERROR)

        # ---- Format-agnostic retrieval state (Phase 1A) ----
        # Maps shard file path -> list of article IDs discovered in snippets.
        # Populated during snippet scoring, consumed during extraction.
        self._snippet_article_map: Dict[str, List[str]] = {}
        # Cache for _is_jsonlines_corpus detection results.
        self._jsonlines_cache: Dict[str, bool] = {}

        # ---- Agentic (ReAct) components (lazy-initialised on first use) ----
        self._tool_registry = None
        self._dir_scanner = None

        # ---- Spec-path cache for per-search-path context ----
        self.spec_path: Path = self.work_path / ".cache" / "spec"
        self.spec_path.mkdir(parents=True, exist_ok=True)
        self._spec_lock = asyncio.Lock()  # guards concurrent spec writes

        # LLM-piggybacked multi-source intent score, populated by
        # _probe_keywords from the same Phase 1 keyword-extraction
        # response.  None means the LLM block was missing/unparseable
        # and callers should fall back to the heuristic.
        self._multi_source_intent: Optional[float] = None

        self._background_tasks = set()  # For scheduler tasks
        # ---- Knowledge evolution ----
        self.knowledge_evolver: Optional[KnowledgeEvolver] = None
        # Since knowledge evolution relies on the embedding client,
        # we only enable it when enable_knowledge_evolution=True and
        # self.embedding_client is not None.
        if enable_knowledge_evolution and self.embedding_client is not None:
            self.knowledge_evolver = KnowledgeEvolver(
                llm=self.llm,
                embedding=self.embedding_client,
                knowledge_storage=self.knowledge_storage,
                work_path=self.work_path,
                log_callback=log_callback
            )
            _loguru_logger.info("Knowledge evolution enabled (knowledge_evolver initialized)")
        else:
            _loguru_logger.info("Knowledge evolution disabled")

    def update_log_callback(self, log_callback: LogCallback = None) -> None:
        """Replace the per-request log callback on all sub-components.

        This allows a singleton ``AgenticSearch`` instance to stream logs
        through a different WebSocket / callback on every request without
        having to reconstruct heavy resources (embedding model, knowledge
        storage, etc.).
        """
        self._log_callback = log_callback
        self._logger = create_logger(log_callback=log_callback, enable_async=True)

        self.llm._logger = create_logger(log_callback=log_callback, enable_async=False)
        self.llm._logger_async = create_logger(log_callback=log_callback, enable_async=True)

        self.knowledge_base.log_callback = log_callback
        self.knowledge_base._log = create_logger(log_callback=log_callback, enable_async=True)

        # Reset per-request token accounting
        self.llm_usages = _PhaseTaggedUsageList(self)

    @property
    def llm_usages(self) -> "_PhaseTaggedUsageList":
        """Per-task LLM usage buffer, isolated across concurrent searches.

        Backed by a ContextVar so each asyncio task (one per evaluated sample)
        accumulates only its own usages. Auto-initializes a fresh buffer on
        first access within a context that has none.
        """
        buf = _USAGE_CONTEXT.get()
        if buf is None:
            buf = _PhaseTaggedUsageList(self)
            _USAGE_CONTEXT.set(buf)
        return buf

    @llm_usages.setter
    def llm_usages(self, value: Any) -> None:
        _USAGE_CONTEXT.set(value)

    @property
    def _current_phase(self) -> str:
        return _PHASE_CONTEXT.get()

    @_current_phase.setter
    def _current_phase(self, value: str) -> None:
        _PHASE_CONTEXT.set(value)

    def _resolve_paths(
        self,
        paths: Optional[Union[str, Path, List[str], List[Path]]],
    ) -> List[str]:
        """Resolve and normalise paths with layered fallback.

        Priority (highest → lowest):
            1. Explicit ``paths`` argument  (``search(..., paths=xxx)``)
            2. Instance default ``self.paths``  (constructor ``paths=``)
            3. ``SIRCHMUNK_SEARCH_PATHS`` environment variable (comma-separated)
            4. Current working directory

        Always returns ``List[str]`` so callers need no further coercion.
        """
        if paths is not None:
            if isinstance(paths, (str, Path)):
                return [str(paths)]
            return [str(p) for p in paths]
        if self.paths is not None:
            return list(self.paths)
        env_paths = os.getenv("SIRCHMUNK_SEARCH_PATHS", "")
        if env_paths:
            parsed = [p.strip() for p in env_paths.split(",") if p.strip()]
            if parsed:
                _loguru_logger.info(
                    f"[paths] Using SIRCHMUNK_SEARCH_PATHS: {parsed}"
                )
                return parsed
        cwd = str(Path.cwd())
        _loguru_logger.info(
            f"[paths] No paths provided; using current working directory: {cwd}"
        )
        return [cwd]

    @staticmethod
    def validate_search_paths(
        paths: List[str],
        *,
        require_exists: bool = False,
    ) -> List[str]:
        """Sanitise and validate a list of search paths or URLs.

        Performs cross-platform checks for argument-injection, null-byte
        injection, and (optionally) filesystem existence.  Invalid entries
        are silently dropped with a warning log so that one bad element
        does not abort the entire search.

        Args:
            paths: Raw path/URL strings from the caller.
            require_exists: When *True*, filesystem paths that do not
                exist on disk are also rejected.

        Returns:
            A deduplicated list of safe paths/URLs (order-preserved).
        """
        from urllib.parse import urlparse

        seen: set = set()
        clean: List[str] = []

        for raw in paths:
            p = str(raw).strip()

            if not p:
                continue

            # Null-byte injection
            if "\x00" in p:
                _loguru_logger.warning(
                    f"[validate] Rejected path containing null byte: {p!r}"
                )
                continue

            # Detect URLs and validate separately
            if p.startswith(("http://", "https://", "ftp://", "ftps://")):
                parsed = urlparse(p)
                if not parsed.hostname:
                    _loguru_logger.warning(
                        f"[validate] Rejected malformed URL (no host): {p}"
                    )
                    continue
                if p not in seen:
                    seen.add(p)
                    clean.append(p)
                continue

            # Argument-injection: paths starting with a hyphen can be
            # misinterpreted as CLI flags by rga / ripgrep.
            if p.startswith("-"):
                _loguru_logger.warning(
                    f"[validate] Rejected path starting with hyphen "
                    f"(possible argument injection): {p}"
                )
                continue

            # Resolve to an absolute, normalised path (handles `..`, `~`,
            # symlinks, and mixed separators on Windows).
            try:
                resolved = str(Path(p).expanduser().resolve())
            except (OSError, ValueError) as exc:
                _loguru_logger.warning(
                    f"[validate] Rejected unresolvable path: {p} ({exc})"
                )
                continue

            if require_exists and not os.path.exists(resolved):
                _loguru_logger.warning(
                    f"[validate] Rejected non-existent path: {resolved}"
                )
                continue

            if resolved not in seen:
                seen.add(resolved)
                clean.append(resolved)

        return clean

    def _load_historical_knowledge(self):
        """Load historical knowledge clusters from local cache."""
        try:
            stats = self.knowledge_storage.get_stats()
            cluster_count = stats.get('custom_stats', {}).get('total_clusters', 0)
            _loguru_logger.info(f"Loaded {cluster_count} historical knowledge clusters from cache")
        except Exception as e:
            _loguru_logger.warning(f"Failed to load historical knowledge: {e}")

    async def _try_reuse_cluster(self, query: str, paths: Optional[List[str]] = None) -> Optional[KnowledgeCluster]:
        """Try to reuse existing knowledge cluster based on semantic similarity.

        The method waits (non-blocking) for the embedding model to become
        ready so that reuse works reliably even on the first search call
        within a process.

        Args:
            query: The search query string.
            paths: Optional list of file paths to filter cluster search scope.

        Returns:
            KnowledgeCluster if a suitable cached cluster is found, None otherwise.
        """
        if not self.embedding_client:
            return None

        try:
            # Wait briefly for the model so reuse can work when it's already loading.
            # Use a short timeout to avoid blocking the first request (e.g. in Docker
            # the model may take 30–60s to load; we skip reuse and do full search instead).
            if not self.embedding_client.is_ready():
                self.embedding_client.start_loading()
                try:
                    await self.embedding_client._ensure_model_async(timeout=5)
                except Exception:
                    await self._logger.debug(
                        "Embedding model not ready yet, skipping cluster reuse"
                    )
                    return None

            await self._logger.info("Searching for similar knowledge clusters...")

            query_embedding = (await self.embedding_client.embed([query]))[0]

            similar_clusters = await self.knowledge_storage.search_similar_clusters(
                query_embedding=query_embedding,
                top_k=self.cluster_sim_top_k,
                similarity_threshold=self.cluster_sim_threshold,
                search_paths=paths,
            )

            if not similar_clusters:
                await self._logger.info("No similar clusters found, performing new search...")
                return None

            best_match = similar_clusters[0]
            await self._logger.success(
                f"Found similar cluster: {best_match['name']} "
                f"(similarity: {best_match['similarity']:.3f})"
            )

            existing_cluster = await self.knowledge_storage.get(best_match["id"])
            if not existing_cluster or not cached_sources_allowed(existing_cluster):
                await self._logger.warning("Failed to retrieve authorized cluster, falling back to new search")
                return None

            # Validate cluster has usable content BEFORE mutating it
            content = existing_cluster.content
            if isinstance(content, list):
                content = "\n".join(content)
            if not content:
                await self._logger.warning(
                    f"Cluster {existing_cluster.id} has empty content, falling back to full search"
                )
                return None

            # P3: skip clusters whose cached answer is a refusal
            if self._is_refusal_answer(content):
                await self._logger.info(
                    f"Cluster {existing_cluster.id} contains a refusal answer, "
                    "falling back to full search"
                )
                return None

            # Mutate only after validation passes
            self._add_query_to_cluster(existing_cluster, query)
            existing_cluster.hotness = min(1.0, (existing_cluster.hotness or 0.5) + 0.1)
            existing_cluster.last_modified = datetime.now(timezone.utc)

            # Recompute embedding with updated queries list
            try:
                from sirchmunk.utils.embedding_util import compute_text_hash

                combined_text = self.knowledge_storage.combine_cluster_fields(
                    existing_cluster.queries
                )
                text_hash = compute_text_hash(combined_text)
                embedding_vector = (await self.embedding_client.embed([combined_text]))[0]

                await self.knowledge_storage.store_embedding(
                    cluster_id=existing_cluster.id,
                    embedding_vector=embedding_vector,
                    embedding_model=self.embedding_client.model_id,
                    embedding_text_hash=text_hash,
                )
            except Exception as emb_error:
                await self._logger.warning(f"Failed to update embedding: {emb_error}")

            await self.knowledge_storage.update(existing_cluster)

            # Flush to parquet so the updated cluster is visible to future searches
            try:
                self.knowledge_storage.force_sync()
            except Exception as sync_err:
                await self._logger.warning(f"Parquet force_sync failed: {sync_err}")

            await self._logger.success("Reused existing knowledge cluster")
            return existing_cluster

        except Exception as e:
            await self._logger.warning(
                f"Failed to search similar clusters: {e}. Falling back to full search."
            )
            return None

    async def _try_soft_reuse(
        self, query: str, paths: Optional[List[str]] = None,
    ) -> Optional[SoftClusterHit]:
        """Gradient reuse: extract structured hints from moderately similar clusters.

        Called when ``_try_reuse_cluster`` misses (similarity < hard threshold).
        Uses a softer threshold to find clusters that are *related* but not
        close enough for full reuse.  Returns patterns, file paths, and a
        background context summary that downstream phases can exploit.
        """
        if not self.embedding_client or not self.embedding_client.is_ready():
            return None

        try:
            query_embedding = (await self.embedding_client.embed([query]))[0]
            similar = await self.knowledge_storage.search_similar_clusters(
                query_embedding=query_embedding,
                top_k=5,
                similarity_threshold=_SOFT_SIM_THRESHOLD,
                search_paths=paths,
            )
            if not similar:
                return None

            patterns: List[str] = []
            file_paths: List[str] = []
            context_parts: List[str] = []
            cluster_ids: List[str] = []
            seen_paths: set = set()

            for match in similar:
                cid = match["id"]
                cluster_ids.append(cid)
                c = await self.knowledge_storage.get(cid)
                if not c or not cached_sources_allowed(c):
                    continue
                for p in getattr(c, "patterns", []) or []:
                    if p and p not in patterns:
                        patterns.append(p)
                for ev in getattr(c, "evidences", []):
                    fp = str(getattr(ev, "file_or_url", ""))
                    if fp and fp not in seen_paths and Path(fp).exists():
                        seen_paths.add(fp)
                        file_paths.append(fp)
                content = c.content
                if isinstance(content, list):
                    content = "\n".join(content)
                if content:
                    context_parts.append(str(content)[:500])

            if not patterns and not file_paths:
                return None

            await self._logger.info(
                f"[SoftReuse] {len(similar)} soft hits: "
                f"{len(patterns)} patterns, {len(file_paths)} files"
            )
            return SoftClusterHit(
                patterns=patterns[:10],
                file_paths=file_paths[:10],
                context_summary="\n\n".join(context_parts[:3]),
                cluster_ids=cluster_ids,
            )
        except Exception:
            return None

    def _add_query_to_cluster(self, cluster: KnowledgeCluster, query: str) -> None:
        """
        Add query to cluster's queries list with FIFO strategy.
        Keeps only the most recent N queries (where N = max_queries_per_cluster).

        Args:
            cluster: KnowledgeCluster to update
            query: New query to add
        """
        # Add query if not already present
        if query not in cluster.queries:
            cluster.queries.append(query)

        # Apply FIFO strategy: keep only the most recent N queries
        if len(cluster.queries) > self.max_queries_per_cluster:
            # Remove oldest queries (from the beginning)
            cluster.queries = cluster.queries[-self.max_queries_per_cluster:]

    @staticmethod
    def _enrich_reused_content(cluster: KnowledgeCluster) -> str:
        """Build the answer text from a reused cluster.

        When the cluster carries compiled evidence with non-empty snippets
        (populated during ``sirchmunk compile``), appends them as supporting
        excerpts so the user sees both the summary and the underlying source
        material.
        """
        content = cluster.content
        if isinstance(content, list):
            content = "\n".join(content)
        content = str(content or "")

        evidence_parts: List[str] = []
        for ev in getattr(cluster, "evidences", []):
            snippets = getattr(ev, "snippets", None)
            if not snippets:
                continue
            source = str(getattr(ev, "file_or_url", "unknown"))
            for snip in snippets:
                text = snip if isinstance(snip, str) else snip.get("snippet", "")
                if text and text.strip():
                    evidence_parts.append(f"[{Path(source).name}] {text.strip()}")

        if evidence_parts:
            content += "\n\n---\nSupporting evidence:\n" + "\n\n".join(evidence_parts[:5])

        return content

    async def _save_cluster_with_embedding(self, cluster: KnowledgeCluster) -> None:
        """Save knowledge cluster to persistent storage, compute embedding, and flush to parquet.

        The final ``force_sync()`` ensures the embedding vector is written to
        the parquet file immediately so that subsequent searches (even across
        process restarts) can find it via ``search_similar_clusters``.

        Args:
            cluster: KnowledgeCluster to save
        """
        # Save knowledge cluster to persistent storage.
        # insert() returns False (without raising) when the cluster already
        # exists, so we explicitly fall back to update() in that case.
        try:
            inserted = await self.knowledge_storage.insert(cluster)
            if inserted:
                await self._logger.info(f"Saved knowledge cluster {cluster.id} to cache")
            else:
                await self.knowledge_storage.update(cluster)
                await self._logger.info(f"Updated knowledge cluster {cluster.id} in cache")
        except Exception:
            try:
                await self.knowledge_storage.update(cluster)
                await self._logger.info(f"Updated knowledge cluster {cluster.id} in cache")
            except Exception as update_error:
                await self._logger.warning(f"Failed to save knowledge cluster: {update_error}")
                return

        # Compute and store embedding for the cluster when the model is ready.
        # Use a short wait to avoid blocking the response if the model is still
        # loading (e.g. first request in Docker). If not ready, skip embedding
        # so the cluster is still saved and can be reused after the next load.
        if self.embedding_client:
            try:
                if not self.embedding_client.is_ready():
                    try:
                        await self.embedding_client._ensure_model_async(timeout=3)
                    except Exception:
                        pass
                if self.embedding_client.is_ready():
                    from sirchmunk.utils.embedding_util import compute_text_hash

                    combined_text = self.knowledge_storage.combine_cluster_fields(
                        cluster.queries
                    )
                    text_hash = compute_text_hash(combined_text)

                    embedding_vector = (await self.embedding_client.embed([combined_text]))[0]

                    await self.knowledge_storage.store_embedding(
                        cluster_id=cluster.id,
                        embedding_vector=embedding_vector,
                        embedding_model=self.embedding_client.model_id,
                        embedding_text_hash=text_hash,
                    )

                    await self._logger.info(
                        f"Stored embedding for cluster {cluster.id} "
                        f"(dim={len(embedding_vector)}, model={self.embedding_client.model_id})"
                    )
                else:
                    await self._logger.debug(
                        f"Embedding model not ready — skipping embedding for cluster {cluster.id}"
                    )

            except Exception as e:
                await self._logger.warning(f"Failed to compute embedding for cluster {cluster.id}: {e}")
        else:
            await self._logger.debug(
                f"Embedding client not configured — skipping embedding for cluster {cluster.id}"
            )

        # Flush DuckDB → parquet immediately so embedding data is persisted.
        # Without this, the daemon sync (60 s interval) or atexit hook might
        # run before the embedding is written, leaving NULL in the parquet.
        try:
            self.knowledge_storage.force_sync()
        except Exception as e:
            await self._logger.warning(f"Parquet force_sync failed: {e}")

    @staticmethod
    def _order_fallback_files(
        read_file_ids: Set[str],
        by_file: Dict[str, List[str]],
    ) -> List[str]:
        """Order fallback-cluster files: evidence insertion order first.

        Files carrying recorded raw excerpts come first in first-recorded
        order (approximates retrieval relevance, i.e. the A1 citation
        ranking); remaining read files follow in deterministic dictionary
        order — iterating a bare set() would make the citation ranking
        nondeterministic.
        """
        return [
            fp for fp in by_file
            if fp in read_file_ids and by_file.get(fp)
        ] + sorted(
            fp for fp in read_file_ids
            if fp not in by_file or not by_file.get(fp)
        )

    @staticmethod
    def _make_answer_cluster(
        query: str,
        answer: str,
        prefix: str = "FS",
        file_paths: Optional[List[str]] = None,
        file_snippets: Optional[Dict[str, List[str]]] = None,
    ) -> KnowledgeCluster:
        """Create a fallback KnowledgeCluster wrapping an answer string.

        Used when the full evidence pipeline didn't produce a cluster
        (e.g. FAST early-termination or ReAct fallback).  Populates all
        key attributes so callers never receive a half-empty cluster.

        When *file_snippets* carries raw per-file extraction excerpts
        (``evidence_snippets_by_file`` telemetry), they replace the
        synthesized answer in ``snippets`` so citations expose real document
        text; files without raw excerpts keep the previous answer-snippet
        behaviour. Callers that don't pass *file_snippets* are unaffected.
        """
        _digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
        resources = [
            {"type": "file", "value": fp} for fp in (file_paths or [])
        ]
        # Build evidences from file_paths so response_format="context" yields non-empty evidences
        # Use answer content as snippets since we don't have raw evidence in this fallback path
        answer_snippet = answer if answer else ""
        evidences: List[EvidenceUnit] = []
        for i, fp in enumerate(file_paths or []):
            doc_id = hashlib.sha256(fp.encode("utf-8")).hexdigest()[:12]
            raw_snippets = (file_snippets or {}).get(fp) or []
            evidences.append(
                EvidenceUnit(
                    doc_id=doc_id,
                    file_or_url=fp,
                    summary=answer if answer else f"Source file for: {query[:500]}",
                    is_found=True,
                    # Raw per-file excerpts win; the first evidence falls
                    # back to the answer snippet, others stay empty to
                    # avoid duplication
                    snippets=list(raw_snippets) if raw_snippets
                    else ([answer_snippet] if i == 0 and answer_snippet else []),
                    extracted_at=datetime.now(timezone.utc),
                )
            )
        return KnowledgeCluster(
            id=f"{prefix}{_digest}",
            name=query[:60],
            description=[f"Search result for: {query}"],
            content=answer,
            queries=[query],
            evidences=evidences if evidences else None,
            search_results=list(file_paths or []),
            resources=resources or None,
            confidence=0.5,
            abstraction_level=AbstractionLevel.TECHNIQUE,
            hotness=0.5,
            lifecycle=Lifecycle.EMERGING,
        )

    @staticmethod
    def _build_fast_cluster(
        query: str,
        answer: str,
        file_path: str,
        evidence: str,
        keywords: List[str],
    ) -> KnowledgeCluster:
        """Build a KnowledgeCluster from FAST-mode grep evidence.

        Richer than ``_make_answer_cluster``: contains a real EvidenceUnit
        sourced from the file that was actually retrieved.
        """
        _digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
        doc_id = hashlib.sha256(file_path.encode("utf-8")).hexdigest()[:12]

        evidence_unit = EvidenceUnit(
            doc_id=doc_id,
            file_or_url=file_path,
            summary=evidence[:500] if evidence else "",
            is_found=True,
            snippets=[evidence[:2000]] if evidence else [],
            extracted_at=datetime.now(timezone.utc),
        )

        return KnowledgeCluster(
            id=f"FS{_digest}",
            name=query[:60],
            description=[f"FAST search result for: {query}"],
            content=answer,
            evidences=[evidence_unit],
            patterns=keywords[:3],
            confidence=0.7,
            abstraction_level=AbstractionLevel.TECHNIQUE,
            landmark_potential=0.3,
            hotness=0.5,
            lifecycle=Lifecycle.EMERGING,
            queries=[query],
            search_results=[file_path],
            resources=[{"type": "file", "value": file_path}],
        )

    async def _search_by_filename(
        self,
        query: str,
        paths: Union[str, Path, List[str], List[Path]],
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        grep_timeout: Optional[float] = 60.0,
        top_k: Optional[int] = 10,
    ) -> List[Dict[str, Any]]:
        """
        Perform filename-only search without LLM keyword extraction.

        Args:
            query: Search query (used as filename pattern)
            paths: Paths to search in
            max_depth: Maximum directory depth
            include: File patterns to include
            exclude: File patterns to exclude
            grep_timeout: Timeout for grep operations
            top_k: Maximum number of results to return

        Returns:
            List of file matches with metadata
        """
        await self._logger.info("Performing filename-only search...")

        # Extract potential filename patterns from query
        patterns = []

        # Check if query looks like a file pattern (contains file extensions or wildcards)
        if any(char in query for char in ['*', '?', '[', ']']):
            # Treat as direct glob/regex pattern
            patterns = [query]
            await self._logger.info(f"Using direct pattern: {query}")
        else:
            # Split into words and create flexible patterns
            words = [w.strip() for w in query.strip().split() if w.strip()]

            if not words:
                await self._logger.warning("No valid words in query")
                return []

            # Strategy: Create patterns for each word that match anywhere in filename
            # Use non-greedy matching and case-insensitive by default
            for word in words:
                # Escape special regex characters in the word
                escaped_word = re.escape(word)
                # Match word anywhere in filename (case-insensitive handled in retrieve_by_filename)
                pattern = f".*{escaped_word}.*"
                patterns.append(pattern)
                await self._logger.debug(f"Created pattern for word '{word}': {pattern}")

        if not patterns:
            await self._logger.warning("No valid filename patterns extracted from query")
            return []

        await self._logger.info(f"Searching with {len(patterns)} pattern(s): {patterns}")

        try:
            # Use GrepRetriever's filename search
            await self._logger.debug(f"Calling retrieve_by_filename with {len(patterns)} patterns")
            results = await self.grep_retriever.retrieve_by_filename(
                patterns=patterns,
                path=paths,
                case_sensitive=False,
                max_depth=max_depth,
                include=include,
                exclude=exclude or ["*.pyc", "*.log"],
                timeout=grep_timeout,
            )

            if results:
                results = results[:top_k]
                await self._logger.success(f"Found {len(results)} matching files")
            else:
                await self._logger.warning("No files matched the patterns")

            return results

        except Exception as e:
            await self._logger.error(f"Filename search failed: {e}")
            await self._logger.error(f"Traceback: {traceback.format_exc()}")
            return []

    _SELF_CORRECTION_PATTERN = re.compile(
        r'(?:correction|re-?verif|wait,?\s|let me re|actually|self-correction|recalcul)',
        re.IGNORECASE,
    )

    _REFUSAL_PATTERN = re.compile(
        r'cannot\s+(?:be\s+)?determin'
        r'|data\s+(?:not\s+available|insufficient)'
        r'|not\s+(?:possible|available)\s+to\s+(?:determin|calculat|answer)'
        r'|information\s+(?:is\s+)?not\s+(?:available|provided|found)'
        r'|no\s+(?:relevant|sufficient)\s+(?:data|information|evidence)',
        re.IGNORECASE,
    )

    @classmethod
    def _is_refusal_answer(cls, text: str) -> bool:
        """Detect whether *text* is a refusal / no-data answer."""
        if not text or len(text.strip()) < 20:
            return True
        head = text[:500]
        if re.search(r'\bN/?A\b', head):
            return True
        return bool(cls._REFUSAL_PATTERN.search(head))

    @classmethod
    def _is_rescuable_refusal(cls, text: str) -> bool:
        """Whether *text* abstains in a way the refusal rescue should retry.

        Deliberately narrower than :meth:`_is_refusal_answer`, which counts any
        text under 20 characters as a refusal. That heuristic suits full
        synthesis output, whose refusals are prose, but is wrong on the loop's
        exit path, where a correct answer is often a bare short span such as
        ``Citgo``. Re-synthesizing those would burn budget and risk replacing a
        right answer, so only explicit no-answer markers qualify here.

        All phrase matching runs on the extracted span rather than the whole
        text: this path's answers carry their supporting passages and
        comparison tables inline, and those routinely say a *secondary*
        dimension was not found, which must not condemn a sound answer.
        """
        if not text or text == _NO_RESULTS_MESSAGE:
            return True
        short = (cls._extract_answer_span(text) or "").strip()
        if not short:
            return True
        if cls._is_no_answer_value(short) or cls._is_reserved_answer_span(short):
            return True
        if re.sub(r"[^a-z]", "", short.lower()) in {"none", "null", "nil"}:
            return True
        # A control tag that survived into the span is never a real answer, and
        # the bare-tag form escapes ``_is_no_answer_value`` because the angle
        # brackets defeat its normalization.
        if re.search(r"<[A-Za-z_/]+>", short):
            return True
        # ``_REFUSAL_PATTERN`` only matches "no relevant/sufficient <noun>", so
        # the plain "no evidence found" phrasing the loop also emits needs its
        # own clause. Scoped to this rescue check to leave the shared pattern's
        # semantics untouched.
        if re.search(
            r"\bno\s+(?:relevant\s+|sufficient\s+)?"
            r"(?:data|information|evidence|results?|matches?)\b",
            short,
            re.IGNORECASE,
        ):
            return True
        return bool(cls._REFUSAL_PATTERN.search(short))

    @classmethod
    def _parse_summary_response(cls, llm_response: str) -> Tuple[str, bool, bool]:
        """Parse LLM response to extract summary, precise answer, and quality decisions.

        When a ``<PRECISE_ANSWER>`` tag is present, its content is prepended to
        the summary so downstream consumers (evaluation judges, UIs) see the
        direct answer prominently without needing separate tag awareness.

        The method also detects self-correction patterns in the summary text:
        when the LLM revised its calculation mid-stream, the last numeric
        conclusion is used if PRECISE_ANSWER is absent or matches the
        pre-correction value.

        Returns:
            Tuple of (summary_text, should_save_flag, should_answer_flag)
        """
        summary_fields = extract_fields(
            content=llm_response,
            tags=["PRECISE_ANSWER", "SUMMARY", "SHOULD_ANSWER", "SHOULD_SAVE"],
        )

        precise = str(summary_fields.get("precise_answer") or "").strip()
        summary = str(summary_fields.get("summary") or "").strip()
        should_answer_str = str(summary_fields.get("should_answer") or "false").strip().lower()
        should_save_str = str(summary_fields.get("should_save") or "false").strip().lower()

        should_answer = should_answer_str in ["true", "yes", "1"]
        should_save = should_save_str in ["true", "yes", "1"]

        precise_norm = re.sub(r"[\s_:\-=]+", "", precise.lower())
        if precise_norm in {"shouldanswerfalse", "false", "noanswer"}:
            precise = ""
            should_answer = False
            should_save = False
            if not summary:
                summary = _NO_RESULTS_MESSAGE

        if precise and summary:
            summary = f"**Answer: {precise}**\n\n{summary}"
        elif precise:
            summary = precise

        if not summary:
            summary = llm_response.strip()
            # Fallback: detect **Answer: xxx** markdown format used by models
            # that ignore <SUMMARY>/<SHOULD_ANSWER> tags (e.g. qwen).
            _answer_match = re.search(
                r'\*\*Answer:\s*(.+?)\*\*', llm_response, re.DOTALL,
            )
            if _answer_match:
                _answer_val = _answer_match.group(1).strip()
                if (
                    _answer_val
                    and not cls._is_reserved_answer_span(_answer_val)
                    and not cls._is_no_answer_value(_answer_val)
                    and not cls._is_refusal_answer(_answer_val)
                ):
                    should_answer = True
                    should_save = True
                    if not precise:
                        precise = _answer_val
                else:
                    should_answer = False
                    should_save = False
            else:
                should_answer = False
                should_save = False

        # P3: Never persist refusal/no-data answers to cluster cache
        if should_save and cls._is_refusal_answer(precise or summary):
            should_save = False

        return summary, should_save, should_answer

    # ------------------------------------------------------------------
    # Multi-factor evidence acceptance helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_keyword_coverage(query: str, evidence: str) -> float:
        """Compute the fraction of query keywords found in the evidence text.

        Tokenises *query* into lowercase alpha-numeric words (length >= 2),
        removes common English stop-words, then checks presence in
        lower-cased *evidence*.

        Returns:
            Coverage ratio in [0.0, 1.0].  Returns 0.0 when no valid
            keywords can be extracted from *query*.
        """
        tokens = re.findall(r'\b[a-z0-9]{2,}\b', query.lower())
        keywords = [t for t in tokens if t not in _STOP_WORDS]
        if not keywords:
            return 0.0
        evidence_lower = evidence.lower()
        matched = sum(1 for kw in keywords if kw in evidence_lower)
        return matched / len(keywords)

    @staticmethod
    def _detect_numeric_evidence(query: str, evidence: str) -> bool:
        """Detect whether *evidence* contains structured numeric data relevant to *query*.

        Returns True when *query* implies a numeric/financial intent AND
        *evidence* contains numeric patterns (currency amounts, percentages,
        financial figures).
        """
        query_lower = query.lower()
        has_intent = any(
            kw in query_lower
            for kw in AgenticSearch._NUMERIC_INTENT_KEYWORDS
        )
        if not has_intent:
            return False
        has_numeric = bool(
            re.search(
                r'[\$\u20ac\u00a3]\s?\d'
                r'|(?<!\w)\d[\d,.]*\s?%'
                r'|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?',
                evidence,
            )
        )
        return has_numeric

    _COMPLEX_QUERY_PATTERNS = [
        re.compile(p, re.IGNORECASE) for p in [
            r'\d+[- ]year average',
            r'year[- ]over[- ]year',
            r'compare.*between|between.*and.*fy',
            r'trend|trajectory',
            r'fy\d{4}.*(?:to|and|vs).*fy\d{4}',
            r'(?:3|5|10)[- ]year',
            r'average.*(?:margin|ratio|growth)',
            r'change.*from.*to',
        ]
    ]
    _MODERATE_QUERY_PATTERNS = [
        re.compile(p, re.IGNORECASE) for p in [
            r'ratio|margin|percentage',
            r'calculate|compute',
            r'turnover|conversion|coverage',
            r'capex|ebitda|eps|roe|roa|dpo',
            r'what is (?:the )?fy\d{4}',
            r'how (?:much|many)',
        ]
    ]

    @classmethod
    def _classify_query_complexity(cls, query: str) -> str:
        """Classify *query* as ``simple``, ``moderate``, or ``complex``.

        Used by DEEP mode to decide whether to invoke the heavier
        section-map structured reasoning pipeline or go straight to
        cluster-level synthesis.
        """
        if any(p.search(query) for p in cls._COMPLEX_QUERY_PATTERNS):
            return "complex"
        if any(p.search(query) for p in cls._MODERATE_QUERY_PATTERNS):
            return "moderate"
        return "simple"

    _VALID_COMPLEXITIES = frozenset({"simple", "moderate", "complex"})
    _VALID_INTENTS = frozenset({"lookup", "computation", "comparison"})

    async def _classify_query_intent(
        self, query: str,
    ) -> Tuple[str, str]:
        """Classify query complexity and intent via LLM.

        Falls back to regex-based ``_classify_query_complexity`` when the
        LLM call fails or returns unparseable output.

        Returns:
            ``(complexity, intent)`` where complexity is
            ``simple|moderate|complex`` and intent is
            ``lookup|computation|comparison``.
        """
        try:
            from sirchmunk.llm.prompts import DEEP_QUERY_CLASSIFY

            resp = await self.llm.achat(
                messages=[{
                    "role": "user",
                    "content": DEEP_QUERY_CLASSIFY.format(query=query),
                }],
                stream=True,
            )
            self.llm_usages.append(resp.usage)

            raw = (resp.content or "").strip()
            data = self._extract_json_object(raw)
            if data:
                complexity = data.get("complexity", "").lower()
                intent = data.get("intent", "").lower()
                if (complexity in self._VALID_COMPLEXITIES
                        and intent in self._VALID_INTENTS):
                    return complexity, intent
        except Exception as exc:
            await self._logger.warning(
                f"[QueryClassify] LLM classification failed: {exc}, "
                f"falling back to regex"
            )

        complexity = self._classify_query_complexity(query)
        intent = "computation" if complexity != "simple" else "lookup"
        return complexity, intent

    @staticmethod
    def _extract_json_object(raw: str) -> Optional[dict]:
        """Extract the outermost JSON object from LLM response text."""
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except (json.JSONDecodeError, TypeError):
                pass
        return None

    @staticmethod
    def _extract_json_array(raw: str) -> Optional[list]:
        """Extract the outermost JSON array from LLM response text."""
        start = raw.find("[")
        end = raw.rfind("]")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except (json.JSONDecodeError, TypeError):
                pass
        return None

    @staticmethod
    def _evaluate_evidence_acceptance(
        query: str,
        evidence: str,
        llm_should_answer: bool,
        *,
        retrieval_complete: bool = False,
    ) -> Tuple[bool, str]:
        """Multi-factor decision on whether to accept retrieved evidence.

        Combines the LLM's own SHOULD_ANSWER judgment with heuristic
        signals (evidence length, keyword coverage, numeric-data presence)
        to reduce false-negative rejections of valid evidence.

        Returns:
            A tuple of (*accept*, *reason*) where *accept* is the final
            boolean decision and *reason* is a human-readable string
            documenting which factor(s) determined the outcome.
        """
        # Factor 0: Agentic retrieval confirmed data completeness
        if retrieval_complete:
            return True, "retrieval_complete"

        # Factor 1: LLM direct acceptance
        if llm_should_answer:
            return True, "llm_accepted"

        # Factor 2: Heuristic override — length + keyword coverage
        evidence_len = len(evidence) if evidence else 0
        kw_coverage = (
            AgenticSearch._compute_keyword_coverage(query, evidence)
            if evidence else 0.0
        )

        if (
            evidence_len >= AgenticSearch._EVIDENCE_MIN_ACCEPT_LENGTH
            and kw_coverage >= AgenticSearch._EVIDENCE_KEYWORD_COVERAGE_THRESHOLD
        ):
            return True, (
                f"heuristic_override(len={evidence_len}, "
                f"kw_coverage={kw_coverage:.2f})"
            )

        # Factor 3: Numeric evidence detection
        if AgenticSearch._detect_numeric_evidence(query, evidence or ""):
            return True, (
                f"numeric_evidence(len={evidence_len}, "
                f"kw_coverage={kw_coverage:.2f})"
            )

        # All factors negative
        return False, (
            f"rejected(llm=false, len={evidence_len}, "
            f"kw_coverage={kw_coverage:.2f}, numeric=false)"
        )

    # ------------------------------------------------------------------
    # Plan E: Computation verification
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Plan D: Evidence adequacy closed-loop
    # ------------------------------------------------------------------

    async def _check_evidence_completeness(
        self,
        query: str,
        intent: str,
        evidence: str,
    ) -> Tuple[bool, List[str]]:
        """Check if evidence contains all data points needed for the query.

        Returns:
            ``(is_complete, missing)`` where *missing* lists descriptions
            of data points not found in the evidence.
        """
        try:
            from sirchmunk.llm.prompts import EVIDENCE_COMPLETENESS_CHECK

            prompt = EVIDENCE_COMPLETENESS_CHECK.format(
                query=query,
                intent=intent,
                evidence_excerpt=evidence[:3000],
            )
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
            self.llm_usages.append(resp.usage)

            raw = (resp.content or "").strip()
            match = re.search(r'\{[^}]+\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
                is_complete = bool(data.get("complete", True))
                missing = data.get("missing", [])
                if isinstance(missing, list) and missing:
                    return False, [str(m) for m in missing[:5]]
                return is_complete, []
        except Exception as exc:
            await self._logger.warning(
                f"[Phase 3.75] Completeness check failed: {exc}"
            )
        return True, []

    # ------------------------------------------------------------------
    # Plan E: Computation verification
    # ------------------------------------------------------------------

    _ARITH_PATTERNS = [
        re.compile(
            r'[\$€£]?\s*'
            r'([\d,]+(?:\.\d+)?)\s*'
            r'([+\-\*/])\s*'
            r'[\$€£]?\s*'
            r'([\d,]+(?:\.\d+)?)\s*'
            r'=\s*'
            r'[\$€£]?\s*'
            r'([\-]?[\d,]+(?:\.\d+)?)\s*%?'
        ),
        re.compile(
            r'\(\s*'
            r'[\$€£]?\s*([\d,]+(?:\.\d+)?)\s*'
            r'([+\-])\s*'
            r'[\$€£]?\s*([\d,]+(?:\.\d+)?)\s*'
            r'\)\s*[/\*]\s*'
            r'[\$€£]?\s*([\d,]+(?:\.\d+)?)\s*'
            r'=\s*'
            r'[\$€£]?\s*([\-]?[\d,]+(?:\.\d+)?)\s*%?'
        ),
    ]

    _SAFE_EVAL_NS: Dict[str, Any] = {"__builtins__": {}, "abs": abs, "round": round}
    _ARITH_TOLERANCE: float = 0.01

    @classmethod
    def _extract_arithmetic_expressions(cls, text: str) -> List[Dict[str, Any]]:
        """Extract arithmetic expressions and their stated results from text.

        Returns list of ``{"expr": str, "stated": float, "computed": float}``.
        Only includes entries where Python evaluation succeeded.
        """
        results: List[Dict[str, Any]] = []

        def _parse_num(s: str) -> float:
            return float(s.replace(",", ""))

        for line in text.split("\n"):
            for pat in cls._ARITH_PATTERNS:
                for m in pat.finditer(line):
                    groups = m.groups()
                    try:
                        if len(groups) == 4:
                            a, op, b, stated = groups
                            a_val, b_val = _parse_num(a), _parse_num(b)
                            expr = f"{a_val} {op} {b_val}"
                            computed = eval(expr, cls._SAFE_EVAL_NS)
                            results.append({
                                "expr": expr,
                                "stated": _parse_num(stated),
                                "computed": float(computed),
                                "raw": m.group(),
                            })
                        elif len(groups) == 5:
                            a, op, b, divisor, stated = groups
                            a_val, b_val = _parse_num(a), _parse_num(b)
                            d_val = _parse_num(divisor)
                            inner = f"{a_val} {op} {b_val}"
                            inner_result = eval(inner, cls._SAFE_EVAL_NS)
                            op2 = "/" if "/" in line[m.start():m.end()] else "*"
                            computed = eval(
                                f"{inner_result} {op2} {d_val}",
                                cls._SAFE_EVAL_NS,
                            )
                            results.append({
                                "expr": f"({inner}) {op2} {d_val}",
                                "stated": _parse_num(stated),
                                "computed": float(computed),
                                "raw": m.group(),
                            })
                    except Exception:
                        continue
        return results

    _COMPUTATION_TRACE_RE = re.compile(
        r"<COMPUTATION_TRACE>\s*(\{.*?\})\s*</COMPUTATION_TRACE>",
        re.DOTALL | re.IGNORECASE,
    )
    # Number token used to ground trace operands against the evidence text.
    _NUMBER_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

    @staticmethod
    def _format_number(value: float) -> str:
        """Render a computed number without spurious trailing zeros."""
        if value == int(value):
            return str(int(value))
        return f"{value:.10f}".rstrip("0").rstrip(".")

    @classmethod
    def _reduce_operation(
        cls,
        operation: str,
        operands: List[float],
    ) -> Optional[float]:
        """Deterministically evaluate an aggregation over operands.

        The operation vocabulary is intent-level (sum/mean/count/min/max/product/
        difference/range), not corpus-specific. Synonyms and common CJK terms map
        onto the same primitives so the trace stays model- and language-agnostic.
        """
        if not operands:
            return None
        op = (operation or "").strip().lower()

        def _has(*keys: str) -> bool:
            return any(key in op for key in keys)

        if _has("sum", "total", "add", "总和", "总计", "总值", "合计", "求和", "累计"):
            return math.fsum(operands)
        if _has("mean", "average", "avg", "均值", "平均"):
            return math.fsum(operands) / len(operands)
        if _has("count", "计数", "个数", "数量"):
            return float(len(operands))
        if _has("min", "最小", "最低"):
            return min(operands)
        if _has("max", "最大", "最高"):
            return max(operands)
        if _has("product", "multiply", "乘积", "乘。"):
            product = 1.0
            for value in operands:
                product *= value
            return product
        if _has("range", "极差"):
            return max(operands) - min(operands)
        if _has("diff", "difference", "subtract", "差值", "相减", "减"):
            total = operands[0]
            for value in operands[1:]:
                total -= value
            return total
        return None

    @classmethod
    def _grounded_trace_operands(
        cls,
        operands: List[float],
        evidence: str,
    ) -> bool:
        """Confirm the trace operands are drawn from the evidence, not invented.

        Trusting the model's *arithmetic* is unsafe, but trusting its *evidence
        extraction* only holds if the operands actually occur in the evidence.
        Matching is by numeric value against every number in the evidence, so it
        is independent of formatting, layout, or entity naming.
        """
        if not evidence:
            return False
        evidence_values: List[float] = []
        for token in cls._NUMBER_TOKEN_RE.findall(evidence):
            try:
                evidence_values.append(float(token.replace(",", "")))
            except ValueError:
                continue
        if not evidence_values:
            return False
        tolerance = cls._ARITH_TOLERANCE
        for operand in operands:
            if not any(abs(operand - value) <= tolerance for value in evidence_values):
                return False
        return True

    @classmethod
    def _parse_computation_trace(
        cls,
        source: str,
    ) -> Optional[Tuple[str, List[float]]]:
        """Extract ``(operation, operands)`` from a trace payload or block.

        ``source`` may be a bare JSON object (as captured into telemetry) or any
        text still wrapping it in ``<COMPUTATION_TRACE>`` tags.
        """
        if not source:
            return None
        candidate = source.strip()
        block = cls._COMPUTATION_TRACE_RE.search(candidate)
        if block:
            candidate = block.group(1)
        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        operation = str(payload.get("operation") or payload.get("op") or "")
        raw_operands = payload.get("operands")
        if not isinstance(raw_operands, list) or len(raw_operands) < 2:
            return None
        operands: List[float] = []
        for item in raw_operands:
            try:
                operands.append(float(str(item).replace(",", "").strip()))
            except (TypeError, ValueError):
                return None
        return operation, operands

    def _verify_computation_trace(
        self,
        answer: str,
        evidence: str,
        context: Optional["SearchContext"],
    ) -> Optional[Tuple[str, bool]]:
        """Deterministically re-check a model-disclosed computation trace.

        The trace is read from ``context.telemetry`` first — the ReAct agent
        captures it from the raw response before answer sanitization strips JSON
        — and from the answer text as a fallback. Returns ``(answer,
        was_corrected)`` when a grounded, recomputable trace exists, otherwise
        ``None`` so the caller can fall back to inline-expression verification.
        """
        trace_source = ""
        telemetry = getattr(context, "telemetry", None)
        if isinstance(telemetry, dict):
            trace_source = str(telemetry.get("computation_trace") or "")
        parsed = self._parse_computation_trace(trace_source)
        if parsed is None:
            parsed = self._parse_computation_trace(answer)
        if parsed is None:
            return None
        operation, operands = parsed
        if not self._grounded_trace_operands(operands, evidence):
            return None
        computed = self._reduce_operation(operation, operands)
        if computed is None:
            return None
        expected = self._format_number(computed)
        current = self._extract_answer_span(answer)
        current_number = re.search(r"-?\d[\d,]*(?:\.\d+)?", current or "")
        normalized_current = (
            current_number.group(0).replace(",", "") if current_number else ""
        )
        self._record_context_telemetry(
            context,
            computation_deterministic_verified=True,
            computation_deterministic_result=expected,
        )
        if normalized_current == expected:
            return answer, False
        self._record_context_telemetry(
            context,
            computation_deterministic_corrected=True,
            computation_answer_before=(current or "")[:200],
            computation_answer_after=expected,
        )
        return self._replace_answer_span(answer, expected), True

    async def _verify_computation(
        self,
        query: str,
        answer: str,
        evidence: str = "",
        context: Optional["SearchContext"] = None,
    ) -> Tuple[str, bool]:
        """Verify arithmetic in computation-type answers.

        Two general, corpus-agnostic strategies, in order of confidence:

        1. A model-disclosed ``<COMPUTATION_TRACE>`` (operands + operation) whose
           operands are grounded in the evidence is re-computed in Python; the
           final number is corrected on a mismatch. This trusts the model for
           evidence extraction (semantic) but never for arithmetic (mechanical).
        2. Otherwise, inline ``a op b = c`` expressions written in the answer are
           evaluated and, on discrepancy, the model is re-prompted to revise.

        Returns:
            ``(corrected_answer, was_corrected)``.
        """
        if _COMPUTATION_TRACE:
            trace_result = self._verify_computation_trace(answer, evidence, context)
            if trace_result is not None:
                verified_answer, was_corrected = trace_result
                if was_corrected:
                    await self._logger.info(
                        "[Phase 4.5:Verify] Grounded computation-trace correction "
                        f"applied ({self._extract_answer_span(answer) or '<missing>'} "
                        f"-> {self._extract_answer_span(verified_answer)})"
                    )
                return verified_answer, was_corrected

        expressions = self._extract_arithmetic_expressions(answer)
        if not expressions:
            return answer, False

        discrepancies = []
        for expr_info in expressions:
            stated = expr_info["stated"]
            computed = expr_info["computed"]
            if stated == 0 and computed == 0:
                continue
            denom = max(abs(stated), abs(computed), 1e-9)
            if abs(stated - computed) / denom > self._ARITH_TOLERANCE:
                discrepancies.append(expr_info)

        if not discrepancies:
            return answer, False

        worst = max(
            discrepancies,
            key=lambda d: abs(d["stated"] - d["computed"]),
        )

        await self._logger.info(
            f"[Phase 4.5:Verify] Arithmetic discrepancy: "
            f"{worst['expr']} = {worst['stated']} (stated) vs "
            f"{worst['computed']} (computed)"
        )

        try:
            from sirchmunk.llm.prompts import COMPUTATION_CORRECTION

            correction_prompt = COMPUTATION_CORRECTION.format(
                query=query,
                original_answer=answer[:3000],
                expression=worst["expr"],
                llm_result=worst["stated"],
                correct_result=worst["computed"],
            )
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": correction_prompt}],
                stream=True,
            )
            self.llm_usages.append(resp.usage)

            corrected = resp.content or ""
            if corrected and len(corrected) > 100:
                await self._logger.info(
                    "[Phase 4.5:Verify] Correction applied"
                )
                return corrected, True
        except Exception as exc:
            await self._logger.warning(
                f"[Phase 4.5:Verify] Correction failed: {exc}"
            )

        return answer, False

    @staticmethod
    def _extract_and_validate_multi_level_keywords(
        llm_resp: str,
        num_levels: int = 3
    ) -> List[Dict[str, float]]:
        """
        Extract and validate multiple sets of keywords from LLM response.

        Args:
            llm_resp: LLM response containing keyword sets
            num_levels: Number of keyword granularity levels to extract

        Returns:
            List of keyword dicts, one for each level: [level1_keywords, level2_keywords, ...]
        """
        keyword_sets: List[Dict[str, float]] = []

        # Generate tags dynamically based on num_levels
        tags = [f"KEYWORDS_LEVEL_{i + 1}" for i in range(num_levels)]

        # Extract all fields at once
        extracted_fields = extract_fields(content=llm_resp, tags=tags)

        for level_idx, tag in enumerate(tags, start=1):
            keywords_dict: Dict[str, float] = {}
            keywords_json: Optional[str] = extracted_fields.get(tag.lower(), None)

            if not keywords_json:
                keyword_sets.append({})
                continue

            # Try to parse as dict format
            try:
                keywords_dict = json.loads(keywords_json)
            except json.JSONDecodeError:
                try:
                    keywords_dict = ast.literal_eval(keywords_json)
                except Exception:
                    keyword_sets.append({})
                    continue

            # Validate using Pydantic model
            try:
                validated = KeywordValidation(root=keywords_dict).model_dump()
                keyword_sets.append(validated)
            except Exception:
                keyword_sets.append({})

        return keyword_sets

    @staticmethod
    def _extract_alt_keywords(llm_resp: str) -> Dict[str, float]:
        """Extract cross-lingual keywords from ``<KEYWORDS_ALT>`` block."""
        fields = extract_fields(content=llm_resp, tags=["KEYWORDS_ALT"])
        raw = fields.get("keywords_alt")
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {k: float(v) for k, v in parsed.items() if isinstance(k, str)}
        except (json.JSONDecodeError, TypeError, ValueError):
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, dict):
                    return {k: float(v) for k, v in parsed.items() if isinstance(k, str)}
            except Exception:
                pass
        return {}

    # ------------------------------------------------------------------
    # Agentic (ReAct) infrastructure — lazy initialisation
    # ------------------------------------------------------------------

    def _ensure_tool_registry(
        self,
        paths: List[str],
        enable_dir_scan: bool = False,
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> Any:
        """Build (or rebuild) the tool registry for the given search paths.

        The registry is cached on ``self._tool_registry`` and re-created
        only when ``paths`` change (detected via sorted hash).

        Args:
            paths: Normalised list of path strings.
            enable_dir_scan: Whether to include the directory-scan tool.
            max_depth: Maximum directory depth for keyword search.
            include: File patterns to include (glob).
            exclude: File patterns to exclude (glob).

        Returns:
            Ready-to-use ToolRegistry.
        """
        from sirchmunk.agentic.tools import (
            FileReadTool,
            KeywordSearchTool,
            KnowledgeQueryTool,
            TreeNavigationTool,
            ToolRegistry,
        )

        # Cache key: paths + filter params (all affect tool behaviour)
        cache_key = (
            tuple(sorted(paths)),
            cache_partition("tools"),
            max_depth,
            tuple(include) if include else None,
            tuple(exclude) if exclude else None,
        )
        if (
                self._tool_registry is not None
                and getattr(self, "_tool_registry_key", None) == cache_key
        ):
            return self._tool_registry

        registry = ToolRegistry()

        # Tool 1: Knowledge cache (zero cost)
        registry.register(KnowledgeQueryTool(self.knowledge_storage))

        # Tool 2: Keyword search (low cost)
        registry.register(
            KeywordSearchTool(
                retriever=self.grep_retriever,
                paths=paths,
                max_depth=max_depth if max_depth is not None else 5,
                max_results=10,
                include=include,
                exclude=exclude,
            )
        )

        # Tool 3: File read (medium cost)
        registry.register(FileReadTool(max_chars_per_file=30000))

        # Tool 4: Directory scan (optional, medium cost)
        if enable_dir_scan:
            from sirchmunk.agentic.dir_scan_tool import DirScanTool
            from sirchmunk.scan.dir_scanner import DirectoryScanner

            if self._dir_scanner is None:
                self._dir_scanner = DirectoryScanner(
                    llm=self.llm, max_files=500,
                )
            registry.register(DirScanTool(
                scanner=self._dir_scanner,
                paths=paths,
            ))

        # Tool 5: Tree navigation (when compile artifacts exist)
        artifacts = self._detect_compile_artifacts(paths)
        if artifacts and artifacts.tree_available_paths:
            registry.register(TreeNavigationTool(
                navigate_fn=self._tree_guided_sample,
                available_paths=artifacts.tree_available_paths,
                max_chars=self._FAST_MAX_EVIDENCE_CHARS,
            ))

        self._tool_registry = registry
        self._tool_registry_key = cache_key
        return registry

    # ------------------------------------------------------------------
    # Knowledge compile entry point
    # ------------------------------------------------------------------

    async def compile(
        self,
        paths: Optional[Union[str, Path, List[str], List[Path]]] = None,
        *,
        incremental: bool = True,
        shallow: bool = False,
        max_files: Optional[int] = None,
        concurrency: int = 3,
    ) -> Dict[str, Any]:
        """Compile document collections into structured knowledge indices.

        Optional offline pre-processing step that builds tree indices and
        knowledge clusters.  Products are automatically leveraged by
        subsequent search() calls.

        Args:
            paths: Directories or files to compile. Falls back to self.paths.
            incremental: Skip unchanged files (default True).
            shallow: Skip tree building — use direct LLM summarisation only.
            max_files: Cap on files — triggers importance sampling for large sets.
            concurrency: Max parallel file compilations.

        Returns:
            CompileReport as a dict.
        """
        from sirchmunk.learnings.compiler import KnowledgeCompiler
        from sirchmunk.learnings.tree_indexer import DocumentTreeIndexer

        resolved = self._resolve_paths(paths)
        await self._logger.info(
            f"[Compile] Starting compile for {len(resolved)} path(s)"
        )

        tree_cache = self.work_path / ".cache" / "compile" / "trees"
        _cb = getattr(self._logger, 'log_callback', None)
        tree_indexer = DocumentTreeIndexer(
            llm=self.llm,
            cache_dir=tree_cache,
            log_callback=_cb,
        )

        compiler = KnowledgeCompiler(
            llm=self.llm,
            embedding_client=self.embedding_client,
            knowledge_storage=self.knowledge_storage,
            tree_indexer=tree_indexer,
            work_path=self.work_path,
            log_callback=_cb,
        )

        report = await compiler.compile(
            paths=resolved,
            incremental=incremental,
            shallow=shallow,
            max_files=max_files,
            concurrency=concurrency,
        )

        return report.to_dict()

    async def compile_status(
        self,
        paths: Optional[Union[str, Path, List[str], List[Path]]] = None,
    ) -> Dict[str, Any]:
        """Return current compile status for the given paths."""
        from sirchmunk.learnings.compiler import KnowledgeCompiler
        from sirchmunk.learnings.tree_indexer import DocumentTreeIndexer

        resolved = self._resolve_paths(paths)

        tree_cache = self.work_path / ".cache" / "compile" / "trees"
        tree_indexer = DocumentTreeIndexer(
            llm=self.llm, cache_dir=tree_cache,
        )

        compiler = KnowledgeCompiler(
            llm=self.llm,
            embedding_client=self.embedding_client,
            knowledge_storage=self.knowledge_storage,
            tree_indexer=tree_indexer,
            work_path=self.work_path,
        )

        status = await compiler.get_status(resolved)
        return {
            "total_compiled_files": status.total_compiled_files,
            "total_clusters": status.total_clusters,
            "total_trees": status.total_trees,
            "last_compile_at": status.last_compile_at,
            "manifest_path": status.manifest_path,
        }

    async def compile_lint(
        self,
        *,
        auto_fix: bool = False,
    ) -> Dict[str, Any]:
        """Run knowledge health checks and optionally auto-fix issues."""
        from sirchmunk.learnings.lint import KnowledgeLint

        linter = KnowledgeLint(
            knowledge_storage=self.knowledge_storage,
            work_path=self.work_path,
            log_callback=getattr(self._logger, 'log_callback', None),
        )

        report = await linter.run(auto_fix=auto_fix)
        return report.to_dict()

    @staticmethod
    def _coerce_response_format(
        response_format: str,
        return_context: Optional[bool] = None,
    ) -> str:
        """Normalize output format and support the legacy return_context shim."""
        resolved = (response_format or "rich").lower()
        if return_context:
            resolved = "context"
        if resolved not in {"rich", "minimal", "context", "json"}:
            raise ValueError(
                "response_format must be one of: rich, minimal, context, json"
            )
        return resolved

    @staticmethod
    def _render_search_output(
        context: SearchContext,
        *,
        response_format: str,
    ) -> Union[str, SearchContext, Dict[str, Any]]:
        """Return a SearchContext using the requested presentation format."""
        if response_format == "context":
            return context
        if response_format == "json":
            return context.to_dict()
        if response_format == "minimal":
            return context.answer
        return render_search_response(context)

    # ------------------------------------------------------------------
    # Unified search entry point
    # ------------------------------------------------------------------

    @scoped_search
    async def search(
        self,
        query: str,
        paths: Optional[Union[str, Path, List[str], List[Path]]] = None,
        *,
        mode: Literal["DEEP", "FAST", "FILENAME_ONLY"] = "DEEP",
        max_loops: int = 10,
        max_token_budget: int = 128000,
        max_depth: Optional[int] = 5,
        top_k_files: int = 5,
        enable_dir_scan: bool = True,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        return_context: Optional[bool] = None,
        spec_stale_hours: float = 72.0,
        chat_history: Optional[List[Dict[str, str]]] = None,
        llm_fallback: bool = False,
        response_format: Literal["rich", "minimal", "context", "json"] = "rich",
    ) -> Union[str, SearchContext, List[Dict[str, Any]], Dict[str, Any]]:
        """Perform intelligent search with multi-mode support.

        Modes:
            +--------------+-------------------+-------------------------------------------+
            | Mode         | Speed / LLM Calls | Description                               |
            +--------------+-------------------+-------------------------------------------+
            | FILENAME_ONLY| Very Fast / 0     | Pattern-based file discovery, no LLM.     |
            | FAST         | 1-5s / 0-2        | Greedy: cluster reuse or keyword search    |
            |              |                   | → best file → answer. Early termination.  |
            | DEEP         | 5-30s / 4-6       | Parallel multi-path retrieval + ReAct     |
            |              |                   | refinement with Monte-Carlo evidence.     |
            +--------------+-------------------+-------------------------------------------+

        FAST architecture (greedy early-termination):

        ┌──────────────────────────────────────────────────────────┐
        │ Step 0  Cluster reuse check (instant short-circuit)       │
        ├──────────────────────────────────────────────────────────┤
        │ Step 1  LLM query analysis → keywords + file hints       │
        │         (single call, stream=False)                      │
        ├──────────────────────────────────────────────────────────┤
        │ Step 2  rga keyword search → ranked file hits + snippets │
        │         (no LLM, greedy: take first good results)        │
        ├──────────────────────────────────────────────────────────┤
        │ Step 3  Read top file(s) content                         │
        │         (no LLM, early termination at top_k_files)       │
        ├──────────────────────────────────────────────────────────┤
        │ Step 4  LLM answer synthesis from evidence               │
        └──────────────────────────────────────────────────────────┘

        DEEP architecture (phases execute as parallel as possible):

        ┌──────────────────────────────────────────────────────────┐
        │ Phase 0a Direct document analysis (intent-gated,         │
        │          short-circuit if query is doc-level operation)   │
        ├──────────────────────────────────────────────────────────┤
        │ Phase 0  Cluster reuse check (instant, short-circuit)    │
        ├──────────────────────────────────────────────────────────┤
        │ Phase 1  Parallel query intelligence and cache probes:   │
        │  ├─ merged query/intent/requirement analysis (one call)  │
        │  ├─ DirectoryScanner.scan() (filesystem only, fast)      │
        │  ├─ Knowledge/spec cache and compile artifacts           │
        │  └─ multi-query/entity/structure hypotheses              │
        ├──────────────────────────────────────────────────────────┤
        │ Phase 2  Four-path parallel retrieval (zero LLM):        │
        │  ├─ batched multi-query rga + exact entity phrases       │
        │  ├─ tree/TOC structure + corpus topic map                │
        │  └─ deterministic directory-semantic routing             │
        ├──────────────────────────────────────────────────────────┤
        │ Phase 3  Weighted RRF fusion + target-file selection     │
        ├──────────────────────────────────────────────────────────┤
        │ Phase 4  Summary / ReAct refinement:                     │
        │  └─ If evidence sufficient → LLM summary                 │
        │     Else → ReAct loop for adaptive follow-up             │
        ├──────────────────────────────────────────────────────────┤
        │ Phase 5  Persistence (concurrent, awaited):                │
        │  ├─ Save cluster + embeddings                            │
        │  └─ Save spec-path cache                                 │
        └──────────────────────────────────────────────────────────┘

        Args:
            query: User's search query.
            paths: Directories / files to search.  Falls back to
                ``self.paths`` or the current working directory.
            mode: Search mode — ``"DEEP"`` (default), ``"FAST"``, or ``"FILENAME_ONLY"``.
            max_loops: Maximum ReAct iterations (DEEP mode, default: 10).
            max_token_budget: LLM token budget (DEEP mode, default: 128000).
            max_depth: Maximum directory depth for file search (default: 5).
                Used in both FILENAME_ONLY and DEEP modes.
            top_k_files: Max files for evidence extraction (default: 5).
            enable_dir_scan: Enable directory scanning (FAST and DEEP modes).
            include: File glob patterns to include (e.g. ``["*.py", "*.md"]``).
                Used in both FILENAME_ONLY and DEEP modes.
            exclude: File glob patterns to exclude (e.g. ``["*.log"]``).
                Used in both FILENAME_ONLY and DEEP modes.
            response_format: Output presentation for FAST/DEEP searches.
                ``"minimal"`` returns the short answer span, ``"rich"``
                returns a Markdown evidence report, ``"context"`` returns the
                SearchContext object, and ``"json"`` returns its serialized dict.
            return_context: Deprecated compatibility shim.  Passing True maps
                to ``response_format="context"``; new code should set
                ``response_format`` directly.

        Returns:
            - ``str``: Rich Markdown response by default, or minimal answer
              when ``response_format="minimal"``.
            - ``SearchContext``: If ``response_format="context"`` — contains
              ``answer``, ``cluster``, and telemetry in a single object.
            - ``Dict``: Serialized SearchContext when ``response_format="json"``.
            - ``List[Dict]``: File matches in FILENAME_ONLY mode.
        """
        response_format = self._coerce_response_format(response_format, return_context)
        mode = (mode or "DEEP").upper()
        if mode not in {"DEEP", "FAST", "FILENAME_ONLY"}:
            raise ValueError("mode must be one of: DEEP, FAST, FILENAME_ONLY")

        paths = self.validate_search_paths(
            self._resolve_paths(paths),
        )
        if not paths:
            msg = "No valid search paths remain after validation."
            _loguru_logger.warning(msg)
            ctx = SearchContext(max_token_budget=max_token_budget, max_loops=max_loops)
            ctx.answer = msg
            return self._render_search_output(
                ctx,
                response_format=response_format,
            )

        await self._logger.info(f"[SearchConfig] PURE_TREE_SEARCH={'enabled' if _PURE_TREE_SEARCH else 'disabled'}")

        # ---- Chat intent short-circuit (rule-based, no LLM cost) ----
        if mode != "FILENAME_ONLY" and self._is_chat_query(query):
            answer, cluster, ctx = await self._respond_chat(query, chat_history=chat_history)
            ctx.answer = answer
            ctx.cluster = cluster
            return self._render_search_output(
                ctx,
                response_format=response_format,
            )

        # ---- FILENAME_ONLY: pattern-based file discovery, no LLM ----
        if mode == "FILENAME_ONLY":
            results = await self._search_by_filename(
                query=query, paths=paths, max_depth=max_depth,
                include=include, exclude=exclude, top_k=top_k_files,
            )
            if not results:
                msg = f"No files found matching query: '{query}'"
                await self._logger.warning(msg)
                return msg
            await self._logger.success(f"Retrieved {len(results)} matching files")
            return results

        # ---- FAST / DEEP → both produce (answer, cluster, context) ----
        if mode == "FAST":
            answer, cluster, context = await self._search_fast(
                query=query, paths=paths, max_depth=max_depth,
                top_k_files=top_k_files, enable_dir_scan=enable_dir_scan,
                include=include, exclude=exclude,
                llm_fallback=llm_fallback,
            )
        else:
            budget_token = self.llm.bind_token_budget(max_token_budget)
            budget_snapshot: Dict[str, Any] = {"enabled": False}
            try:
                answer, cluster, context = await self._search_deep(
                    query=query, paths=paths,
                    max_loops=max_loops, max_token_budget=max_token_budget,
                    max_depth=max_depth, top_k_files=top_k_files,
                    enable_dir_scan=enable_dir_scan,
                    include=include, exclude=exclude,
                    spec_stale_hours=spec_stale_hours,
                    llm_fallback=llm_fallback,
                )
                budget_snapshot = self.llm.token_budget_snapshot()
            finally:
                self.llm.reset_token_budget(budget_token)
            self._record_context_telemetry(
                context,
                hard_token_budget=budget_snapshot,
            )

        # ---- Knowledge evolution ----
        if cluster and self.knowledge_evolver:
            # To avoid blocking the return of search results
            # `evolver.step` is invoked in a fire-and-forget manner.
            # In the `evolver.step`, there is a lock to ensure safety
            task = asyncio.create_task(self.knowledge_evolver.step(cluster=cluster))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        # ---- Unified return wrapping ----
        prefix = "FS" if mode == "FAST" else "DS"
        context.answer = answer
        if (answer or "").strip().lower() == _NO_RESULTS_MESSAGE.lower():
            context.cluster = cluster
        else:
            # Use read_file_ids from context if available, otherwise empty
            if cluster is None and _ANSWER_CLUSTER_RAW_SNIPPETS and context.read_file_ids:
                telemetry = getattr(context, "telemetry", None)
                by_file = (
                    telemetry.get("evidence_snippets_by_file") or {}
                    if isinstance(telemetry, dict) else {}
                )
                # Evidence-insertion order first (approximates retrieval
                # relevance, i.e. first-recorded file ranks first in A1
                # citations), remaining read files in deterministic
                # dictionary order.
                fallback_files = self._order_fallback_files(
                    context.read_file_ids, by_file,
                )
                context.cluster = self._make_answer_cluster(
                    query, answer, prefix, file_paths=fallback_files,
                    file_snippets=by_file or None,
                )
            else:
                fallback_files = list(context.read_file_ids) if context.read_file_ids else None
                context.cluster = cluster or self._make_answer_cluster(
                    query, answer, prefix, file_paths=fallback_files,
                )

        return self._render_search_output(
            context,
            response_format=response_format,
        )

    # ------------------------------------------------------------------
    # DEEP mode — parallel multi-path retrieval with ReAct fallback
    # ------------------------------------------------------------------

    async def _analyze_query_for_retrieval(
        self,
        query: str,
    ) -> Tuple[Any, str, DataRequirements]:
        """Classify intent and derive data requirements for *query*.

        Grouped into one awaitable so the pair can be scheduled alongside the
        retrieval probes: both steps read only the query, so nothing here has
        to wait for retrieval output. The two calls stay sequential inside
        because requirement analysis is conditioned on the detected intent.

        Returns ``(complexity, intent, data_requirements)``.
        """
        with self._phase("phase3_intent"):
            complexity, intent = await self._classify_query_intent(query)
        with self._phase("phase3_data_reqs"):
            data_reqs = await self._analyze_data_requirements(query, intent)
        return complexity, intent, data_reqs

    async def _search_deep(
        self,
        query: str,
        paths: List[str],
        *,
        max_loops: int = 10,
        max_token_budget: int = 128000,
        max_depth: Optional[int] = 5,
        top_k_files: int = 5,
        enable_dir_scan: bool = True,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        spec_stale_hours: float = 72.0,
        llm_fallback: bool = False,
    ) -> Tuple[str, Optional[KnowledgeCluster], SearchContext]:
        """Parallel multi-path retrieval pipeline (Phases 0a–5).

        Returns:
            ``(answer, cluster, context)`` tuple.
        """
        context = SearchContext(
            max_token_budget=max_token_budget,
            max_loops=max_loops,
        )
        # Rebind a fresh per-task usage buffer and reset the phase marker.
        # asyncio copies the context by reference at task creation, so without
        # an explicit rebind here every concurrent search would still share the
        # one buffer set at construction. Rebinding makes this task's usages,
        # token slice, and phase tags fully isolated from sibling tasks.
        self.llm_usages = _PhaseTaggedUsageList(self)
        self._current_phase = "unattributed"
        # Reset per-search format-agnostic retrieval state.
        self._snippet_article_map = {}
        self._jsonlines_cache = {}
        _llm_usage_start = len(self.llm_usages)

        # --- Adaptive compile artifact detection (shared with FAST) ---
        _scope = _PathScope(paths)
        artifacts = self._detect_compile_artifacts(paths)
        retrieval_profile = _deep_retrieval_profile()
        legacy_keyword_only = retrieval_profile == "legacy_keyword"
        confidence_policy = getattr(
            self, "_confidence_policy", ConfidenceFusionPolicy(),
        )
        route_collapse_enabled = os.getenv(
            "LENS_ROUTE_COLLAPSE", "true",
        ).strip().lower() == "true"
        self._record_context_telemetry(
            context, deep_retrieval_profile=retrieval_profile,
        )

        # ==============================================================
        # Phase 0a: Direct document analysis (intent-gated short-circuit)
        # ==============================================================
        direct = await self._try_direct_doc_analysis(query, paths)
        if direct is not None:
            return direct, self._make_answer_cluster(query, direct, "DQ", file_paths=paths), context

        # ==============================================================
        # Phase 0: Cluster reuse (instant short-circuit)
        # When reuse_knowledge=True and a similar cluster is found, we
        # return here — Phase 5 (Persistence) is not executed for that path.
        # ==============================================================
        reused = await self._try_reuse_cluster(query, paths)
        if reused is not None:
            return self._enrich_reused_content(reused), reused, context

        # P2: gradient reuse — excluded from the lexical-only ablation so the
        # baseline measures the original query-to-rga path without learned hints.
        soft_hit = (
            None if legacy_keyword_only else await self._try_soft_reuse(query, paths)
        )

        await self._logger.info(f"[search] Starting multi-path retrieval for: '{query[:80]}'")

        # ==============================================================
        # Phase 1: Query intelligence + independent zero-index probes
        # ==============================================================
        await self._logger.info(
            "[Phase 1] Parallel probing: query_intelligence + dir_scan + "
            "knowledge + spec_cache + compile artifacts"
        )
        context.increment_loop()

        if legacy_keyword_only:
            with self._phase("phase1_legacy_keyword"):
                legacy_results = await asyncio.gather(
                    self._probe_keywords(query),
                    self._analyze_query_for_retrieval(query),
                    return_exceptions=True,
                )
            keyword_result = (
                legacy_results[0]
                if not isinstance(legacy_results[0], Exception)
                else ({query: 5.0}, [query])
            )
            analysis_result = (
                legacy_results[1]
                if not isinstance(legacy_results[1], Exception)
                else None
            )
            keyword_map, keyword_list = keyword_result
            if analysis_result is None:
                complexity = self._classify_query_complexity(query)
                intent = "computation" if complexity != "simple" else "lookup"
                data_reqs = DataRequirements(
                    data_points=[query], likely_sources=[], formula=None,
                    time_period=None, intent=intent,
                    hop_type=self._detect_hop_type(query),
                )
            else:
                complexity, intent, data_reqs = analysis_result
            qi = QueryIntelligence(
                keywords=dict(keyword_map),
                intent=intent,
                complexity=complexity,
                data_points=list(data_reqs.data_points),
                likely_sources=list(data_reqs.likely_sources),
                formula=data_reqs.formula,
                time_period=data_reqs.time_period,
                expected_answer_type=data_reqs.expected_answer_type,
                target_slot=data_reqs.target_slot,
                answer_constraints=list(data_reqs.answer_constraints),
                hop_type=data_reqs.hop_type,
                reformulations=[query],
            )
            scan_result = None
            knowledge_probe = KnowledgeProbeResult([], [], "")
            spec_context = ""
            compile_hints = CompileHints([], [])
            summary_index_hits = []
            catalog_deep_hits = []
            self._record_context_telemetry(
                context,
                query_intelligence_used=False,
                legacy_keyword_count=len(keyword_list),
            )
        else:
            with self._phase("phase1_probe"):
                phase1_results = await asyncio.gather(
                    self._build_query_intelligence(query),
                    self._probe_dir_scan(paths, enable_dir_scan),
                    self._probe_knowledge_cache(query),
                    self._load_spec_context(paths, stale_hours=spec_stale_hours),
                    self._probe_compile_hints([query], scope=_scope),
                    self._probe_summary_index(query, artifacts, scope=_scope),
                    self._probe_catalog_for_deep(query, artifacts),
                    return_exceptions=True,
                )

            qi = phase1_results[0] if not isinstance(phase1_results[0], Exception) else QueryIntelligence(
                keywords={query: 5.0}, data_points=[query], reformulations=[query],
            )
            scan_result = phase1_results[1] if not isinstance(phase1_results[1], Exception) else None
            knowledge_probe = phase1_results[2] if not isinstance(phase1_results[2], Exception) else KnowledgeProbeResult([], [], "")
            spec_context = phase1_results[3] if not isinstance(phase1_results[3], Exception) else ""
            compile_hints = phase1_results[4] if not isinstance(phase1_results[4], Exception) else CompileHints([], [])
            summary_index_hits = phase1_results[5] if not isinstance(phase1_results[5], Exception) else []
            catalog_deep_hits = phase1_results[6] if not isinstance(phase1_results[6], Exception) else []

            labels = [
                "query_intelligence", "dir_scan", "knowledge", "spec_cache",
                "compile_hints", "summary_index", "catalog_deep",
            ]
            for i, label in enumerate(labels):
                if isinstance(phase1_results[i], Exception):
                    await self._logger.warning(
                        f"[Phase 1] {label} probe failed: {phase1_results[i]}"
                    )

        # Backwards compat: knowledge_probe may be a plain list from old paths.
        if isinstance(knowledge_probe, list):
            knowledge_probe = KnowledgeProbeResult(
                file_paths=knowledge_probe, extra_keywords=[], background_context="",
            )

        query_keywords = self._expand_keywords_from_reformulations(qi)
        initial_keywords = list(query_keywords)

        # Reuse signals enrich the merged prior without another oracle call.
        if soft_hit:
            for pattern in soft_hit.patterns:
                if pattern not in query_keywords:
                    query_keywords[pattern] = 6.0
                    initial_keywords.append(pattern)
        for keyword in knowledge_probe.extra_keywords:
            if keyword not in query_keywords:
                query_keywords[keyword] = 5.0
                initial_keywords.append(keyword)
        for keyword in compile_hints.extra_keywords:
            if keyword not in query_keywords:
                query_keywords[keyword] = 5.0
                initial_keywords.append(keyword)
        initial_keywords = initial_keywords[:32]

        if soft_hit and soft_hit.context_summary:
            spec_context = (
                f"{spec_context}\n\n{soft_hit.context_summary}"
                if spec_context else soft_hit.context_summary
            )
        if knowledge_probe.background_context:
            spec_context = (
                f"{spec_context}\n\n{knowledge_probe.background_context}"
                if spec_context else knowledge_probe.background_context
            )

        self._record_context_telemetry(
            context,
            query_intelligence_used=not legacy_keyword_only,
            dir_scan_cache_hit=(scan_result.cache_hit if scan_result else False),
            dir_scan_cache_mode=(scan_result.cache_mode if scan_result else "off"),
            dir_scan_cache_validation_ms=(
                scan_result.cache_validation_ms if scan_result else 0.0
            ),
            dir_scan_files_reused=(scan_result.files_reused if scan_result else 0),
            dir_scan_files_refreshed=(scan_result.files_refreshed if scan_result else 0),
            query_reformulations=qi.reformulations,
            query_entities=qi.entities,
            query_concepts=qi.concepts,
            expected_doc_type=qi.expected_doc_type,
            expected_sections=qi.expected_sections,
        )
        await self._logger.info(
            f"[Phase 1] Results: keywords={len(initial_keywords)}, "
            f"reformulations={len(qi.reformulations)}, entities={len(qi.entities)}, "
            f"dir_scan={'OK' if scan_result else 'N/A'}, "
            f"knowledge_files={len(knowledge_probe.file_paths)}, "
            f"compile_hints={len(compile_hints.file_paths)}, "
            f"summary_index={len(summary_index_hits)}, "
            f"catalog_deep={len(catalog_deep_hits)}, "
            f"soft_hit={'YES' if soft_hit else 'NO'}"
        )

        # ==============================================================
        # Phase 2: Four-path parallel retrieval (all indexless)
        # ==============================================================
        await self._logger.info(
            "[Phase 2] Parallel retrieval: multi-query rga + exact entities + "
            "document structure + directory semantics"
        )
        context.increment_loop()
        broad_keywords = [
            term for term in initial_keywords
            if term.lower() not in {entity.lower() for entity in qi.entities}
        ] or initial_keywords

        if legacy_keyword_only:
            with self._phase("phase2_legacy_keyword"):
                legacy_probe = await self._probe_keyword_matches(
                    initial_keywords[:24], paths,
                    max_depth=max_depth, include=include, exclude=exclude,
                ) if initial_keywords and not _PURE_TREE_SEARCH else ([], {})
            keyword_files, match_snippets = legacy_probe
            lexical_confidence = {}
            lexical_features = {}
            phrase_files, phrase_snippets, entity_confidence = [], {}, {}
            structure_results = []
            directory_results, directory_details = [], {}
            topic_map_results = []
            cheap_dominant_evidence: Dict[str, str] = {}
            broad_search_skipped = False
        else:
            cheap_route_first = os.getenv(
                "LENS_CHEAP_ROUTE_FIRST", "true",
            ).strip().lower() == "true"
            cheap_dominant_evidence = {}

            # Directory semantics is memory-only after the Phase 1 scan.  Run it
            # first so an exact filename/dataset match can avoid every rga call.
            if _PURE_TREE_SEARCH or scan_result is None or not enable_dir_scan:
                directory_probe = ([], {})
            else:
                try:
                    directory_probe = await self._directory_semantic_probe(
                        qi, scan_result,
                    )
                except Exception as exc:
                    await self._logger.warning(
                        f"[Phase 2] directory_semantic path failed: {exc}"
                    )
                    directory_probe = ([], {})
            directory_results, directory_details = directory_probe
            if directory_results:
                directory_top_path, directory_top_score = directory_results[0]
                directory_second_score = directory_results[1][1] if len(directory_results) > 1 else 0.0
                detail = directory_details.get(directory_top_path, {})
                if (
                    directory_top_score >= confidence_policy.config.directory_high_threshold
                    and directory_top_score - directory_second_score
                    >= confidence_policy.config.margin_threshold
                    and bool(detail.get("direct_match"))
                    and int(detail.get("signal_count") or 0) >= 2
                ):
                    cheap_dominant_evidence[directory_top_path] = (
                        "directory_direct_match"
                    )

            directory_short_circuit = bool(
                cheap_route_first
                and route_collapse_enabled
                and confidence_policy.config.mode == "soft"
                and qi.hop_type == "single"
                and cheap_dominant_evidence
            )
            if directory_short_circuit:
                phrase_files, phrase_snippets, entity_confidence = [], {}, {}
                structure_results = []
                topic_map_results = []
            else:
                secondary_tasks = [
                    self._async_noop(([], {}, {})) if _PURE_TREE_SEARCH or not qi.entities else
                    self._probe_entity_phrases(
                        qi.entities, paths,
                        max_depth=max_depth, include=include, exclude=exclude,
                    ),
                    self._structure_guided_probe(qi, artifacts, _scope),
                    self._probe_corpus_topic_map(qi, artifacts, _scope),
                ]
                with self._phase("phase2_secondary_routes"):
                    secondary_results = await asyncio.gather(
                        *secondary_tasks, return_exceptions=True,
                    )
                labels = ["entity_phrase", "structure", "corpus_topic_map"]
                for index, label in enumerate(labels):
                    if isinstance(secondary_results[index], Exception):
                        await self._logger.warning(
                            f"[Phase 2] {label} path failed: {secondary_results[index]}"
                        )
                phrase_probe = secondary_results[0] if not isinstance(secondary_results[0], Exception) else ([], {}, {})
                structure_results = secondary_results[1] if not isinstance(secondary_results[1], Exception) else []
                topic_map_results = secondary_results[2] if not isinstance(secondary_results[2], Exception) else []
                phrase_files, phrase_snippets, entity_confidence = phrase_probe
                if len(phrase_files) == 1 and entity_confidence.get(phrase_files[0], 0.0) >= 0.90:
                    cheap_dominant_evidence[phrase_files[0]] = "unique_exact_entity"

            broad_search_skipped = bool(
                cheap_route_first
                and route_collapse_enabled
                and confidence_policy.config.mode == "soft"
                and qi.hop_type == "single"
                and cheap_dominant_evidence
            )
            if broad_search_skipped:
                keyword_probe = ([], {}, {}, {})
                await self._logger.info(
                    "[Phase 2] Strong cheap route found; skipping remaining broad retrieval"
                )
            else:
                with self._phase("phase2_multi_query"):
                    keyword_probe = (
                        await self._probe_multi_query_matches(
                            qi, broad_keywords[:32], paths,
                            max_depth=max_depth, include=include, exclude=exclude,
                        )
                        if not _PURE_TREE_SEARCH and broad_keywords
                        else ([], {}, {}, {})
                    )
            keyword_files, match_snippets, lexical_confidence, lexical_features = keyword_probe
        for file_path, snippets in phrase_snippets.items():
            bucket = match_snippets.setdefault(file_path, [])
            for snippet in snippets:
                if snippet not in bucket:
                    bucket.append(snippet)
        dir_scan_files = [item[0] for item in directory_results]

        if not legacy_keyword_only:
            self._record_context_telemetry(
                context,
                cheap_route_first_enabled=cheap_route_first,
                broad_multi_query_skipped=broad_search_skipped,
                cheap_dominant_evidence=cheap_dominant_evidence,
            )

        await self._logger.info(
            f"[Phase 2] Results: keyword={len(keyword_files)}, "
            f"entity={len(phrase_files)}, structure={len(structure_results)}, "
            f"directory={len(directory_results)}, topic_map={len(topic_map_results)}"
        )

        # --- Phase 2.5: Zero-hit rescue --------------------------------
        # Compound keyword phrases ("hardcore punk origins") can miss every
        # literal match while the corpus does contain the constituent terms,
        # and a high-only dir_scan gate can reject every candidate. When all
        # probes come up empty the pipeline would otherwise reach synthesis
        # with zero files, so retry once with decomposed keywords and a
        # relaxed acceptance level before giving up.
        if _ZERO_HIT_RESCUE and not _PURE_TREE_SEARCH:
            _probe_hits = (
                len(keyword_files) + len(phrase_files) + len(dir_scan_files)
                + len(structure_results) + len(catalog_deep_hits)
                + len(compile_hints.file_paths) + len(summary_index_hits)
                + len(topic_map_results) + len(knowledge_probe.file_paths)
            )
            if _probe_hits == 0:
                with self._phase("zero_hit_rescue"):
                    rescue_keyword_files, rescue_scan_files = await self._zero_hit_rescue(
                        query,
                        initial_keywords,
                        paths,
                        scan_result,
                        enable_dir_scan=enable_dir_scan,
                        max_depth=max_depth,
                        include=include,
                        exclude=exclude,
                        context=context,
                    )
                keyword_files = rescue_keyword_files or keyword_files
                dir_scan_files = rescue_scan_files or dir_scan_files
                if rescue_scan_files:
                    directory_results = [
                        (file_path, 0.1) for file_path in rescue_scan_files
                    ]

        # ==============================================================
        # Phase 3: Query projection + weighted RRF file fusion
        # ==============================================================
        context.increment_loop()
        _query_complexity = qi.complexity
        _query_intent = qi.intent
        data_reqs = self._query_intelligence_data_requirements(qi)

        await self._logger.info(
            f"[Phase 3] Query: complexity={_query_complexity}, "
            f"intent={_query_intent}, hop={data_reqs.hop_type}, "
            f"data_points={len(data_reqs.data_points)}, "
            f"formula={data_reqs.formula or 'N/A'}"
        )

        extra_knowledge_files = list(knowledge_probe.file_paths)
        if soft_hit:
            extra_knowledge_files = soft_hit.file_paths + extra_knowledge_files
        existing_results = (
            [item[0] for item in topic_map_results]
            + catalog_deep_hits + compile_hints.file_paths + summary_index_hits
            + extra_knowledge_files
        )
        if legacy_keyword_only:
            merged_files, fusion_scores = self._rerank_files_for_evidence_coverage(
                keyword_files,
                query,
                data_reqs,
                match_snippets=match_snippets,
            )
            confidence_decision = ConfidenceDecision(
                ranked_files=list(merged_files),
                fusion_scores=dict(fusion_scores),
                global_confidence={},
                route_confidence={},
                supporting_routes={},
                reason="legacy_keyword_profile",
            )
        else:
            route_rankings = {
                "lexical": keyword_files,
                "entity": phrase_files,
                "structure": [item[0] for item in structure_results],
                "directory": [item[0] for item in directory_results],
                "existing": existing_results,
            }
            route_scores = {
                "lexical": lexical_confidence,
                "entity": entity_confidence,
                "structure": {item[0]: item[1] for item in structure_results},
                "directory": {item[0]: item[1] for item in directory_results},
                "existing": {item[0]: min(0.65, item[1]) for item in topic_map_results},
            }
            route_collapse_eligible = (
                route_collapse_enabled
                and data_reqs.hop_type == "single"
                and _query_intent in {"lookup", "computation"}
            )
            confidence_decision = confidence_policy.fuse(
                route_rankings,
                route_scores,
                fast_track_eligible=route_collapse_eligible,
                dominant_evidence=cheap_dominant_evidence,
                allow_loop_reduction=(
                    _query_intent == "lookup" and len(data_reqs.data_points) <= 2
                ),
            )
            merged_files = confidence_decision.ranked_files
            fusion_scores = confidence_decision.fusion_scores
        if not merged_files:
            merged_files = self._merge_file_paths(
                keyword_files=keyword_files + phrase_files,
                dir_scan_files=dir_scan_files,
                knowledge_hits=existing_results,
            )
        structure_anchors = {
            file_path: anchors
            for file_path, _score, anchors in structure_results
            if anchors
        }
        self._record_context_telemetry(
            context,
            **confidence_decision.telemetry(),
            confidence_mode=confidence_policy.config.mode,
            confidence_thresholds={
                "global": confidence_policy.config.global_threshold,
                "margin": confidence_policy.config.margin_threshold,
                "route_support": confidence_policy.config.route_support_threshold,
                "directory_high": confidence_policy.config.directory_high_threshold,
                "entity_high": confidence_policy.config.entity_high_threshold,
                "min_supporting_routes": confidence_policy.config.min_supporting_routes,
            },
            directory_semantic_details=directory_details,
            lexical_confidence_features=lexical_features,
            lexical_confidence_version=os.getenv(
                "LENS_LEXICAL_CONFIDENCE_VERSION", "v2",
            ),
            structure_probe_anchors=structure_anchors,
            evidence_reranking_applied=bool(fusion_scores),
            evidence_reranking_scores=fusion_scores,
        )
        target_files = self._select_target_files(
            merged_files,
            _scope,
            artifacts,
            max_files=top_k_files,
        )
        standard_target_files = list(target_files)
        fast_track_active = bool(
            confidence_decision.fast_track
            and confidence_decision.dominant_file in target_files
        )
        if fast_track_active:
            fast_limit = confidence_policy.config.fast_track_max_files
            dominant = confidence_decision.dominant_file
            target_files = [dominant] + [
                file_path for file_path in target_files if file_path != dominant
            ][: max(0, fast_limit - 1)]
        self._record_context_telemetry(
            context,
            evidence_reranking_selected_files=target_files,
            dominant_route_original_targets=standard_target_files,
            dominant_route_selected_targets=target_files,
            dominant_route_saved_file_reads=max(
                0, len(standard_target_files) - len(target_files),
            ) if fast_track_active else 0,
        )

        await self._logger.info(
            f"[Phase 3] Merged {len(merged_files)} files, "
            f"target {len(target_files)} for agentic retrieval"
        )

        # ==============================================================
        # Phase 4-4.5: Retrieval + synthesis
        # ==============================================================
        # Prior-warmed agentic loop (default): the parallel prior seeds a
        # single stateful agent that both retrieves and answers, so the
        # reasoning linking evidence to the question survives to the answer.
        # Legacy split path (flag off) retained for ablation.
        retrieval: Optional[RetrievalResult] = None
        # Seed the mechanism markers before any path runs, so downstream
        # telemetry always carries an explicit False and a mechanism that fires
        # — in the loop's Phase 4.7 bridge re-search or the legacy split path
        # — overwrites it. Seeding here rather than after the branch keeps the
        # loop attribution intact: Phase 4.7 runs before the split-path block.
        self._record_context_telemetry(
            context,
            self_correct_entered=False,
            bridge_research_used=False,
            forced_guess_used=False,
        )
        if _AGENTIC_LOOP_MODE:
            with self._phase("phase4_loop"):
                # Preserve the loop path's historical six-iteration ceiling;
                # ``max_loops`` may lower it, while confidence fast-track can
                # lower it further for a dominant single-document route.
                standard_loop_limit = max(1, min(max_loops, 6))
                loop_limit = (
                    min(
                        confidence_policy.config.fast_track_max_loops,
                        standard_loop_limit,
                    )
                    if (
                        fast_track_active
                        and confidence_decision.reasoning_profile == "reduced"
                    ) else standard_loop_limit
                )
                try:
                    fast_token_fraction = max(0.25, min(
                        0.8,
                        float(os.getenv("LENS_FAST_TRACK_TOKEN_FRACTION", "0.55")),
                    ))
                except ValueError:
                    fast_token_fraction = 0.55
                attempt_token_budget = (
                    max(4_096, int(max_token_budget * fast_token_fraction))
                    if fast_track_active else max_token_budget
                )
                answer, should_save = await self._agentic_loop_search(
                    query, data_reqs, target_files, context, paths=paths,
                    match_snippets=match_snippets,
                    structure_anchors=structure_anchors,
                    dominant_route=fast_track_active,
                    max_loops=loop_limit,
                    max_token_budget=attempt_token_budget,
                )
                if (
                    fast_track_active
                    and (
                        standard_target_files != target_files
                        or loop_limit < max_loops
                    )
                    and self._fast_track_requires_fallback(answer, context)
                ):
                    self._record_context_telemetry(
                        context,
                        dominant_route_fallback=True,
                        dominant_route_fallback_reason="insufficient_fast_track_evidence",
                    )
                    await self._logger.info(
                        "[Phase 4] Dominant-route evidence insufficient; "
                        "restoring the full fused candidate set"
                    )
                    target_files = standard_target_files
                    answer, should_save = await self._agentic_loop_search(
                        query, data_reqs, target_files, context, paths=paths,
                        match_snippets=match_snippets,
                        structure_anchors=structure_anchors,
                        dominant_route=False,
                        max_loops=standard_loop_limit,
                        max_token_budget=max_token_budget,
                    )
                elif fast_track_active:
                    self._record_context_telemetry(
                        context,
                        dominant_route_fallback=False,
                        dominant_route_loop_budget=loop_limit,
                        dominant_route_skipped_work=[
                            "additional_target_file_reads",
                            "extended_agent_loops",
                        ],
                    )
            answer = self._finalize_answer(query, answer, data_reqs)
            cluster = None
            self._record_context_telemetry(
                context,
                agentic_loop_used=True,
                hop_type=data_reqs.hop_type,
            )
            await self._logger.info("[Phase 4] Prior-warmed agentic loop complete")
            # Phase 4.7 (loop path): posterior-driven bridge re-search. The
            # dedicated second-hop mechanism was reachable only from the legacy
            # split path; reconnect it here so a bridge question whose first hop
            # resolved to the wrong entity can recover a second hop. Env-gated
            # and scoped to bridge hop_type, so single-hop queries are untouched.
            if _LOOP_BRIDGE_RESEARCH and data_reqs.hop_type == "bridge":
                with self._phase("phase4_7_loop_bridge"):
                    answer = await self._loop_bridge_recover(
                        query, answer, data_reqs, context, paths,
                    )
            # Phase 4.9 (loop path): answer resolution stack. Restores the
            # exit-side answer-evidence alignment the legacy split path ran
            # as Phases 4.6-4.8, against the evidence the loop actually read.
            if _query_intent != "computation":
                with self._phase("phase4_9_answer_resolution"):
                    answer = await self._resolve_loop_answer(
                        query, answer, _query_intent, data_reqs, context,
                    )
            # Phase 4.95: apply the answer policy to the agent's own evidence
            # rating. The loop always returns a candidate, so withholding it is
            # a presentation decision the consumer owns, made here from an
            # explicit rating rather than reconstructed from a refusal.
            answer = self._apply_answer_presentation(answer, context)
        else:
            with self._phase("phase4_retrieve"):
                retrieval = await self._agentic_retrieve(
                    query, data_reqs, target_files, context, paths=paths,
                    match_snippets=match_snippets,
                    structure_anchors=structure_anchors,
                )
            await self._logger.info(
                f"[Phase 4] Retrieval: {retrieval.rounds_used} rounds, "
                f"complete={retrieval.is_complete}, "
                f"{sum(len(ps) for ps in retrieval.pages_extracted.values())} pages"
            )
            with self._phase("phase4_5_synthesis"):
                answer, should_save, cluster = await self._synthesize_from_retrieval(
                    query, _query_intent, retrieval, merged_files,
                    formula=data_reqs.formula,
                    background_context=spec_context,
                    data_reqs=data_reqs,
                    context=context,
                )

        # ==============================================================
        # Phase 4.6: Self-correction (conditional; legacy split path only)
        # ==============================================================
        sc_retrieval: Optional[RetrievalResult] = None
        if not _AGENTIC_LOOP_MODE and answer == _NO_RESULTS_MESSAGE:
            self._record_context_telemetry(context, self_correct_entered=True)
            sc_retrieval = await self._deep_agentic_self_correct(
                query, data_reqs, retrieval,
                merged_files, target_files, context,
                paths=paths,
            )
            if sc_retrieval is not None:
                answer, should_save, cluster = (
                    await self._synthesize_from_retrieval(
                        query, _query_intent, sc_retrieval, merged_files,
                        formula=data_reqs.formula,
                        background_context=spec_context,
                        data_reqs=data_reqs,
                        context=context,
                    )
                )

        # Benchmark-gated last resort: a refusal scores as a wrong answer in
        # benchmarks with no abstention reward, so make one best-effort
        # attempt from whatever evidence was gathered. (Loop mode's answer
        # contract already forbids refusing on partial evidence.)
        if not _AGENTIC_LOOP_MODE and answer == _NO_RESULTS_MESSAGE:
            best_effort_source = sc_retrieval if sc_retrieval is not None else retrieval
            guessed = await self._forced_guess_answer(
                query, best_effort_source, data_reqs, context,
            )
            if guessed:
                answer, should_save, cluster = guessed, False, None

        # ==============================================================
        # Phase 4.75: Computation verification
        # ==============================================================
        if answer and answer != _NO_RESULTS_MESSAGE and _query_intent == "computation":
            answer, was_corrected = await self._verify_computation(
                query,
                answer,
                evidence=self._loop_evidence_text(context),
                context=context,
            )
            if was_corrected:
                _, should_save, _ = self._parse_summary_response(answer)

        # ==============================================================
        # Phase 4.8: Answer span calibration (legacy split path only)
        # ==============================================================
        if (
            not _AGENTIC_LOOP_MODE
            and answer and answer != _NO_RESULTS_MESSAGE
            and _query_intent != "computation"
        ):
            _calibration_source = sc_retrieval if sc_retrieval is not None else retrieval
            answer = await self._calibrate_answer_span(
                query,
                answer,
                (_calibration_source.evidence or "") if _calibration_source else "",
                data_reqs=data_reqs,
                context=context,
            )

        # Sync LLM token accounting into context
        new_usages = self.llm_usages[_llm_usage_start:]
        for usage in new_usages:
            if usage and isinstance(usage, dict):
                total_tok = usage.get("total_tokens", 0)
                if total_tok == 0:
                    total_tok = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                context.add_llm_tokens(total_tok, usage=usage)

        # ==============================================================
        # Phase 5: Persistence (quality-gated)
        # Skipped when Phase 4 quality check says the answer is low-quality
        # or when Phase 0 reused a cluster (early-returned above).
        # ==============================================================
        phase5_tasks = []
        if cluster and should_save:
            self._add_query_to_cluster(cluster, query)
            phase5_tasks.append(self._save_cluster_with_embedding(cluster))
        elif not should_save:
            await self._logger.info("[Phase 5] Quality gate: low-quality answer, skipping cluster save")
            cluster = None
        phase5_tasks.append(self._save_spec_context(paths, context, scan_result=scan_result))
        results = await asyncio.gather(*phase5_tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                _loguru_logger.warning(f"[Phase 5] Persistence task failed: {r}")

        await self._logger.success(f"[search] Complete: {context.summary()}")
        return answer, cluster, context

    # ------------------------------------------------------------------
    # Phase 0a: Direct document analysis (intent-gated)
    # ------------------------------------------------------------------

    async def _try_direct_doc_analysis(
        self,
        query: str,
        paths: List[str],
    ) -> Optional[str]:
        """Short-circuit for document-level queries (e.g. "summarize this document").

        Uses the LLM to classify query intent (language-agnostic).  When
        a whole-document operation is detected **and** suitable files exist
        in *paths*, their content is fed directly to the LLM — bypassing
        the heavyweight keyword / dir-scan / evidence pipeline.

        Returns:
            LLM answer string, or None if the short-circuit does not apply.
        """
        from sirchmunk.doc_qa import (
            detect_doc_intent,
            collect_doc_files,
            analyse_documents,
        )

        # Step 1: file gate — skip early if paths contain no loadable docs
        doc_files = collect_doc_files(paths)
        if not doc_files:
            return None

        # Step 2: LLM intent classification (cheap, stream=False)
        operation = await detect_doc_intent(query, self.llm, self.llm_usages)
        if operation is None:
            return None

        # Computation/comparison queries need the full evidence pipeline
        if re.search(
            r'\b(?:ratio|margin|growth.?rate|turnover|coverage'
            r'|what is (?:the )?fy\d|calculate|compute'
            r'|improv(?:ing|ed)|declin(?:ing|ed)'
            r'|which .{0,30}(?:best|worst|most|least|highest|lowest))\b',
            query, re.IGNORECASE,
        ):
            return None

        filenames = ", ".join(Path(d.path).name for d in doc_files)
        await self._logger.info(
            f"[DocQA] Intent '{operation}' detected — "
            f"loading {len(doc_files)} file(s) for direct analysis: {filenames}"
        )

        # Step 3: for summary operations, use the chunked summarizer
        # with optional smart dir scanning; for other operations, use the
        # general analyser.
        if operation in ("summarize", "summary", "extract"):
            scan_result = None
            if self._has_directory_paths(paths):
                scan_result = await self._probe_dir_scan(paths, max_files=300)
            answer = await self._summarize_documents(
                query, paths, scan_result=scan_result,
            )
        else:
            answer = await analyse_documents(
                query=query,
                doc_files=doc_files,
                llm=self.llm,
                llm_usages=self.llm_usages,
            )

        if answer:
            await self._logger.success("[DocQA] Direct document analysis complete")
        return answer

    # ------------------------------------------------------------------
    # Chat intent detection — short-circuit for non-search queries
    # ------------------------------------------------------------------

    @staticmethod
    def _is_chat_query(query: str) -> bool:
        """Return True for obvious conversational queries (rule-based, no LLM)."""
        return bool(_CHAT_QUERY_RE.match(query.strip()))

    async def _respond_chat(
        self,
        query: str,
        context: Optional[SearchContext] = None,
        *,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, Optional[KnowledgeCluster], SearchContext]:
        """Generate a direct conversational response (single LLM call, no retrieval)."""
        await self._logger.info(
            f"[search] Chat intent detected — responding directly: '{query[:60]}'"
        )
        ctx = context or SearchContext()
        messages = [
            {"role": "system", "content": _CHAT_RESPONSE_SYSTEM},
            *(chat_history or []),
            {"role": "user", "content": query},
        ]
        resp = await self.llm.achat(messages=messages, stream=False)
        self.llm_usages.append(resp.usage)
        if resp.usage and isinstance(resp.usage, dict):
            ctx.add_llm_tokens(
                resp.usage.get("total_tokens", 0), usage=resp.usage,
            )
        return resp.content or "", None, ctx

    # ------------------------------------------------------------------
    # Document summarization — shared by FAST & DEEP summary intent
    # ------------------------------------------------------------------

    _SUMMARY_MAX_CONTEXT_CHARS = 100_000
    _SUMMARY_CHUNK_CHARS = 50_000
    _SUMMARY_MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 MB — sampling handles large files

    @guard_source("paths")
    async def _summarize_documents(
        self,
        query: str,
        paths: List[str],
        *,
        top_k_files: int = 5,
        scan_result=None,
    ) -> Optional[str]:
        """Summarize documents from *paths* with smart content sampling.

        When *scan_result* (from a prior directory scan) is provided, the
        LLM ranks candidates first so only the most relevant files are
        summarized.  Otherwise falls back to ``collect_doc_files``.

        Small files are loaded in full; large files are sampled (head + mid +
        tail).  When the total content exceeds the LLM context budget, the
        documents are processed in chunks — each chunk is summarized
        independently, then the partial summaries are merged in a final pass.

        Returns:
            Summary string, or ``None`` if no documents could be loaded.
        """
        from sirchmunk.doc_qa import collect_doc_files, _extract_text, _sample_text

        summary_paths: Optional[List[str]] = None

        # When a scan result is available, use LLM ranking to pick candidates
        if scan_result is not None:
            ranked = await self._rank_dir_scan_candidates(
                query, scan_result,
                top_k=top_k_files * 2,
                include_medium=True,
            )
            if ranked:
                summary_paths = ranked[:top_k_files]
                await self._logger.info(
                    f"[Summary] Dir scan selected {len(summary_paths)} relevant file(s)"
                )

        doc_files = collect_doc_files(
            summary_paths or paths,
            max_files=top_k_files,
            max_file_size=self._SUMMARY_MAX_FILE_SIZE,
        )
        if not doc_files:
            await self._logger.warning(
                f"[Summary] No loadable documents found in paths: {paths}"
            )
            return None

        doc_texts: List[Tuple[str, str]] = []
        total_chars = 0
        for df in doc_files:
            text = await _extract_text(df)
            if text:
                fname = Path(df.path).name
                doc_texts.append((fname, text))
                total_chars += len(text)
            else:
                await self._logger.warning(
                    f"[Summary] Text extraction failed for: {Path(df.path).name}"
                )

        if not doc_texts:
            await self._logger.warning("[Summary] No text could be extracted from collected documents")
            return None

        await self._logger.info(
            f"[Summary] Loaded {len(doc_texts)} doc(s), "
            f"total {total_chars} chars"
        )

        needs_sampling = total_chars > self._SUMMARY_MAX_CONTEXT_CHARS
        per_file_budget = (
            self._SUMMARY_MAX_CONTEXT_CHARS // len(doc_texts)
            if needs_sampling else 0
        )

        parts: List[str] = []
        for fname, text in doc_texts:
            content = _sample_text(text, per_file_budget) if needs_sampling else text
            parts.append(f"#### File: {fname}\n```\n{content}\n```")

        combined = "\n\n".join(parts)

        if len(combined) <= self._SUMMARY_CHUNK_CHARS:
            return await self._llm_summarize_docs(combined, query)

        return await self._llm_chunked_summarize(combined, query)

    async def _llm_summarize_docs(self, documents: str, query: str) -> str:
        """Single-pass LLM summarization."""
        prompt = DOC_SUMMARY.format(documents=documents, user_input=query)
        resp = await self.llm.achat(
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        self.llm_usages.append(resp.usage)
        return resp.content or ""

    async def _llm_chunked_summarize(self, combined: str, query: str) -> str:
        """Multi-pass chunked summarization for large content."""
        chunk_size = self._SUMMARY_CHUNK_CHARS
        chunks = [
            combined[i:i + chunk_size]
            for i in range(0, len(combined), chunk_size)
        ]
        await self._logger.info(
            f"[Summary] Content exceeds single-pass limit — "
            f"splitting into {len(chunks)} chunk(s)"
        )

        partial_summaries: List[str] = []
        for idx, chunk in enumerate(chunks, 1):
            await self._logger.info(f"[Summary] Summarizing chunk {idx}/{len(chunks)}")
            prompt = DOC_CHUNK_SUMMARY.format(chunk=chunk, user_input=query)
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
            self.llm_usages.append(resp.usage)
            if resp.content:
                partial_summaries.append(resp.content)

        if not partial_summaries:
            return ""
        if len(partial_summaries) == 1:
            return partial_summaries[0]

        merged_input = "\n\n---\n\n".join(
            f"**Part {i}**\n{s}" for i, s in enumerate(partial_summaries, 1)
        )
        prompt = DOC_MERGE_SUMMARIES.format(summaries=merged_input, user_input=query)
        resp = await self.llm.achat(
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        self.llm_usages.append(resp.usage)
        return resp.content or ""

    # ------------------------------------------------------------------
    # FAST mode — greedy search with early termination
    # ------------------------------------------------------------------

    _FAST_TEXT_EXTENSIONS = {
        ".txt", ".md", ".rst", ".csv", ".log", ".tsv",
        ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".xml",
        ".html", ".htm", ".sh", ".toml", ".cfg", ".ini", ".conf",
        ".css", ".bash", ".java", ".c", ".cpp", ".h", ".go", ".rs",
    }
    _FAST_CONTEXT_WINDOW = 30  # ± lines around each grep hit
    _FAST_MAX_EVIDENCE_CHARS = 40_000
    _FAST_SMALL_FILE_THRESHOLD = 100_000  # 100K chars - read full file instead of grep sampling

    # --- Wiki-enhanced ranking constants ---
    _WIKI_BLEND_ALPHA = 0.85
    """TF-IDF weight in the hybrid score; Wiki weight = 1 - alpha."""
    _WIKI_MAX_SCORE = 10.0
    """Upper bound for the wiki relevance score."""
    _WIKI_CATALOG_KEYWORD_OVERLAP_MAX = 5.0
    """Maximum sub-score for catalog summary keyword overlap."""
    _WIKI_TREE_AVAILABILITY_BONUS = 0.5
    """Bonus for files that have a compiled tree index (weak signal)."""
    _WIKI_CATALOG_PRESENCE_FULL = 2.0
    """Catalog presence bonus for summaries > 100 chars."""
    _WIKI_CATALOG_PRESENCE_MEDIUM = 1.5
    """Catalog presence bonus for summaries > 30 chars (must be < FULL)."""
    _WIKI_CATALOG_PRESENCE_MINIMAL = 1.0
    """Catalog presence bonus for summaries > 0 chars."""
    _TREE_CACHE_SCAN_LIMIT = 200
    """Max tree JSON files to parse during artifact detection."""
    _CATALOG_LISTING_MAX_ENTRIES = 20
    """Max catalog entries in the enriched listing for Step 1."""
    _ENABLE_EMBEDDING_FALLBACK: bool = True
    """Enable embedding + BM25 hybrid fallback when rga returns zero results."""
    _CATALOG_KEYWORD_MIN_LEN = 2
    """Minimum character length for a catalog keyword token."""
    _CATALOG_KEYWORD_MAX_LEN = 20
    """Maximum character length for a catalog keyword token."""
    _CATALOG_SUMMARY_TRUNCATE = 200
    """Max chars of catalog summary shown in the listing."""
    _SUMMARY_INDEX_TOP_K = 3
    """Maximum files returned by proactive summary index BM25 probe."""
    _DEEP_CATALOG_TOP_K = 3
    """Maximum files returned by catalog keyword-overlap probe in DEEP mode."""

    # --- Tree-guided sampling constants ---
    _TREE_SAMPLE_MAX_SECTIONS = 8
    """Max tree sections to include per file in tree-guided sampling."""
    _TREE_SAMPLE_SECTION_MAX_CHARS = 3000
    """Max chars per tree section."""
    _TREE_SAMPLE_RGA_SUPPLEMENT = True
    """Whether to append rga evidence after tree sections as supplementary context."""
    _TREE_ROOT_HINTS_MAX_FILES = 10
    """Maximum number of tree roots to include in FAST Step 1 hints."""
    _FAST_TREE_PROBE_MAX_FILES = 2
    """Maximum files returned by active tree probing in FAST mode."""
    _DEEP_TREE_PROBE_MAX_FILES = 3
    """Maximum files returned by tree index probing in DEEP mode."""
    _TREE_ROOT_HINT_TRUNCATE = 150
    """Max chars of tree root summary in Step 1 structure hints."""
    _CHAR_RANGE_MAX_SPAN_RATIO: float = 0.8
    """char_range spanning more than this ratio of the document is treated as invalid."""

    # --- Tree probe / RGA fusion ---
    _TREE_PROBE_RANKING_BOOST: float = 3.0
    """Score boost (0-10 scale) for files selected by LLM tree probing."""

    # --- Hierarchical file selection for large tree pools ---
    _TREE_PREFILTER_THRESHOLD: int = 15
    """Tree pool size above which rule-based pre-filtering is applied."""
    _TREE_PREFILTER_MAX_CANDIDATES: int = 10
    """Maximum candidate trees forwarded to the LLM after pre-filtering."""
    _TREE_PREFILTER_MIN_SCORE: float = 0.5
    """Minimum relevance score for a tree to survive pre-filtering."""

    # --- Tree navigation ---
    _TREE_NAV_MAX_RESULTS: int = 8
    """Primary max_results for LLM-driven tree navigation."""
    _NAV_RETRY_MIN_EVIDENCE_CHARS: int = 200
    """Evidence below this length triggers a retry with expanded results."""
    _NAV_RETRY_EXPANDED_RESULTS: int = 12
    """Expanded max_results for retry navigation pass."""

    _CHAR_RANGE_MIN_SPAN: int = 200
    """Minimum char_range span to trust as substantive content.

    Nodes whose char_range covers fewer characters than this threshold
    (e.g. a TOC entry that only records the section title) are demoted
    to page-level extraction when a valid page_range is available.
    """

    _NAV_COMPLEMENT_MIN_COMPONENTS: int = 2
    """Minimum query decomposition components to trigger complementary navigation."""

    _NAV_PAGE_MARGIN: int = 1
    """Extra pages to extract on each side of a leaf's page_range."""

    _NAV_REF_PAGE_MAX: int = 5
    """Maximum referenced-but-uncovered pages to extract as gap-fill."""

    # --- Table evidence budgets ---
    _TABLE_EVIDENCE_DEFAULT_CHARS: int = 25_000
    """Default max_chars for _format_table_evidence."""
    _TABLE_EVIDENCE_PER_RANGE_CHARS: int = 8_000
    """Max chars for per-page-range table supplement in tree nav."""
    _TABLE_EVIDENCE_STANDALONE_CHARS: int = 20_000
    """Max chars for standalone table digest fallback when tree nav evidence is thin."""
    _TABLE_CROSS_SECTION_CHARS: int = 6_000
    """Max chars for cross-section table supplement drawn from pages outside
    the navigated leaf ranges.  Ensures data-dense tables in distant
    document sections (e.g. financial statements when leaves are in
    management discussion) are included."""
    _TABLE_EVIDENCE_NAV_OVERLAP_CHARS: int = 8_000
    """Reduced table evidence budget for files that are already receiving
    parallel tree navigation.  Since tree_ev will provide targeted evidence,
    the RGA path uses a smaller budget to supply incremental tables,
    leaving room for more diverse evidence."""
    _DEEP_CROSS_SECTION_MIN_EVIDENCE: int = 8_000
    """Cross-section table supplement is skipped when existing tree-nav
    evidence already exceeds this threshold (chars), preventing overload."""

    _QUANTITATIVE_INTENT_THRESHOLD: float = 0.55
    """Minimum quantitative intent score to force cross-section table
    retrieval regardless of existing evidence volume."""

    _TABLE_CROSS_SECTION_BUDGET_SCALE: float = 1.0
    """Maximum additional budget multiplier for cross-section tables
    when quantitative intent is high.  Budget scales linearly from
    1x to (1 + scale)x as intent goes from threshold to 1.0."""

    # --- Self-correction expanded sampling ---
    _SELF_CORRECT_EXPANDED_NAV_RESULTS: int = 10
    """Expanded tree navigation leaf count for same-file re-sampling (default nav uses 5)."""
    # --- Agentic retrieval ---
    _PAGINATED_EXTENSIONS: frozenset = frozenset({".pdf"})
    """File extensions that support page-based extraction via ``extract_pages``."""
    _AGENTIC_MAX_ROUNDS: int = 3
    """Maximum retrieval rounds in the agentic loop."""
    _AGENTIC_MAX_PAGES_PER_ROUND: int = 8
    """Maximum new pages to extract per round per file."""
    _AGENTIC_MAX_TOTAL_PAGES: int = 20
    """Maximum total pages across all rounds."""
    _AGENTIC_MAX_FILES: int = 3
    """Maximum files to process through agentic retrieval."""
    _AGENTIC_SECTION_MAP_DEPTH: int = 8
    """Section map depth for agentic page selection."""
    _AGENTIC_EVIDENCE_MAX_CHARS: int = 60_000
    """Maximum evidence characters to feed to synthesis prompt. Sized for
    long-context backends: small-file corpora are digested as full text
    rather than compressed excerpts."""
    _EVIDENCE_SNIPPET_MAX_CHARS: int = 4_000
    """Per-read cap on evidence text mirrored into telemetry for sentence-level
    evidence metrics. Bounds telemetry size independent of document length."""
    _EVIDENCE_SNIPPET_MAX_COUNT: int = 20
    """Overall cap on evidence snippets retained in telemetry per query."""
    _EVIDENCE_SNIPPET_MAX_PER_FILE: int = 8
    """Per-file cap on evidence snippets in the per-file aggregation
    (``evidence_snippets_by_file``). Same value as the per-round page budget
    so one round of full-page reads always fits."""
    _MATCH_OVERLAP_MIN_CHARS: int = 6
    """Minimum normalized length for a grep match line to participate in the
    page-overlap ordering of short-document evidence. Excludes degenerate
    one-character hits without any corpus-specific assumptions."""
    _TWO_STAGE_INTENTS: frozenset = frozenset({"computation", "comparison"})
    """Intents that benefit from a two-stage (extraction + synthesis) answer
    pipeline. Other intents skip Stage 1 to avoid redundant LLM cost."""
    _SHORT_DOC_THRESHOLD: int = 30
    """Documents with this many pages or fewer are extracted in full."""

    # --- Evidence acceptance thresholds ---
    _EVIDENCE_MIN_ACCEPT_LENGTH: int = 800
    """Minimum evidence character length for heuristic override."""
    _EVIDENCE_KEYWORD_COVERAGE_THRESHOLD: float = 0.3
    """Minimum keyword coverage ratio for heuristic override."""

    _NUMERIC_INTENT_KEYWORDS: frozenset = frozenset({
        "revenue", "margin", "ratio", "ebitda", "income", "profit", "loss",
        "cash", "debt", "equity", "eps", "dpo", "growth", "rate",
        "percentage", "amount", "total", "net", "gross", "cost", "expense",
        "sales", "fy", "fiscal",
    })
    """Keywords indicating numeric/financial intent in a query."""

    _LLM_FALLBACK_EVIDENCE = (
        "[No relevant documents found]\n\n"
        "The search did not find relevant content in the available documents. "
        "Please answer the user's question based on your own knowledge. "
        "Clearly indicate that this answer is from LLM knowledge, "
        "not from retrieved documents."
    )

    async def _search_fast(
        self,
        query: str,
        paths: List[str],
        *,
        max_depth: Optional[int] = 5,
        top_k_files: int = 3,
        enable_dir_scan: bool = True,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        llm_fallback: bool = False,
    ) -> Tuple[str, Optional[KnowledgeCluster], SearchContext]:
        """Greedy search: 2-3 LLM calls, single best file, focused evidence.

        Two-level keyword cascade extracted in one LLM call:
        primary (compound phrase) is tried first; if it misses, fallback
        (atomic terms) is tried.  When ``enable_dir_scan`` is True and
        paths contain directories, a directory scan runs concurrently with
        keyword extraction and acts as a fallback retrieval path.

        Returns:
            ``(answer, cluster, context)`` — same triple as ``_search_deep``
            so the caller can handle both modes uniformly.
        """
        context = SearchContext()
        await self._logger.info(f"[FAST] Starting greedy search for: '{query[:80]}'")

        # Reset per-session tree navigation cache
        self._tree_nav_cache = _TreeNavCache()

        # --- Adaptive compile artifact detection (one-shot, zero LLM) ---
        _scope = _PathScope(paths)
        artifacts = self._detect_compile_artifacts(paths)
        if artifacts.catalog or artifacts.tree_available_paths:
            await self._logger.info(
                f"[FAST:Artifacts] catalog={'yes' if artifacts.catalog else 'no'} "
                f"({len(artifacts.catalog) if artifacts.catalog else 0} docs), "
                f"trees={len(artifacts.tree_available_paths)}"
            )

        # ==============================================================
        # Step 0: Cluster reuse — instant short-circuit (no LLM cost)
        # When reuse succeeds we return here; no persistence step runs.
        # ==============================================================
        reused = await self._try_reuse_cluster(query, paths)
        if reused is not None:
            await self._logger.success("[FAST] Reused cached knowledge cluster")
            return self._enrich_reused_content(reused), reused, context

        # P2: gradient reuse — structured hints from moderately similar clusters
        soft_hit = await self._try_soft_reuse(query, paths)

        # ==============================================================
        # Step 1: Fused LLM query analysis + document routing
        # When a compiled document catalog exists, the LLM sees all
        # document summaries and selects the most relevant ones in the
        # same call that extracts keywords (zero extra LLM cost).
        # ==============================================================
        catalog = artifacts.catalog
        catalog_routed_files: List[str] = []
        catalog_confidence: str = "low"

        # Build tree root hints for enhanced query analysis
        tree_hints = ""
        if artifacts and artifacts.tree_available_paths:
            tree_hints = self._build_tree_root_hints(artifacts)

        if catalog:
            listing = self._build_enriched_catalog_listing(catalog)
            prompt = FAST_QUERY_ANALYSIS_WITH_CATALOG.format(
                user_input=query, document_listing=listing,
            )
        else:
            prompt = FAST_QUERY_ANALYSIS.format(user_input=query)

        # Append tree structure hints to the prompt when available
        if tree_hints:
            prompt = prompt + tree_hints

        # Step 1 LLM call + compile hints + tree probe run in parallel
        # (GAP 3: early hints, GAP 1: proactive tree navigation)
        _step1_llm_task = self.llm.achat(
            messages=[{"role": "user", "content": prompt}],
            stream=False,
        )
        _compile_hints_task = self._probe_compile_hints([query], scope=_scope)
        _tree_probe_task = self._probe_tree_for_fast(query, artifacts)

        _parallel_results = await asyncio.gather(
            _step1_llm_task, _compile_hints_task, _tree_probe_task,
            return_exceptions=True,
        )
        resp = _parallel_results[0]
        _early_compile_hints = _parallel_results[1]
        _tree_probed_files = _parallel_results[2]

        if isinstance(resp, Exception):
            await self._logger.warning(f"[FAST:Step1] LLM call failed: {resp}")
            return f"Search analysis failed: {resp}", None, context
        if isinstance(_early_compile_hints, Exception):
            await self._logger.warning(f"[FAST:Step1] Compile hints pre-fetch failed: {_early_compile_hints}")
            _early_compile_hints = CompileHints([], [])
        if isinstance(_tree_probed_files, Exception):
            await self._logger.warning(f"[FAST:Step1] Tree probe failed: {_tree_probed_files}")
            _tree_probed_files = []
        _tree_probed_set: frozenset[str] = frozenset(_tree_probed_files)

        self.llm_usages.append(resp.usage)
        if resp.usage and isinstance(resp.usage, dict):
            context.add_llm_tokens(
                resp.usage.get("total_tokens", 0), usage=resp.usage,
            )

        analysis = self._parse_fast_json(resp.content)
        query_type = analysis.get("type", "search")
        file_hints = analysis.get("file_hints", [])

        # Extract catalog-routed files from the fused response
        if catalog:
            selected_indices = analysis.get("selected_docs", [])
            catalog_confidence = analysis.get("doc_confidence", "low")
            for idx in selected_indices:
                if isinstance(idx, int) and 0 <= idx < len(catalog):
                    fp = catalog[idx]["path"]
                    if Path(fp).exists():
                        catalog_routed_files.append(fp)
            if catalog_routed_files:
                await self._logger.info(
                    f"[FAST:Step1] Catalog routing ({catalog_confidence}): "
                    f"{[Path(p).name for p in catalog_routed_files]}"
                )

        if query_type == "chat":
            chat_reply = analysis.get("response", "")
            if chat_reply:
                await self._logger.info("[FAST:Step1] LLM classified as chat intent")
                return chat_reply, None, context
            return (await self._respond_chat(query, context))

        if query_type == "summary":
            await self._logger.info("[FAST:Step1] Summary intent detected — delegating to doc analysis")
            # When user names a specific file, resolve it and skip dir scan + rank
            summary_paths: Optional[List[str]] = None
            if file_hints:
                summary_paths = self._resolve_file_hints(paths, file_hints)
                if summary_paths:
                    await self._logger.info(
                        f"[FAST:Summary] Resolved file hint(s) → {[Path(p).name for p in summary_paths]}"
                    )
            if summary_paths:
                answer = await self._summarize_documents(
                    query, summary_paths,
                    top_k_files=len(summary_paths),
                    scan_result=None,
                )
                if answer:
                    return answer, self._make_answer_cluster(query, answer, "FS", file_paths=summary_paths), context
            # No hint or resolve failed: run dir scan (if enabled) then rank + summarize
            scan_result = await self._probe_dir_scan(paths, enable=enable_dir_scan,
                                                     max_files=300) if enable_dir_scan else None
            answer = await self._summarize_documents(
                query, paths,
                top_k_files=top_k_files,
                scan_result=scan_result,
            )
            if answer:
                return answer, self._make_answer_cluster(query, answer, "FS", file_paths=paths), context
            await self._logger.info("[FAST:Step1] Summary fallback — no documents, continuing search")

        primary = analysis.get("primary", [])[:2]
        fallback = analysis.get("fallback", [])[:3]
        primary_alt = analysis.get("primary_alt", [])[:2]
        fallback_alt = analysis.get("fallback_alt", [])[:3]

        if primary_alt:
            primary = primary + primary_alt
        if fallback_alt:
            fallback = fallback + fallback_alt

        # --- IDF weights from LLM ---
        keyword_idfs: Dict[str, float] = analysis.get("idf", {})
        if not keyword_idfs:
            all_kws = (primary or []) + (fallback or [])
            keyword_idfs = {kw: max(0.5, min(1.0, len(kw) / 5.0)) for kw in all_kws}

        if not primary and not fallback:
            await self._logger.warning("[FAST] No keywords extracted")
            msg = f"Could not extract search terms from query: '{query}'"
            return msg, None, context

        # ==============================================================
        # Step 1.5: Compile-aware enrichment (P2 + P4, zero LLM calls)
        # Catalog-routed files from the fused Step 1 are merged here.
        # ==============================================================
        all_kw_set = set(primary + fallback)

        # P2: inject soft-hit patterns as fallback keywords
        if soft_hit:
            for p in soft_hit.patterns:
                if p not in all_kw_set:
                    fallback.append(p)
                    all_kw_set.add(p)
                    keyword_idfs.setdefault(p, 0.6)

        # P4: compile hints — pre-fetched (query-level) + keyword-level supplement
        _kw_compile_hints = await self._probe_compile_hints(primary + fallback, scope=_scope)
        compile_hints = self._merge_compile_hints(_early_compile_hints, _kw_compile_hints)
        for kw in compile_hints.extra_keywords:
            if kw not in all_kw_set:
                fallback.append(kw)
                all_kw_set.add(kw)
                keyword_idfs.setdefault(kw, 0.5)

        compile_hint_files: List[str] = []
        # Catalog-routed files get highest priority
        seen_hint_paths: set = set()
        for fp in catalog_routed_files:
            if fp not in seen_hint_paths:
                seen_hint_paths.add(fp)
                compile_hint_files.append(fp)
        # Active tree probe files: second priority (GAP 1)
        for fp in (_tree_probed_files or []):
            if fp not in seen_hint_paths:
                seen_hint_paths.add(fp)
                compile_hint_files.append(fp)
        # Summary index BM25 files: proactive zero-LLM discovery (GAP 2)
        _summary_hint_files = await self._probe_summary_index(query, artifacts, scope=_scope)
        for fp in _summary_hint_files:
            if fp not in seen_hint_paths:
                seen_hint_paths.add(fp)
                compile_hint_files.append(fp)
        if soft_hit:
            for fp in soft_hit.file_paths:
                if fp not in seen_hint_paths:
                    seen_hint_paths.add(fp)
                    compile_hint_files.append(fp)
        for fp in compile_hints.file_paths:
            if fp not in seen_hint_paths:
                seen_hint_paths.add(fp)
                compile_hint_files.append(fp)

        if compile_hint_files:
            await self._logger.info(
                f"[FAST:Step1.5] Compile hints: {len(compile_hint_files)} files "
                f"(catalog={len(catalog_routed_files)}, "
                f"tree={len(_tree_probed_files) if _tree_probed_files else 0}, "
                f"summary={len(_summary_hint_files)}, "
                f"soft={len(soft_hit.file_paths) if soft_hit else 0}), "
                f"{len(compile_hints.extra_keywords)} extra keywords"
            )

        await self._logger.info(
            f"[FAST:Step1] Primary: {primary}, Fallback: {fallback}"
        )

        # ==============================================================
        # Step 2: rga cascade — primary first, fallback only if needed
        # When catalog routing has high confidence, catalog-routed files
        # are used directly (skipping rga) to avoid noise from unrelated
        # files.  Otherwise rga runs first and catalog acts as fallback.
        # ==============================================================
        context.add_search(query)
        include_patterns = list(include or [])
        for hint in file_hints:
            if "*" in hint or "." in hint:
                include_patterns.append(hint)

        rga_kwargs = dict(
            paths=paths, max_depth=max_depth,
            include=include_patterns or None, exclude=exclude,
        )

        best_files: Optional[List[Dict[str, Any]]] = None
        used_level = "primary"
        evidence = ""
        file_path: Optional[str] = None  # set when best_files found

        # --- Pure tree search mode: skip rga, use tree probe results directly ---
        if _PURE_TREE_SEARCH:
            if _tree_probed_files:
                used_level = "pure_tree"
                best_files = [
                    {"path": p, "matches": [], "total_matches": 0, "weighted_score": 0.0}
                    for p in _tree_probed_files[:top_k_files]
                ]
                _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D7] _tree_probed_files={_tree_probed_files}")
                _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D8] best_files={[bf['path'] for bf in best_files]}")
                await self._logger.info(
                    f"[FAST:PureTree] Using {len(best_files)} tree-probed files: "
                    f"{[Path(p).name for p in _tree_probed_files[:top_k_files]]}"
                )
            elif compile_hint_files:
                # Tree probe returned nothing but compile hints have tree files
                used_level = "pure_tree_hint"
                best_files = [
                    {"path": p, "matches": [], "total_matches": 0, "weighted_score": 0.0}
                    for p in compile_hint_files[:top_k_files]
                ]
                await self._logger.info(
                    f"[FAST:PureTree] No tree probes, falling back to "
                    f"{len(best_files)} compile-hint files"
                )
            else:
                # Graceful degradation: fall back to keyword search when no tree is available
                await self._logger.info(
                    "[FAST:PureTree] No tree probes available, falling back to keyword search"
                )
                best_files = await self._fast_find_best_file(
                    primary, top_k=top_k_files, keyword_idfs=keyword_idfs,
                    query=query, artifacts=artifacts, **rga_kwargs,
                )
                if not best_files and fallback:
                    best_files = await self._fast_find_best_file(
                        fallback, top_k=top_k_files, keyword_idfs=keyword_idfs,
                        query=query, artifacts=artifacts, **rga_kwargs,
                    )
                if not best_files:
                    return _NO_RESULTS_MESSAGE, None, context
        else:
            # --- Original rga-based retrieval logic ---
            # High-confidence catalog routing: skip rga, use catalog directly
            if catalog_routed_files and catalog_confidence == "high":
                used_level = "catalog_route"
                await self._logger.info(
                    f"[FAST:Step2] High-confidence catalog routing → "
                    f"{[Path(p).name for p in catalog_routed_files[:top_k_files]]}"
                )
                best_files = [
                    {"path": p, "matches": [], "total_matches": 0, "weighted_score": 0.0}
                    for p in catalog_routed_files[:top_k_files]
                ]

            # Narrow-scope RGA: search within tree-probed files first
            if not best_files and _tree_probed_set and primary:
                best_files = await self._fast_find_best_file(
                    primary, paths=list(_tree_probed_set),
                    top_k=top_k_files, keyword_idfs=keyword_idfs,
                    query=query, artifacts=artifacts,
                )
                if best_files:
                    used_level = "tree_rga"
                    await self._logger.info(
                        f"[FAST:Step2] Narrow-scope tree+rga hit → "
                        f"{[Path(f['path']).name for f in best_files]}"
                    )

            # Full-scope RGA with tree probe boost
            if not best_files and primary:
                best_files = await self._fast_find_best_file(
                    primary, top_k=top_k_files, keyword_idfs=keyword_idfs,
                    query=query, artifacts=artifacts,
                    tree_probed_paths=_tree_probed_set or None,
                    **rga_kwargs,
                )

            if not best_files and fallback:
                used_level = "fallback"
                await self._logger.info(
                    "[FAST:Step2] Primary miss, trying fine-grained fallback"
                )
                best_files = await self._fast_find_best_file(
                    fallback, top_k=top_k_files, keyword_idfs=keyword_idfs,
                    query=query, artifacts=artifacts,
                    tree_probed_paths=_tree_probed_set or None,
                    **rga_kwargs,
                )

            # --- Fallback: compile-hint files when rga misses (catalog + P2 + P4) ---
            if not best_files and compile_hint_files:
                used_level = "compile_hint"
                await self._logger.info(
                    f"[FAST:Step2] rga miss — using {len(compile_hint_files)} compile-hint files"
                )
                best_files = [
                    {"path": p, "matches": [], "total_matches": 0, "weighted_score": 0.0}
                    for p in compile_hint_files[:top_k_files]
                ]

            # --- Fallback: use dir_scan only when rga misses and dir scan is enabled ---
            if not best_files and enable_dir_scan:
                scan_result = await self._probe_dir_scan(paths, enable=True, max_files=300)
                if scan_result is not None:
                    await self._logger.info("[FAST:Step2] rga miss — falling back to dir_scan ranking")
                    ranked_paths = await self._rank_dir_scan_candidates(
                        query, scan_result, top_k=10, include_medium=True,
                    )
                    if ranked_paths:
                        used_level = "dir_scan"
                        best_files = [{"path": p, "matches": [], "total_matches": 0, "weighted_score": 0.0} for p in ranked_paths[:top_k_files]]

        if not best_files:
            if llm_fallback:
                await self._logger.info(
                    "[FAST:Step2] No files found, llm_fallback=True \u2192 skip to LLM summary"
                )
                evidence = self._LLM_FALLBACK_EVIDENCE
            else:
                await self._logger.warning(
                    f"[FAST:Step2] No matching files found in paths: {paths}. "
                )
                return _NO_RESULTS_MESSAGE, None, context

        if best_files:
            file_path = best_files[0]["path"]
            wiki_info = ""
            if best_files[0].get("wiki_relevance") is not None:
                wiki_info = f", wiki={best_files[0]['wiki_relevance']:.1f}"
            await self._logger.info(
                f"[FAST:Step2] Best file ({used_level}): {Path(file_path).name} "
                f"({best_files[0].get('total_matches', 0)} hits, "
                f"score={best_files[0].get('weighted_score', 0):.2f}{wiki_info})"
            )

            # ==============================================================
            # Step 2.5 + Step 3: Tree navigation (1 LLM call) runs in
            # parallel with rga evidence sampling (0 LLM).  The merged
            # result is higher quality than either alone.
            # Tree-guided sampling is integrated into _rga_evidence() for
            # secondary files; the primary file gets a dedicated parallel
            # tree_task to avoid blocking rga.
            # ==============================================================

            # Track files already receiving parallel tree navigation to
            # avoid duplicate LLM calls inside _rga_evidence().
            tree_nav_done: Set[str] = set()
            tree_nav_target = best_files[0]["path"]

            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D9] tree_nav_target={tree_nav_target}")
            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D10] tree_nav_match={tree_nav_target in (artifacts.tree_available_paths if artifacts else set())}")
            if artifacts and tree_nav_target not in artifacts.tree_available_paths:
                _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D11] MISMATCH! tree_available_paths={artifacts.tree_available_paths}")

            if artifacts and tree_nav_target in artifacts.tree_available_paths:
                tree_task = self._navigate_tree_for_evidence(
                    tree_nav_target, query,
                    max_results=self._TREE_NAV_MAX_RESULTS,
                    match_objects=best_files[0].get("matches"),
                )
                tree_nav_done.add(tree_nav_target)
            else:
                tree_task = self._async_noop(None)

            async def _rga_evidence() -> str:
                """Collect evidence from best_files: tree-guided when available, rga fallback."""
                parts: List[str] = []
                chars = 0
                for bf in best_files:
                    if chars >= self._FAST_MAX_EVIDENCE_CHARS:
                        break
                    fp = require_source(bf["path"])
                    fn = Path(fp).name
                    ext = Path(fp).suffix.lower()
                    ev = None

                    _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D12] _rga_evidence: fp={fp}")

                    # 0. Excel digest priority (pre-compiled evidence)
                    if artifacts and artifacts.manifest_map:
                        manifest_entry = artifacts.manifest_map.get(fp)
                        if manifest_entry and getattr(manifest_entry, 'has_xlsx_digest', False):
                            digest_path = (
                                self.work_path / ".cache" / "compile" / "xlsx_digests"
                                / f"{manifest_entry.file_hash}.txt"
                            )
                            if digest_path.exists():
                                try:
                                    digest_content = digest_path.read_text(encoding="utf-8")
                                    if digest_content.strip():
                                        ev = f"[{fn} - Pre-compiled Evidence]\n{digest_content}"
                                except Exception:
                                    pass

                    # 0.5 Table digest priority (pre-compiled PDF table evidence)
                    _all_tables = None
                    if ev is None and artifacts:
                        # Primary: manifest-based lookup
                        if artifacts.manifest_map:
                            _me = artifacts.manifest_map.get(fp)
                            if _me and getattr(_me, 'has_table_digest', False):
                                _all_tables = self._load_table_digest(
                                    self.work_path, _me.file_hash,
                                )

                        # Fallback: direct hash-based lookup when manifest misses
                        if not _all_tables:
                            try:
                                from sirchmunk.utils.file_utils import get_fast_hash
                                _file_hash = get_fast_hash(fp)
                                if _file_hash:
                                    _all_tables = self._load_table_digest(
                                        self.work_path, _file_hash,
                                    )
                            except Exception:
                                pass

                        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D13] table_digest: manifest_lookup={'found' if artifacts.manifest_map and artifacts.manifest_map.get(fp) else 'miss'}, has_table_digest={getattr(artifacts.manifest_map.get(fp), 'has_table_digest', False) if artifacts.manifest_map else 'N/A'}, hash_fallback={'tried' if not _all_tables else 'skipped'}, tables_count={len(_all_tables) if _all_tables else 0}")

                        if _all_tables:
                            _td_budget = (
                                self._TABLE_EVIDENCE_NAV_OVERLAP_CHARS
                                if fp in tree_nav_done
                                else self._TABLE_EVIDENCE_DEFAULT_CHARS
                            )
                            _table_ev = self._format_table_evidence(
                                _all_tables,
                                max_chars=_td_budget,
                                query=query,
                            )
                            if _table_ev:
                                ev = f"[{fn} - Table Evidence]\n{_table_ev}"

                    # 1. Tree-guided sampling for tree-indexed files
                    # (skipped when a parallel tree_task already covers this file)
                    _tree_cond = artifacts and fp in artifacts.tree_available_paths and fp not in tree_nav_done
                    _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D14] tree_sample: cond={_tree_cond}, in_tree_paths={fp in (artifacts.tree_available_paths if artifacts else set())}, in_nav_done={fp in tree_nav_done}")
                    if (
                        artifacts
                        and fp in artifacts.tree_available_paths
                        and fp not in tree_nav_done
                    ):
                        try:
                            tree_ev_inner = await self._tree_guided_sample(
                                fp, query,
                                match_objects=bf.get("matches", []),
                                max_chars=self._FAST_MAX_EVIDENCE_CHARS - chars,
                                artifacts=artifacts,
                            )
                            if tree_ev_inner:
                                if ev:
                                    ev = ev + "\n\n" + tree_ev_inner
                                else:
                                    ev = tree_ev_inner
                                await self._logger.info(
                                    f"[FAST:Step3] Tree-guided sample for {fn} "
                                    f"({len(tree_ev_inner)} chars)"
                                )
                        except Exception:
                            pass

                    # 2. Small file: read entirely (only if tree didn't provide evidence)
                    if ev is None and ext in self._FAST_TEXT_EXTENSIONS:
                        try:
                            require_source(fp)
                            sz = Path(fp).stat().st_size
                            if sz < self._FAST_SMALL_FILE_THRESHOLD:
                                full = read_source_text(fp, errors="replace")
                                if len(full) < self._FAST_SMALL_FILE_THRESHOLD:
                                    ev = f"[{fn}]\n{full}"
                        except Exception:
                            pass

                    # 3. Fallback: rga sampling (existing logic)
                    if ev is None:
                        ev = await self._fast_sample_evidence(fp, bf.get("matches", []))

                    if ev:
                        remaining = self._FAST_MAX_EVIDENCE_CHARS - chars
                        parts.append(ev[:remaining])
                        chars += len(parts[-1])
                        context.mark_file_read(fp)

                    _ev_source = "none"
                    if ev:
                        if "Table Evidence" in ev:
                            _ev_source = "table_digest"
                        elif "Pre-compiled" in ev:
                            _ev_source = "excel_digest"
                        elif "TreeSample" in str(ev)[:50] or "TreeNav" in str(ev)[:50]:
                            _ev_source = "tree"
                        else:
                            _ev_source = "rga_or_other"
                    _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D15] ev_source={_ev_source}, ev_len={len(ev) if ev else 0}")
                return "\n\n---\n\n".join(parts)

            # Launch tree navigation alongside rga evidence collection.
            rga_ev, tree_ev = await asyncio.gather(_rga_evidence(), tree_task)

            # Merge: tree evidence first (highest quality), then rga
            if tree_ev and rga_ev:
                rga_ev = self._deduplicate_table_sections(tree_ev, rga_ev)
            evidence_parts_final: List[str] = []
            if tree_ev:
                evidence_parts_final.append(tree_ev)
            if rga_ev:
                evidence_parts_final.append(rga_ev)
            evidence = "\n\n---\n\n".join(evidence_parts_final)

            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D16] tree_ev: {'yes' if tree_ev else 'no'}, len={len(tree_ev) if tree_ev else 0}")
            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D17] rga_ev: {'yes' if rga_ev else 'no'}, len={len(rga_ev) if rga_ev else 0}")
            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D18] final_evidence_len={len(evidence)}")

            if not evidence or len(evidence.strip()) < 20:
                if llm_fallback:
                    await self._logger.info(
                        "[FAST:Step3] No usable evidence, llm_fallback=True → LLM summary"
                    )
                    evidence = self._LLM_FALLBACK_EVIDENCE
                else:
                    await self._logger.warning("[FAST:Step3] No usable evidence extracted")
                    return _NO_RESULTS_MESSAGE, None, context

            tree_available = file_path in artifacts.tree_available_paths if artifacts else False
            await self._logger.info(
                f"[FAST:Step3] Evidence: {len(evidence)} chars "
                f"(tree={'yes' if tree_ev else 'no'}, rga={'yes' if rga_ev else 'no'}, "
                f"tree_indexed={'yes' if tree_available else 'no'})"
            )

        keywords_used = primary if used_level == "primary" else fallback

        # ==============================================================
        # Step 4: LLM answer from focused evidence (single call)
        # Wiki-enhanced: inject document context when catalog available.
        # ==============================================================
        doc_context = self._build_answer_context(file_path, artifacts) if best_files else None
        if doc_context:
            from sirchmunk.llm.prompts import ROI_RESULT_SUMMARY_WITH_CONTEXT
            answer_prompt = ROI_RESULT_SUMMARY_WITH_CONTEXT.format(
                user_input=query,
                text_content=evidence,
                document_context=doc_context,
            )
            await self._logger.info(
                "[FAST:Step4] Wiki-enhanced answer generation with catalog context"
            )
        else:
            answer_prompt = ROI_RESULT_SUMMARY.format(
                user_input=query,
                text_content=evidence,
            )
        answer_resp = await self.llm.achat(
            messages=[{"role": "user", "content": answer_prompt}],
            stream=True,
        )
        self.llm_usages.append(answer_resp.usage)
        if answer_resp.usage and isinstance(answer_resp.usage, dict):
            context.add_llm_tokens(
                answer_resp.usage.get("total_tokens", 0), usage=answer_resp.usage,
            )

        answer, should_save, should_answer = self._parse_summary_response(
            answer_resp.content or ""
        )

        # --- Multi-factor evidence acceptance (P2+P3+P4) ---
        accepted, accept_reason = self._evaluate_evidence_acceptance(
            query, evidence, should_answer,
        )
        await self._logger.info(
            f"[FAST:Step4] Evidence acceptance: {accepted} ({accept_reason})"
        )

        # ==============================================================
        # Step 5: Self-correction retry (conditional, ≤1 extra LLM call)
        # When the answer gate rejects the first attempt, try alternative
        # evidence sources before giving up.
        # ==============================================================
        if not accepted:
            retry_evidence = await self._fast_self_correct(
                query, best_files, catalog_routed_files, context,
            )
            if retry_evidence:
                await self._logger.info(
                    f"[FAST:Step5] Retrying with {len(retry_evidence)} chars of alternative evidence"
                )
                retry_prompt = ROI_RESULT_SUMMARY.format(
                    user_input=query, text_content=retry_evidence,
                )
                retry_resp = await self.llm.achat(
                    messages=[{"role": "user", "content": retry_prompt}],
                    stream=True,
                )
                self.llm_usages.append(retry_resp.usage)
                if retry_resp.usage and isinstance(retry_resp.usage, dict):
                    context.add_llm_tokens(
                        retry_resp.usage.get("total_tokens", 0), usage=retry_resp.usage,
                    )
                answer, should_save, retry_should_answer = self._parse_summary_response(
                    retry_resp.content or ""
                )
                retry_accepted, retry_reason = self._evaluate_evidence_acceptance(
                    query, retry_evidence, retry_should_answer,
                )
                await self._logger.info(
                    f"[FAST:Step5] Retry evidence acceptance: {retry_accepted} ({retry_reason})"
                )
                if retry_accepted:
                    accepted = True

        if not accepted:
            if llm_fallback:
                await self._logger.info(
                    "[FAST:Step5] Retry also rejected, llm_fallback=True → LLM fallback"
                )
                answer, should_save = await self._summarise_fast_fallback(query, context)
            else:
                await self._logger.warning(
                    "[FAST:Step5] Evidence rejected after retry, llm_fallback=False "
                    "→ returning no results"
                )
                return _NO_RESULTS_MESSAGE, None, context

        if not should_save:
            await self._logger.info("[FAST] Quality gate: low-quality answer, skipping cluster save")
            await self._logger.success("[FAST] Search complete (no persist)")
            return answer, None, context

        cluster = self._build_fast_cluster(
            query, answer, file_path or "", evidence, keywords_used,
        )
        self._add_query_to_cluster(cluster, query)
        try:
            await self._save_cluster_with_embedding(cluster)
        except Exception as exc:
            _loguru_logger.warning(
                f"[FAST] Failed to save cluster with embedding: {exc}"
            )

        await self._logger.success("[FAST] Search complete")
        return answer, cluster, context

    # ---- FAST helpers ----

    @staticmethod
    def _count_keyword_tf_per_file(raw_results: List[Dict[str, Any]]) -> Dict[str, int]:
        """Count matches per file from rga JSON output."""
        counts: Dict[str, int] = {}
        current_path: Optional[str] = None
        for item in raw_results:
            item_type = item.get("type")
            if item_type == "begin":
                current_path = item.get("data", {}).get("path", {}).get("text")
            elif item_type == "match" and current_path is not None:
                counts[current_path] = counts.get(current_path, 0) + 1
            elif item_type == "end":
                current_path = None
        return counts

    @staticmethod
    def _dedup_merged_files(
        merged: List[Dict[str, Any]],
        per_file_kw_tf: Dict[str, Dict[str, int]],
        match_limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Deduplicate merged file entries by path, combining matches from
        multiple keyword searches into a single entry per file.

        When the same file appears in multiple rga begin/end groups (one per
        keyword search), this merges them so downstream scoring and evidence
        extraction operate on a single, complete representation.

        Args:
            merged: File entries from GrepRetriever.merge_results(), may
                contain duplicates.
            per_file_kw_tf: Pre-computed per-file keyword TF counts (not
                modified, used only for reference).
            match_limit: Maximum matches to keep per file after merging.

        Returns:
            Deduplicated list with one entry per unique file path.
        """
        if not merged:
            return merged

        seen: Dict[str, int] = {}  # path -> index in deduped
        deduped: List[Dict[str, Any]] = []

        for entry in merged:
            fpath = entry["path"]
            if fpath in seen:
                # Merge into existing entry
                idx = seen[fpath]
                existing = deduped[idx]
                existing["matches"].extend(entry.get("matches", []))
                existing["lines"].extend(entry.get("lines", []))
                existing["total_matches"] += entry.get("total_matches", 0)
            else:
                # New file — clone to avoid mutating original
                seen[fpath] = len(deduped)
                deduped.append({
                    "path": fpath,
                    "matches": list(entry.get("matches", [])),
                    "lines": list(entry.get("lines", [])),
                    "total_matches": entry.get("total_matches", 0),
                    "total_score": entry.get("total_score", 0.0),
                })

        # Trim matches to limit per file
        for entry in deduped:
            if len(entry["matches"]) > match_limit:
                # Sort by score descending, keep top
                entry["matches"].sort(
                    key=lambda x: x.get("score", 0.0), reverse=True
                )
                entry["matches"] = entry["matches"][:match_limit]

        return deduped

    @staticmethod
    def _prune_by_score(
        candidates: List[Dict[str, Any]],
        top_k: int = 3,
        relative_ratio: float = 0.30,
        gap_ratio: float = 0.50,
        min_count: int = 1,
    ) -> List[Dict[str, Any]]:
        """Dynamically prune ranked file candidates by score distribution.

        Applies a three-stage filter to remove clearly irrelevant files:

        1. **Relative threshold**: Discard files scoring below
           ``max_score * relative_ratio`` (default 30%).
        2. **Gap detection**: Scan adjacently ranked files; when the score
           drop from one to the next exceeds ``prev_score * gap_ratio``
           (default 50%), truncate the list at that point.
        3. **Minimum guarantee**: Ensure at least ``min_count`` files
           survive (default 1).

        Finally the result is capped at ``top_k``.

        Args:
            candidates: File dicts sorted by ``weighted_score`` descending.
            top_k: Maximum number of files to return.
            relative_ratio: Fraction of the top score used as a floor.
            gap_ratio: Maximum tolerated relative drop between adjacent
                candidates.
            min_count: Minimum number of candidates to keep regardless of
                score.

        Returns:
            Pruned list of candidates (length in [min_count, top_k]).
        """
        if not candidates:
            return []

        max_score = candidates[0].get("weighted_score", 0.0)

        # Step 1: Relative threshold filter
        threshold = max_score * relative_ratio
        filtered = [f for f in candidates if f.get("weighted_score", 0.0) >= threshold]
        if not filtered:
            filtered = candidates[:min_count]

        # Step 2: Gap detection truncation
        result = [filtered[0]]
        for i in range(1, len(filtered)):
            prev_score = filtered[i - 1].get("weighted_score", 0.0)
            curr_score = filtered[i].get("weighted_score", 0.0)
            if prev_score > 0 and (prev_score - curr_score) > prev_score * gap_ratio:
                break
            result.append(filtered[i])

        # Step 3: Minimum guarantee
        if len(result) < min_count and len(filtered) >= min_count:
            result = filtered[:min_count]

        # Cap at top_k
        return result[:top_k]

    @staticmethod
    def _compute_wiki_relevance(
        file_path: str,
        query: str,
        keywords: List[str],
        catalog_map: Dict[str, Dict[str, str]],
        tree_available_paths: Set[str],
    ) -> float:
        """Compute wiki-based relevance score for a candidate file (0-10 scale).

        Uses three sub-scores derived from compile artifacts:

        1. **Catalog summary overlap** (0-``_WIKI_CATALOG_KEYWORD_OVERLAP_MAX``):
           proportion of query keywords that appear in the catalog entry's
           summary.  When *keywords* is empty, falls back to whole-query
           substring matching against the summary to avoid returning 0 for
           valid queries.
        2. **Tree availability bonus** (0-``_WIKI_TREE_AVAILABILITY_BONUS``):
           a file with a compiled tree index likely has rich structure.
        3. **Catalog presence bonus** (0-``_WIKI_CATALOG_PRESENCE_FULL``):
           files important enough to be in the catalog get a baseline boost.

        All scoring is pure text matching — no LLM, no embedding.

        Args:
            file_path: Absolute path of the candidate file.
            query: Original user query.
            keywords: Extracted search keywords from FAST Step 1.
            catalog_map: ``{path: catalog_entry}`` from CompileArtifacts.
            tree_available_paths: Set of file paths with cached tree indices.

        Returns:
            Float in [0, 10] representing wiki-derived relevance.
        """
        cls = AgenticSearch  # access class constants from static method
        score = 0.0

        entry = catalog_map.get(file_path)

        # Sub-score 1: Catalog summary keyword overlap
        if entry:
            summary_lower = (entry.get("summary", "") + " " + entry.get("name", "")).lower()
            query_lower = query.lower()
            matches = 0
            total = 0
            summary_tokens = cls._tokenize_for_matching(summary_lower)
            for kw in keywords:
                if kw:
                    total += 1
                    kw_low = kw.lower()
                    if kw_low in summary_tokens:
                        matches += 1          # Full token match
                    elif kw_low in summary_lower:
                        matches += 0.5        # Substring-only match (lower confidence)
            # Also check whole query as a substring
            if len(query_lower) >= 2 and query_lower in summary_lower:
                matches += 1
                total += 1
            # When keywords list is empty but query is non-empty, fall back to
            # character-level overlap so the sub-score is not silently 0.
            if total == 0 and query_lower:
                # Simple overlap: count how many query chars appear in summary
                overlap = sum(1 for ch in query_lower if ch in summary_lower)
                ratio = overlap / max(len(query_lower), 1)
                score += ratio * cls._WIKI_CATALOG_KEYWORD_OVERLAP_MAX
            elif total > 0:
                score += (matches / total) * cls._WIKI_CATALOG_KEYWORD_OVERLAP_MAX

        # Sub-score 2: Tree availability bonus
        if file_path in tree_available_paths:
            score += cls._WIKI_TREE_AVAILABILITY_BONUS

        # Sub-score 3: Catalog presence bonus
        if entry:
            summary_len = len(entry.get("summary", ""))
            if summary_len > 100:
                score += cls._WIKI_CATALOG_PRESENCE_FULL
            elif summary_len > 30:
                score += cls._WIKI_CATALOG_PRESENCE_MEDIUM
            elif summary_len > 0:
                score += cls._WIKI_CATALOG_PRESENCE_MINIMAL

        return min(score, cls._WIKI_MAX_SCORE)

    async def _fast_find_best_file(
        self,
        keywords: List[str],
        paths: List[str],
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        top_k: int = 1,
        keyword_idfs: Optional[Dict[str, float]] = None,
        query: str = "",
        artifacts: Optional["CompileArtifacts"] = None,
        tree_probed_paths: Optional[Set[str]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Search per keyword via rga and return the top-k best-matching files
        ranked by IDF-weighted log-TF scoring, optionally enhanced with
        wiki-derived relevance from compile artifacts.

        When *tree_probed_paths* is provided, files that were selected by
        LLM-driven tree probing receive a ranking boost, ensuring the tree
        probe's high-quality signal influences the final file ordering.

        Args:
            keywords: Search keywords from FAST Step 1.
            paths: Search paths.
            max_depth: Maximum directory depth for rga.
            include: Glob patterns to include.
            exclude: Glob patterns to exclude.
            top_k: Number of top files to return.
            keyword_idfs: Pre-computed IDF values for keywords.
            query: Original user query (used for wiki relevance scoring).
            artifacts: Compile artifacts for adaptive wiki-enhanced ranking.
            tree_probed_paths: File paths selected by tree probing (receive boost).

        Returns:
            List of merged file dicts (path, matches, lines, total_matches, weighted_score) or None.
        """
        all_raw: List[Dict[str, Any]] = []
        per_file_kw_tf: Dict[str, Dict[str, int]] = {}  # {file_path: {keyword: count}}

        for kw in keywords:
            try:
                results = await self.grep_retriever.retrieve(
                    terms=kw, path=paths, literal=True, regex=False,
                    max_depth=max_depth, include=include, exclude=exclude,
                    timeout=GREP_TIMEOUT,
                )
                if results:
                    all_raw.extend(results)
                    # Track per-file TF for this keyword
                    kw_counts = self._count_keyword_tf_per_file(results)
                    for fpath, count in kw_counts.items():
                        per_file_kw_tf.setdefault(fpath, {})[kw] = count
            except Exception as exc:
                await self._logger.warning(
                    f"[FAST] rga literal search failed for '{kw}': {exc}"
                )

        # Fallback: escaped-regex OR (handles adapters that only work in regex mode)
        if not all_raw and keywords:
            try:
                escaped = [re.escape(kw) for kw in keywords]
                pattern = "|".join(escaped)
                results = await self.grep_retriever.retrieve(
                    terms=pattern, path=paths, literal=False, regex=True,
                    max_depth=max_depth, include=include, exclude=exclude,
                    timeout=GREP_TIMEOUT,
                )
                if results:
                    all_raw.extend(results)
                    # For regex OR fallback, attribute matches to individual keywords
                    # by checking which keywords appear in each match line
                    # (simplified: count total matches per file, distribute proportionally)
                    regex_counts = self._count_keyword_tf_per_file(results)
                    for fpath, count in regex_counts.items():
                        # Attribute to all keywords equally (approximation for OR regex)
                        per_kw_share = max(1, count // len(keywords)) if keywords else count
                        for kw in keywords:
                            existing = per_file_kw_tf.get(fpath, {}).get(kw, 0)
                            if existing == 0:  # Only fill if not already set by literal search
                                per_file_kw_tf.setdefault(fpath, {})[kw] = per_kw_share
            except Exception as exc:
                await self._logger.warning(
                    f"[FAST] rga regex search failed: {exc}"
                )

        # Fallback: filename search
        if not all_raw:
            try:
                fn_results = await self.grep_retriever.retrieve_by_filename(
                    patterns=[f".*{re.escape(kw)}.*" for kw in keywords],
                    path=paths, case_sensitive=False, max_depth=max_depth,
                    timeout=GREP_TIMEOUT,
                )
                if fn_results:
                    return [{"path": fn_results[0]["path"], "matches": [], "lines": [], "total_matches": 0, "weighted_score": 0.0}]
            except Exception as exc:
                await self._logger.warning(
                    f"[FAST] filename search failed: {exc}"
                )

        # Layer 4: Embedding + BM25 hybrid fallback
        # Triggered ONLY when layers 1-3 all return empty results
        if (not all_raw
                and self._ENABLE_EMBEDDING_FALLBACK
                and artifacts is not None
                and artifacts.summary_index is not None):
            try:
                query_emb = None
                query_tokens: List[str] = []

                # Compute query embedding (if embedding client available)
                if (self.embedding_client
                        and self.embedding_client.is_ready()
                        and artifacts.summary_index.has_embeddings):
                    query_emb = (await self.embedding_client.embed([query]))[0]

                # Tokenize query for BM25
                from sirchmunk.utils.tokenizer_util import TokenizerUtil
                _tokenizer = TokenizerUtil()
                query_tokens = _tokenizer.segment(query)

                if query_emb is not None or query_tokens:
                    results = artifacts.summary_index.search(
                        query_embedding=query_emb,
                        query_tokens=query_tokens,
                        top_k=top_k or 3,
                    )

                    for file_path, score in results:
                        if Path(file_path).exists():
                            all_raw.append({
                                "path": file_path,
                                "matches": [],
                                "weighted_score": score * self._WIKI_MAX_SCORE,
                            })

                    if all_raw:
                        await self._logger.info(
                            f"[FAST] Embedding+BM25 fallback found {len(all_raw)} candidates"
                        )
            except Exception as exc:
                await self._logger.warning(
                    f"[FAST] Embedding+BM25 fallback failed: {exc}"
                )

        if not all_raw:
            return None

        merged = GrepRetriever.merge_results(all_raw, limit=20)
        if not merged:
            return None

        # Deduplicate file entries from multi-keyword searches
        merged = self._dedup_merged_files(merged, per_file_kw_tf)

        # --- IDF × (1 + log TF) weighted scoring ---
        _idfs = keyword_idfs or {}
        for f in merged:
            fpath = f["path"]
            kw_tf = per_file_kw_tf.get(fpath, {})
            score = 0.0
            for kw in keywords:
                tf = kw_tf.get(kw, 0)
                if tf > 0:
                    idf = _idfs.get(kw, max(0.5, min(1.0, len(kw) / 5.0)))
                    score += idf * (1.0 + math.log(tf))
            f["weighted_score"] = score

        # --- Wiki-enhanced hybrid scoring (adaptive: only when artifacts exist) ---
        if artifacts and artifacts.catalog_map:
            # Normalize TF-IDF scores to [0, 10] to align with Wiki score range
            max_tf_idf = max((f["weighted_score"] for f in merged), default=1.0)
            if max_tf_idf <= 0:
                max_tf_idf = 1.0
            for f in merged:
                wiki_score = self._compute_wiki_relevance(
                    f["path"], query, keywords,
                    artifacts.catalog_map, artifacts.tree_available_paths,
                )
                f["wiki_relevance"] = wiki_score
                # Normalize TF-IDF to [0, 10] before blending
                tf_idf_norm = (f["weighted_score"] / max_tf_idf) * self._WIKI_MAX_SCORE
                f["weighted_score"] = (
                    self._WIKI_BLEND_ALPHA * tf_idf_norm
                    + (1 - self._WIKI_BLEND_ALPHA) * wiki_score
                )

        if tree_probed_paths:
            for f in merged:
                if f["path"] in tree_probed_paths:
                    f["weighted_score"] += self._TREE_PROBE_RANKING_BOOST

        merged.sort(key=lambda f: f["weighted_score"], reverse=True)
        pruned = self._prune_by_score(merged, top_k=top_k)

        return pruned if pruned else None

    @guard_source("file_path")
    async def _fast_sample_evidence(
        self,
        file_path: str,
        match_objects: List[Dict[str, Any]],
    ) -> str:
        """Build focused evidence from grep hits: context windows for text
        files, raw match snippets for binary formats.

        Args:
            file_path: Absolute path to the best file.
            match_objects: Match event dicts from ``merge_results``.

        Returns:
            Formatted evidence string.
        """
        fname = Path(file_path).name
        ext = Path(file_path).suffix.lower()

        # Extract match line numbers
        hit_lines: List[int] = []
        for m in match_objects:
            ln = m.get("data", {}).get("line_number")
            if isinstance(ln, int):
                hit_lines.append(ln)

        # Diagnostic logging when falling back to snippet mode
        if not hit_lines and match_objects:
            await self._logger.info(
                f"[FAST] No line_number in {len(match_objects)} match(es) for {fname}, "
                f"falling back to snippet mode"
            )

        # --- Text files: read context windows around hits ---
        if ext in self._FAST_TEXT_EXTENSIONS and hit_lines:
            # Expand context window for sparse hits
            window = self._FAST_CONTEXT_WINDOW
            if len(hit_lines) <= 2:
                window = max(window, 100)  # ±100 lines for 1-2 hits
            evidence = self._read_context_windows(
                file_path, hit_lines,
                window=window,
                max_chars=self._FAST_MAX_EVIDENCE_CHARS,
            )
            if evidence:
                full_evidence = f"[{fname}]\n{evidence}"
                if len(full_evidence) < 100:
                    await self._logger.info(
                        f"[FAST] Context window evidence too thin ({len(full_evidence)} chars) for {fname}, "
                        f"attempting file head extraction"
                    )
                    head_evidence = await self._fast_read_file_head(file_path)
                    if head_evidence and len(head_evidence) > len(full_evidence):
                        return head_evidence
                return full_evidence

        # --- Non-text files or no line numbers: use grep snippets ---
        snippets: List[str] = []
        total = 0
        for m in match_objects:
            line_text = m.get("data", {}).get("lines", {}).get("text", "").rstrip()
            if not line_text:
                continue
            snippets.append(line_text)
            total += len(line_text)
            if total >= self._FAST_MAX_EVIDENCE_CHARS:
                break

        if snippets:
            snippet_evidence = f"[{fname}]\n" + "\n".join(snippets)
            # If snippet evidence is too thin, try file head for richer context
            if len(snippet_evidence) < 100:
                await self._logger.info(
                    f"[FAST] Evidence too thin ({len(snippet_evidence)} chars) for {fname}, "
                    f"attempting file head extraction"
                )
                head_evidence = await self._fast_read_file_head(file_path)
                if head_evidence and len(head_evidence) > len(snippet_evidence):
                    return head_evidence
            return snippet_evidence

        # Last resort: try reading file head
        return await self._fast_read_file_head(file_path)

    @staticmethod
    @guard_source("file_path")
    def _read_context_windows(
        file_path: str,
        hit_lines: List[int],
        window: int = 30,
        max_chars: int = 15_000,
    ) -> Optional[str]:
        """Read context windows around *hit_lines* from a text file.

        Merges overlapping windows to avoid duplication.  Stops when
        *max_chars* is reached.
        """
        # Merge overlapping intervals
        intervals = sorted(set(
            (max(1, ln - window), ln + window) for ln in hit_lines
        ))
        merged: List[tuple] = [intervals[0]]
        for start, end in intervals[1:]:
            if start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        # Read file and extract windows
        try:
            with open_source(file_path, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.readlines()
        except Exception:
            return None

        parts: List[str] = []
        total = 0
        for start, end in merged:
            s = max(0, start - 1)  # 0-indexed
            e = min(len(all_lines), end)
            chunk = "".join(all_lines[s:e])
            if total + len(chunk) > max_chars:
                remaining = max_chars - total
                if remaining > 200:
                    chunk = chunk[:remaining] + "\n[...truncated...]"
                    parts.append(chunk)
                break
            parts.append(chunk)
            total += len(chunk)

        if not parts:
            return None

        # Join windows with separator when there are gaps
        return "\n[...]\n".join(parts)

    @classmethod
    @guard_source("file_path")
    async def _fast_read_file_head(
        cls, file_path: str, max_chars: int = 8_000,
    ) -> str:
        """Read the head of a file as last-resort evidence."""
        try:
            p = Path(file_path)
            if p.suffix.lower() in cls._FAST_TEXT_EXTENSIONS:
                text = read_source_text(p, encoding="utf-8", errors="replace")
            else:
                from sirchmunk.utils.file_utils import fast_extract
                result = await fast_extract(file_path)
                text = result.content if result and result.content else ""
            if text:
                return f"[{p.name}]\n{text[:max_chars]}"
        except Exception:
            pass
        return ""

    def _load_document_catalog(self) -> Optional[List[Dict[str, str]]]:
        """Load the compiled document catalog for fused query+route prompt.

        Returns None when compile has not been run or catalog is missing.
        """
        catalog_path = self.work_path / ".cache" / "compile" / "document_catalog.json"
        if not catalog_path.exists():
            return None
        try:
            entries = json.loads(catalog_path.read_text(encoding="utf-8"))
            if isinstance(entries, list) and entries:
                return [entry for entry in entries if cached_sources_allowed(entry)]
        except Exception:
            pass
        return None

    def _detect_compile_artifacts(
        self,
        search_paths: Optional[List[str]] = None,
    ) -> CompileArtifacts:
        """One-shot probe of all compile artifacts for adaptive FAST activation.

        Reads the document catalog and scans the tree cache directory to
        determine which compile products are available.  Called once at the
        start of ``_search_fast()``; the result is passed to downstream
        helpers so they can enable enhanced logic only when artifacts exist.

        When *search_paths* is provided, all returned artifacts are filtered
        to only include entries whose file paths fall within the search scope.
        This ensures downstream consumers (catalog routing, tree probing,
        summary index) never see documents outside the requested scope.

        Cost: one JSON read (catalog) + one directory listing (tree cache).
        Tree path results are cached in ``_tree_paths_cache`` so subsequent
        calls within the same instance avoid re-parsing every JSON file.
        Returns a ``CompileArtifacts`` with ``None``/empty fields when
        compile has not been run.
        """
        scope = _PathScope(search_paths)

        catalog = self._load_document_catalog()
        catalog_map: Dict[str, Dict[str, str]] = {}
        if catalog:
            for entry in catalog:
                p = entry.get("path", "")
                if p:
                    catalog_map[p] = entry

        # Load manifest for rich metadata (size, has_tree, cluster_ids)
        manifest_map: Dict[str, Any] = {}
        manifest_path = self.work_path / ".cache" / "compile" / "manifest.json"
        if manifest_path.exists():
            try:
                from sirchmunk.learnings.compiler import CompileManifest
                manifest = CompileManifest.from_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                manifest_map = manifest.files  # {file_path: FileManifestEntry}
            except Exception:
                pass

        indexer = self._get_tree_indexer()
        # Use cached tree paths when available to avoid re-parsing all JSONs
        tree_paths: Set[str] = getattr(self, "_tree_paths_cache", None) or set()
        if not tree_paths:
            # Prefer manifest-based detection (fast, O(1) per file)
            if manifest_map:
                tree_paths = {fp for fp, entry in manifest_map.items() if entry.has_tree}
            # Always try directory fallback if manifest-based detection found nothing
            if not tree_paths and indexer is not None:
                tree_cache = self.work_path / ".cache" / "compile" / "trees"
                if tree_cache.exists():
                    try:
                        from sirchmunk.learnings.tree_indexer import DocumentTree
                        for tf in sorted(tree_cache.glob("*.json"))[:self._TREE_CACHE_SCAN_LIMIT]:
                            try:
                                tree = DocumentTree.from_json(
                                    tf.read_text(encoding="utf-8")
                                )
                                if tree.file_path:
                                    tree_paths.add(tree.file_path)
                            except Exception:
                                pass
                    except Exception:
                        pass
            # Cache for future calls within this instance
            self._tree_paths_cache = tree_paths

        # Load summary index for embedding fallback (optional)
        summary_index = None
        summary_index_path = self.work_path / ".cache" / "compile" / "summary_index.json"
        if summary_index_path.exists():
            try:
                from sirchmunk.learnings.summary_index import CompileSummaryIndex
                summary_index = CompileSummaryIndex.load(summary_index_path)
            except Exception:
                pass

        # Load cross-document topic map derived from tree/TOC titles.
        topic_map = None
        topic_map_path = self.work_path / ".cache" / "compile" / "corpus_topic_map.json"
        if topic_map_path.exists():
            try:
                from sirchmunk.learnings.corpus_topic_map import CorpusTopicMap
                topic_map = CorpusTopicMap.load(topic_map_path)
            except Exception:
                pass

        # --- Apply search-path scope filtering ---
        if not scope.is_empty:
            if catalog:
                catalog = [e for e in catalog if scope.contains(e.get("path", ""))]
            catalog_map = {p: e for p, e in catalog_map.items() if scope.contains(p)}
            tree_paths = {p for p in tree_paths if scope.contains(p)}
            manifest_map = {p: e for p, e in manifest_map.items() if scope.contains(p)}

        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D1] manifest_map: {len(manifest_map)} entries, keys={list(manifest_map.keys())[:3]}")
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D2] tree_available_paths: {tree_paths}")
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D3] manifest_fallback_executed: {manifest_map and not tree_paths}")
        return CompileArtifacts(
            catalog=catalog,
            catalog_map=catalog_map,
            tree_indexer=indexer,
            tree_available_paths=tree_paths,
            manifest_map=manifest_map,
            summary_index=summary_index,
            topic_map=topic_map,
        )

    def _build_tree_root_hints(self, artifacts: CompileArtifacts) -> str:
        """Build tree root summary hints for FAST Step 1 query analysis.

        Loads root summaries from cached trees and formats them as context
        for the LLM to understand document-level structure.

        Args:
            artifacts: Compile artifact context with tree metadata.

        Returns:
            Formatted hint string, or empty string when no trees are available.
        """
        if not artifacts.tree_available_paths:
            return ""
        indexer = artifacts.tree_indexer
        if indexer is None:
            return ""
        hints: List[str] = []
        for i, fp in enumerate(sorted(artifacts.tree_available_paths)):
            if i >= self._TREE_ROOT_HINTS_MAX_FILES:
                break
            tree = indexer.load_tree(fp)
            if tree and tree.root and tree.root.summary:
                name = Path(fp).name
                hints.append(f"[{i}] {name}: {tree.root.summary[:self._TREE_ROOT_HINT_TRUNCATE]}")
        if not hints:
            return ""
        return "\nDocument structure hints:\n" + "\n".join(hints) + "\n"

    @staticmethod
    def _tokenize_for_matching(text: str) -> Set[str]:
        """Tokenize text into meaningful units for keyword matching.

        Splits on whitespace and CJK/Latin punctuation boundaries, then
        generates 2-3 char n-grams for CJK-heavy tokens to handle
        unsegmented Chinese text.  Returns a set of lowercased tokens.
        """
        import re
        tokens: Set[str] = set()
        raw = re.split(r'[\s,;.!?，；。！？：:、\u201c\u201d\u2018\u2019（）()\[\]{}<>《》\-/]+', text.lower())
        for t in raw:
            t = t.strip()
            if not t:
                continue
            tokens.add(t)
            if len(t) >= 2 and any('\u4e00' <= c <= '\u9fff' for c in t):
                for n in (2, 3):
                    for i in range(len(t) - n + 1):
                        tokens.add(t[i:i + n])
        return tokens

    @staticmethod
    def _extract_catalog_keywords(summary: str, max_kw: int = 3) -> List[str]:
        """Extract salient keywords from a catalog summary via simple heuristics.

        Uses word-length filtering, Chinese character detection, and CJK n-gram
        extraction to pick the most informative tokens.  For CJK-heavy text
        (which does not use whitespace word boundaries), consecutive CJK
        character runs are extracted as additional candidate tokens.

        No LLM or embedding involved.

        Args:
            summary: Document summary text from the compiled catalog.
            max_kw: Maximum number of keywords to return.

        Returns:
            List of up to *max_kw* keywords.
        """
        cls = AgenticSearch
        if max_kw <= 0:
            return []
        summary_text = str(summary or "").strip()
        if not summary_text:
            return []
        import re as _re

        # Split on whitespace and common punctuation (incl. CJK punctuation)
        tokens = _re.split(
            r'[\s,;\uff0c\uff1b\u3001\u3002\uff1a:!?\uff01\uff1f()\[\]{}\u201c\u201d\u2018\u2019\u0022\u0027/\\|`~@#$%^&*=+<>]+',
            summary_text,
        )

        # For CJK text, also extract consecutive CJK character runs (2-6 chars)
        # Preserve full phrases and shorter n-grams from unsegmented text.
        cjk_runs = _re.findall(r'[\u4e00-\u9fff\u3400-\u4dbf]{2,}', summary_text)
        # Generate sub-phrases from long CJK runs (bigrams/trigrams/4-grams)
        cjk_ngrams: List[str] = []
        max_ngram_per_run = 40
        for run in cjk_runs:
            cjk_ngrams.append(run)
            if len(run) > 4:
                # Extract 2-4 char sub-phrases from each run
                added = 0
                for n in (4, 3, 2):
                    for i in range(len(run) - n + 1):
                        cjk_ngrams.append(run[i:i + n])
                        added += 1
                        if added >= max_ngram_per_run:
                            break
                    if added >= max_ngram_per_run:
                        break

        tokens = tokens + cjk_ngrams

        # Filter: keep tokens with appropriate length and not purely numeric
        candidates = [
            t for t in tokens
            if t
            and len(t) >= cls._CATALOG_KEYWORD_MIN_LEN
            and not t.isdigit()
            and len(t) <= cls._CATALOG_KEYWORD_MAX_LEN
            and not _re.fullmatch(r"[_\-.]+", t)
        ]
        # Prefer longer tokens (more specific)
        candidates.sort(key=len, reverse=True)
        # Deduplicate case-insensitively
        seen: Set[str] = set()
        chosen_norms: List[str] = []
        result: List[str] = []
        for c in candidates:
            lower = c.lower()
            if lower not in seen:
                # Avoid noisy micro-fragments when a longer token already exists.
                if len(lower) <= 4 and any(lower in kept for kept in chosen_norms):
                    continue
                seen.add(lower)
                chosen_norms.append(lower)
                result.append(c)
            if len(result) >= max_kw:
                break
        return result

    def _build_enriched_catalog_listing(
        self,
        catalog: List[Dict[str, str]],
        max_entries: Optional[int] = None,
    ) -> str:
        """Build an enriched catalog listing with keywords for FAST Step 1.

        Compared to the plain ``[i] name: summary[:200]`` format, this adds
        extracted keywords to help the LLM make more informed document
        selections.

        Args:
            catalog: Entries from ``document_catalog.json``.
            max_entries: Cap to prevent prompt overflow.

        Returns:
            Formatted listing string for injection into the FAST query
            analysis prompt.
        """
        if not isinstance(catalog, list) or not catalog:
            return ""
        lines: List[str] = []
        _max = max_entries if max_entries is not None else self._CATALOG_LISTING_MAX_ENTRIES
        if _max <= 0:
            return ""
        _trunc = self._CATALOG_SUMMARY_TRUNCATE
        for i, entry in enumerate(catalog[:_max]):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("path") or "")
            summary = str(entry.get("summary") or "")
            # Keep one-line prompt entries to avoid accidental prompt pollution.
            name = " ".join(name.split())
            summary = " ".join(summary.split())
            if not name:
                name = f"doc_{i}"
            kws = AgenticSearch._extract_catalog_keywords(summary)
            kw_str = ", ".join(kws) if kws else ""
            shown_summary = summary[:_trunc]
            if len(summary) > _trunc:
                shown_summary += "..."
            if kw_str:
                lines.append(f"[{i}] {name}: {shown_summary}  [Keywords: {kw_str}]")
            else:
                lines.append(f"[{i}] {name}: {shown_summary}")
        return "\n".join(lines)

    def _build_answer_context(
        self,
        best_file_path: str,
        artifacts: CompileArtifacts,
    ) -> Optional[str]:
        """Build document context from catalog for wiki-enhanced answer generation.

        Returns a short context string describing the source document, or
        None when no catalog entry exists for *best_file_path*.

        Args:
            best_file_path: Path of the top-ranked file from Step 2.
            artifacts: Compile artifact availability context.

        Returns:
            Context string or None.
        """
        if not artifacts.catalog_map:
            return None
        entry = artifacts.catalog_map.get(best_file_path)
        if not entry:
            return None
        name = entry.get("name", Path(best_file_path).name)
        summary = entry.get("summary", "")
        if not summary:
            return None
        return f"Source Document: {name}\nDocument Overview: {summary}"

    @guard_source("file_path")
    async def _tree_guided_sample(
        self,
        file_path: str,
        query: str,
        *,
        match_objects: Optional[List[Dict[str, Any]]] = None,
        max_chars: int = 0,
        artifacts: Optional["CompileArtifacts"] = None,
        pre_navigated_leaves: Optional[List[Any]] = None,
    ) -> Optional[str]:
        """Tree-guided evidence sampling: use compiled tree index to locate
        relevant sections, then read precise char_range content.

        Falls back to None when no tree index is available, letting callers
        use their default sampling strategy (rga windows, Monte Carlo, etc.).

        This method is designed to be called from both FAST and DEEP modes:
        - FAST: called inside _rga_evidence() per-file loop
        - DEEP: called before/alongside Monte Carlo sampling

        Args:
            file_path: Absolute path to the target file.
            query: User query for LLM-driven branch selection.
            match_objects: Optional rga match objects for hybrid evidence.
            max_chars: Character budget for this file's evidence.
                Uses ``_FAST_MAX_EVIDENCE_CHARS`` when 0.
            artifacts: Compile artifact context; when None, probes lazily.
            pre_navigated_leaves: Pre-computed leaf nodes from a prior
                ``navigate()`` call.  When provided the method skips the
                LLM navigation step (avoids duplicate LLM calls).

        Returns:
            Formatted evidence string with tree-navigated sections, or None
            when tree index is unavailable (caller should fall back).
        """
        if max_chars <= 0:
            max_chars = self._FAST_MAX_EVIDENCE_CHARS

        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [S1] _tree_guided_sample: file_path={file_path}")

        # --- Guard: tree availability ---
        if artifacts is not None:
            if file_path not in artifacts.tree_available_paths:
                return None
        else:
            # Lazy probe when artifacts not provided (DEEP mode entry)
            indexer = self._get_tree_indexer()
            if indexer is None or not indexer.has_tree(file_path):
                return None

        fname = Path(file_path).name

        # --- Obtain leaf nodes ---
        leaves = pre_navigated_leaves
        if leaves is None:
            try:
                indexer = self._get_tree_indexer()
                if indexer is None:
                    return None
                tree = indexer.load_tree(file_path)
                if tree is None or tree.root is None:
                    return None
                leaves = await indexer.navigate(
                    tree, query,
                    max_results=self._TREE_SAMPLE_MAX_SECTIONS,
                )
            except Exception:
                return None

        if not leaves:
            return None

        # --- Classify leaves by extraction method ---
        trimmed = leaves[: self._TREE_SAMPLE_MAX_SECTIONS]
        page_leaves, char_leaves, table_and_summary = self._classify_leaves(trimmed)
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [S2] classify_leaves: page={len(page_leaves)}, char={len(char_leaves)}, table_summary={len(table_and_summary)}")

        # Collect (leaf, segment) pairs preserving original leaf order
        leaf_segments: List[tuple] = []  # (leaf, segment_text)

        # -- Phase A: table / summary-only leaves --
        for leaf in table_and_summary:
            leaf_segments.append((leaf, leaf.summary))

        # -- Phase B: batch page-level extraction (single IO) --
        page_segment_map: dict = {}  # id(leaf) -> segment
        if page_leaves:
            all_pages: set = set()
            for _leaf, (sp, ep) in page_leaves:
                all_pages.update(range(sp, ep + 1))
            try:
                page_contents = DocumentExtractor.extract_pages(
                    file_path, sorted(all_pages),
                )
                page_map = {pc.page_number: pc.content for pc in page_contents}

                for leaf, (sp, ep) in page_leaves:
                    seg_parts = []
                    for p in range(sp, ep + 1):
                        text = page_map.get(p, "")
                        if text.strip():
                            seg_parts.append(text)
                    if seg_parts:
                        page_segment_map[id(leaf)] = "\n".join(seg_parts)
                    elif getattr(leaf, 'summary', None):
                        page_segment_map[id(leaf)] = leaf.summary
            except (FileNotFoundError, PermissionError):
                raise  # Propagate filesystem errors.
            except Exception as e:
                _loguru_logger.warning(
                    f"[TreeSample] Page extraction failed for {fname}: {e}, "
                    f"falling back to char_range for {len(page_leaves)} leaves"
                )
                # Demote page_leaves → char_leaves
                for leaf, _ in page_leaves:
                    if hasattr(leaf, 'char_range') and leaf.char_range:
                        char_leaves.append(leaf)
                    elif getattr(leaf, 'summary', None):
                        leaf_segments.append((leaf, leaf.summary))
                page_leaves_ok = False
            else:
                page_leaves_ok = True

            if page_leaves_ok:
                for leaf, _ in page_leaves:
                    seg = page_segment_map.get(id(leaf))
                    if seg:
                        leaf_segments.append((leaf, seg))
        # If page extraction failed, demoted leaves are now in char_leaves

        # -- Phase C: char_range extraction (compile-consistent content) --
        if char_leaves:
            full_text = self._load_compile_content(self.work_path, file_path)
            if not full_text:
                try:
                    from sirchmunk.utils.file_utils import fast_extract
                    extraction = await fast_extract(file_path=file_path)
                    full_text = extraction.content or ""
                except Exception:
                    full_text = ""

            for leaf in char_leaves:
                start, end = leaf.char_range
                if self._is_valid_char_range(start, end, len(full_text)) and full_text:
                    segment = full_text[start:end]
                    if segment.strip():
                        leaf_segments.append((leaf, segment))
                    elif getattr(leaf, 'summary', None):
                        leaf_segments.append((leaf, leaf.summary))
                elif getattr(leaf, 'summary', None):
                    _loguru_logger.debug(
                        f"[TreeSample] char_range degraded for '{leaf.title}' "
                        f"(span_ratio={(end - start) / max(len(full_text), 1):.2f}), using summary"
                    )
                    leaf_segments.append((leaf, leaf.summary))

        # --- Build parts with budget control ---
        parts: List[str] = []
        total_chars = 0
        for leaf, segment in leaf_segments:
            segment = segment[: self._TREE_SAMPLE_SECTION_MAX_CHARS]
            if not segment.strip():
                continue
            page_info = ""
            if getattr(leaf, 'page_range', None):
                ps, pe = leaf.page_range
                page_info = f" (pp.{ps}-{pe})" if ps != pe else f" (p.{ps})"
            type_tag = " [TABLE]" if getattr(leaf, 'content_type', 'text') == 'table' else ""
            header = f"[{fname} \u2192 {leaf.title}{page_info}{type_tag}]"
            chunk = f"{header}\n{segment}"
            if total_chars + len(chunk) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 200:
                    parts.append(chunk[:remaining])
                    total_chars += remaining
                break
            parts.append(chunk)
            total_chars += len(chunk)

        # --- Optional rga supplement ---
        if (
            self._TREE_SAMPLE_RGA_SUPPLEMENT
            and match_objects
            and total_chars < max_chars
        ):
            hit_lines: List[int] = []
            for m in match_objects:
                ln = m.get("data", {}).get("line_number")
                if isinstance(ln, int):
                    hit_lines.append(ln)
            if hit_lines:
                ext = Path(file_path).suffix.lower()
                if ext in self._FAST_TEXT_EXTENSIONS:
                    rga_ctx = self._read_context_windows(
                        file_path, hit_lines,
                        window=self._FAST_CONTEXT_WINDOW,
                        max_chars=max_chars - total_chars,
                    )
                    if rga_ctx:
                        rga_section = f"[{fname} \u2192 rga hits]\n{rga_ctx}"
                        parts.append(rga_section)
                        total_chars += len(rga_section)

        if not parts:
            return None

        evidence = "\n\n".join(parts)
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [S3] _tree_guided_sample result: len={len(evidence) if evidence else 0}")
        await self._logger.info(
            f"[TreeSample] {fname}: "
            f"{len(parts)} sections, {total_chars} chars "
            f"(pre_nav={'yes' if pre_navigated_leaves else 'no'})"
        )
        return evidence

    async def _cached_navigate_tree(
        self,
        file_path: str,
        query: str,
        nav_cache: Dict[str, str],
    ) -> Optional[str]:
        """``_navigate_tree_for_evidence`` with per-query dedup cache."""
        require_source(file_path)
        cache_key = cache_partition(f"{file_path}::{query}")
        if cache_key in nav_cache:
            return nav_cache[cache_key]
        result = await self._navigate_tree_for_evidence(file_path, query)
        if isinstance(result, str) and result.strip():
            nav_cache[cache_key] = result
        return result

    @classmethod
    def _classify_leaves(cls, leaves: list) -> Tuple[List[tuple], List, List]:
        """Classify leaf nodes by preferred extraction strategy.

        For non-table leaves, **char_range** (kreuzberg markdown) is preferred
        over page_range (pypdf raw text) because compile-time extraction
        preserves table layout and column structure far better than pypdf's
        ``extract_text()``.  page_range remains available on each leaf for
        table-supplement filtering even when the leaf is routed to char_leaves.

        Thin char_range nodes (span < ``_CHAR_RANGE_MIN_SPAN``) are demoted
        to page-level extraction when a valid page_range exists, as they
        typically represent TOC entries whose char offsets only cover the
        section title rather than the actual content.

        Returns:
            (page_leaves, char_leaves, summary_leaves) triple:
            - page_leaves: list of (leaf, page_range) — page-level extraction
            - char_leaves: list of leaf — kreuzberg char_range extraction
            - summary_leaves: list of leaf — only summary available
        """
        page_leaves: List[tuple] = []
        char_leaves: List = []
        summary_leaves: List = []
        min_span = cls._CHAR_RANGE_MIN_SPAN

        for leaf in leaves:
            # Table nodes: prefer page-level extraction for raw original content
            if getattr(leaf, 'content_type', 'text') == 'table':
                page_range = getattr(leaf, 'page_range', None)
                if (
                    page_range
                    and len(page_range) == 2
                    and page_range[0] is not None
                    and page_range[0] > 0
                ):
                    page_leaves.append((leaf, page_range))
                elif getattr(leaf, 'summary', None):
                    summary_leaves.append(leaf)
                else:
                    char_leaves.append(leaf)
                continue

            # Non-table leaves: prefer char_range (kreuzberg markdown) over
            # page_range (pypdf raw text) for higher-fidelity table rendering.
            has_char = hasattr(leaf, 'char_range') and leaf.char_range
            page_range = getattr(leaf, 'page_range', None)
            has_page = (
                page_range
                and len(page_range) == 2
                and page_range[0] is not None
                and page_range[0] > 0
            )

            if has_char:
                start, end = leaf.char_range
                span = end - start if end > start else 0
                if span < min_span and has_page:
                    page_leaves.append((leaf, page_range))
                else:
                    char_leaves.append(leaf)
            elif has_page:
                page_leaves.append((leaf, page_range))
            elif getattr(leaf, 'summary', None):
                summary_leaves.append(leaf)

        return page_leaves, char_leaves, summary_leaves

    def _is_valid_char_range(
        self, start: int, end: int, text_len: int,
    ) -> bool:
        """Check whether a char_range is valid for slicing.

        A range is invalid when it covers more than
        ``_CHAR_RANGE_MAX_SPAN_RATIO`` of the document (likely a
        whole-document fallback) or when *end <= start*.
        """
        if start < 0 or end <= start or text_len <= 0:
            return False
        span_ratio = (end - start) / text_len
        return span_ratio < self._CHAR_RANGE_MAX_SPAN_RATIO

    @staticmethod
    def _is_evidence_sufficient(evidence: str, min_chars: int = 0) -> bool:
        """Check whether collected evidence has enough substance to answer a query.

        Uses a length threshold as a lightweight, domain-agnostic proxy.
        Empty or near-empty evidence (e.g., only headers with no data)
        fails the check, triggering a retry with expanded parameters.
        """
        if not evidence:
            return False
        stripped = evidence.strip()
        return len(stripped) >= min_chars

    _MULTI_COMPONENT_PATTERNS: Tuple[Tuple[str, ...], ...] = (
        ("balance sheet", "income statement"),
        ("balance sheet", "cash flow"),
        ("income statement", "cash flow"),
        ("accounts payable", "cost of"),
        ("accounts payable", "inventory"),
        ("current assets", "current liabilities"),
        ("revenue", "net income", "earnings"),
        ("operating income", "depreciation"),
    )

    @staticmethod
    def _decompose_query_components(query: str) -> List[str]:
        """Extract distinct data-source components from a multi-part query.

        Scans for known multi-component patterns (e.g. a ratio needing data
        from both Balance Sheet and Income Statement) and returns a list of
        component phrases that the evidence should cover.
        """
        q = query.lower()
        components: List[str] = []
        for group in AgenticSearch._MULTI_COMPONENT_PATTERNS:
            hits = [phrase for phrase in group if phrase in q]
            if len(hits) >= 2:
                components.extend(hits)
        if not components:
            financial_keywords = [
                "balance sheet", "income statement", "cash flow",
                "accounts payable", "accounts receivable", "inventory",
                "current liabilities", "current assets", "total assets",
                "revenue", "cost of", "cogs", "depreciation", "amortization",
                "operating income", "net income", "earnings",
            ]
            for kw in financial_keywords:
                if kw in q:
                    components.append(kw)
        seen: set = set()
        return [c for c in components if not (c in seen or seen.add(c))]

    @staticmethod
    def _check_leaf_coverage(
        leaves: list, components: List[str],
    ) -> Tuple[List[str], List[str]]:
        """Check which query components are covered by the navigated leaves.

        Returns:
            (covered, missing) — lists of component phrases.
        """
        if not leaves or not components:
            return [], list(components)
        leaf_text = " ".join(
            (getattr(leaf, 'title', '') or '') + " " + (getattr(leaf, 'summary', '') or '')
            for leaf in leaves
        ).lower()
        covered = [c for c in components if c in leaf_text]
        missing = [c for c in components if c not in leaf_text]
        return covered, missing

    @staticmethod
    def _extract_referenced_pages(text: str) -> Set[int]:
        """Extract page numbers referenced in evidence text.

        Detects cross-references like 'page 60', 'pages 45-47', 'pp. 12-15'
        that hint at data-bearing pages not yet included in evidence.
        """
        pages: Set[int] = set()
        for m in re.finditer(
            r"\b(?:pages?|pp?\.)\s*(\d+)\s*[-\u2013]\s*(\d+)",
            text, re.IGNORECASE,
        ):
            start, end = int(m.group(1)), int(m.group(2))
            if 0 < start <= end and end - start <= 10:
                pages.update(range(start, end + 1))
        for m in re.finditer(
            r"\b(?:pages?|pp?\.)\s*(\d+)\b", text, re.IGNORECASE,
        ):
            p = int(m.group(1))
            if 0 < p <= 500:
                pages.add(p)
        return pages

    @staticmethod
    def _load_compile_content(
        work_path: Path, file_path: str,
    ) -> Optional[str]:
        """Load the ENHANCED content cached at compile time.

        Compile stores the kreuzberg ENHANCED-profile content alongside the
        tree index so that search-time ``char_range`` slicing operates on
        the *same* text the ranges were computed from.  Returns ``None``
        when the cache file is missing (e.g. pre-cache compile run).
        """
        try:
            from sirchmunk.utils.file_utils import get_fast_hash
            file_hash = get_fast_hash(file_path)
            if not file_hash:
                return None
            cache_path = (
                work_path / ".cache" / "compile" / "content" / f"{file_hash}.txt"
            )
            if cache_path.exists():
                return cache_path.read_text(encoding="utf-8")
        except Exception:
            pass
        return None

    @staticmethod
    def _load_table_digest(
        work_path: Path, file_hash: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """Load pre-compiled table digest for a file.

        Returns the list of table entries from the digest JSON, or None
        if no digest exists or loading fails.
        """
        digest_path = (
            work_path / ".cache" / "compile" / "table_digests" / f"{file_hash}.json"
        )
        if not digest_path.exists():
            return None
        try:
            data = json.loads(digest_path.read_text(encoding="utf-8"))
            return data.get("tables", [])
        except Exception:
            return None

    @staticmethod
    def _filter_tables_by_page_range(
        tables: List[Dict[str, Any]],
        page_start: int,
        page_end: int,
    ) -> List[Dict[str, Any]]:
        """Filter tables whose page_number falls within the given range (inclusive)."""
        return [
            t for t in tables
            if t.get("page_number") is not None
            and page_start <= t["page_number"] <= page_end
        ]

    _TABLE_RELEVANCE_MIN_PREFIX = 5
    # Regex pattern for numeric entities commonly found in financial /
    # data tables.  Used by _score_table_novelty for entity-level
    # coverage-gain scoring (a table's value lies in its numbers).
    _NUMERIC_ENTITY_PATTERN = re.compile(
        r"(?:"
        r"[\$€£¥]\s*[\d,]+(?:\.\d+)?[BMKTbmkt]?"  # currency: $1,577 $1.2B
        r"|[\d,]+(?:\.\d+)?\s*%"                    # percentage: 15.3%
        r"|[\d,]+(?:\.\d+)?\s*[BMKTbmkt]\b"         # magnitude: 1.2B 500M
        r"|(?<!\w)[\d,]{2,}(?:\.\d+)?(?!\w)"        # plain numbers ≥2 digits: 1,577 or 2023
        r")"
    )
    _TABLE_STRUCTURE_BONUS: float = 0.25
    """Bonus score for tables exhibiting structured data characteristics
    (high row count, numeric density).  Applied additively to the keyword
    relevance score so that data-rich tables are preferred when keyword
    scores tie."""
    _TABLE_STRUCTURE_MIN_ROWS: int = 5
    """Minimum ``|``-delimited rows for a table to qualify for the
    structure bonus."""
    _TABLE_STRUCTURE_MIN_NUMERIC_RATIO: float = 0.15
    """Minimum ratio of numeric tokens to total tokens for the bonus."""

    @staticmethod
    def _score_table_relevance(
        markdown: str, query_tokens: frozenset,
    ) -> float:
        """Score a table's relevance to the query via token overlap.

        Uses two matching strategies per token:

        1. **Exact substring** — fast check whether the token appears
           anywhere in the table text (original behaviour).
        2. **Prefix match** — handles morphological variation such as
           plural/singular (*inventory* ↔ *inventories*) by comparing
           word prefixes of at least ``_TABLE_RELEVANCE_MIN_PREFIX``
           characters.  Only attempted when the exact match misses.

        Returns a value in [0, 1] representing the fraction of
        *query_tokens* matched.
        """
        if not markdown or not query_tokens:
            return 0.0

        min_pfx = AgenticSearch._TABLE_RELEVANCE_MIN_PREFIX
        md_lower = markdown.lower()
        md_words = None  # lazily built on first prefix-match attempt

        hits = 0
        for tok in query_tokens:
            if tok in md_lower:
                hits += 1
                continue
            # Prefix-match fallback
            pfx_len = min(len(tok), min_pfx)
            if pfx_len < 4:
                continue
            if md_words is None:
                md_words = frozenset(md_lower.split())
            prefix = tok[:pfx_len]
            if any(
                w[:pfx_len] == prefix
                for w in md_words
                if len(w) >= pfx_len
            ):
                hits += 1

        return hits / len(query_tokens)

    @staticmethod
    def _score_table_structure(markdown: str) -> float:
        """Score a table's structural richness (row count + numeric density).

        Data-dense tables (financial statements, balance sheets) score
        higher than narrative paragraphs that happen to contain a small
        embedded table.  The score is in [0, 1] and is added as a bonus
        to the keyword relevance score during table ranking.
        """
        if not markdown:
            return 0.0

        rows = markdown.count("\n")
        if rows < AgenticSearch._TABLE_STRUCTURE_MIN_ROWS:
            return 0.0

        tokens = markdown.split()
        if not tokens:
            return 0.0

        numeric_count = sum(
            1 for t in tokens
            if any(c.isdigit() for c in t)
        )
        numeric_ratio = numeric_count / len(tokens)

        if numeric_ratio < AgenticSearch._TABLE_STRUCTURE_MIN_NUMERIC_RATIO:
            return 0.0

        row_score = min(rows / 30.0, 1.0)
        num_score = min(numeric_ratio / 0.4, 1.0)
        return (row_score * 0.5 + num_score * 0.5)

    @staticmethod
    def _extract_multi_source_intent(content: str) -> Optional[float]:
        """Extract multi_source_intent score from LLM keyword response.

        Parses the <MULTI_SOURCE_INTENT> block emitted by the keyword
        extraction prompt.  Returns None if the block is missing or
        unparseable (caller should fall back to heuristic).
        """
        match = re.search(
            r"<MULTI_SOURCE_INTENT>\s*([\d.]+)\s*</MULTI_SOURCE_INTENT>",
            content,
        )
        if not match:
            return None
        try:
            score = float(match.group(1))
            return max(0.0, min(1.0, score))  # clamp to [0, 1]
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _detect_quantitative_intent(query: str) -> float:
        """[Fallback] Detect quantitative intent via structural heuristics.

        Preferred path: ``self._multi_source_intent`` set by Phase 1 LLM
        piggyback.  This method is used only when LLM extraction fails.

        Uses generic linguistic signals (numeric patterns, comparison words,
        mathematical operators, temporal spans) rather than domain-specific
        vocabulary to maintain generalizability.

        Four sub-signals contribute, each scored in [0, 1]:

        1. **Numeric token density** — fraction of query tokens containing
           digits (years, amounts, identifiers).
        2. **Comparison / trend cues** — generic words such as ``vs``,
           ``compare``, ``change``, ``growth``, ``increase``, ``decrease``,
           ``higher``, ``lower``, ``between``.
        3. **Math / aggregation cues** — ``average``, ``ratio``,
           ``percentage``, ``total``, ``sum``, ``margin``, ``rate``, ``per``.
        4. **Temporal span cues** — explicit year ranges (``FY20XX-FY20XX``,
           ``2018-2020``) and multi-period phrases (``year-over-year``,
           ``multi-year``, ``3-year``).

        The final score is the maximum of the sub-scores, so any single
        strong signal is sufficient to flag a quantitative query.

        Returns a score in [0.0, 1.0] where higher values indicate stronger
        quantitative intent requiring data from multiple document sections.
        """
        if not query:
            return 0.0

        q_lower = query.lower()
        tokens = q_lower.split()
        if not tokens:
            return 0.0

        # 1. Numeric pattern density (scaled so ~25% digit tokens -> 1.0)
        numeric_tokens = sum(
            1 for t in tokens if any(c.isdigit() for c in t)
        )
        numeric_score = min(
            (numeric_tokens / len(tokens)) * 4.0, 1.0,
        )

        _strip_chars = ",.?!:;%\"'()[]"

        # 2. Comparison / trend signals
        comp_words = {
            "vs", "versus", "compare", "compared", "comparison",
            "change", "changed", "growth", "grew", "grow", "grown",
            "increase", "increased", "decrease", "decreased",
            "higher", "lower", "between", "delta", "difference",
            "trend", "trends",
        }
        comp_hits = sum(
            1 for t in tokens if t.strip(_strip_chars) in comp_words
        )
        comp_score = 1.0 if comp_hits >= 1 else 0.0

        # 3. Math / aggregation signals
        math_words = {
            "average", "avg", "mean", "median", "ratio", "ratios",
            "percentage", "percent", "total", "sum", "margin",
            "margins", "rate", "rates", "per", "cumulative",
            "aggregate",
        }
        math_hits = sum(
            1 for t in tokens if t.strip(_strip_chars) in math_words
        )
        math_score = 1.0 if math_hits >= 1 else 0.0

        # 4. Temporal span signals
        span_score = 0.0
        if re.search(
            r"fy?\s*\d{2,4}\s*[-\u2013\u2014to ]+\s*fy?\s*\d{2,4}",
            q_lower,
        ):
            span_score = 1.0
        elif re.search(
            r"\b(?:19|20)\d{2}\s*[-\u2013\u2014]+\s*(?:(?:19|20)?\d{2})\b",
            q_lower,
        ):
            span_score = 1.0
        else:
            span_phrases = (
                "multi-year", "multi year", "year-over-year",
                "year over year", "yoy", "y/y", "qoq", "q/q",
                "3-year", "5-year", "two-year", "three-year",
                "four-year", "five-year", "ten-year", "period",
            )
            if any(p in q_lower for p in span_phrases):
                span_score = 1.0

        return max(numeric_score, comp_score, math_score, span_score)

    @classmethod
    def _score_table_novelty(
        cls,
        table_markdown: str,
        existing_evidence: str,
        query_tokens: Set[str],
    ) -> float:
        """Score table novelty via numeric entity coverage gain with keyword gating.

        Combines two signals:
        1. **Numeric novelty**: fraction of numeric entities in the table that
           are absent from existing evidence (core value of tables = numbers).
        2. **Keyword relevance**: fraction of query tokens present in the table
           (ensures topical alignment, not just numeric diversity).

        Final score = novelty * max(keyword_coverage, 0.2), where the 0.2
        floor prevents complete suppression of tables that may use different
        terminology for the same concepts.

        Falls back to a length-based heuristic (capped at 0.3) when the table
        contains no extractable numeric entities.
        """
        if not table_markdown:
            return 0.0

        # Keyword relevance gate
        table_tokens = {t.lower() for t in table_markdown.split() if len(t) >= 2}
        keyword_coverage = (
            len(query_tokens & table_tokens) / max(len(query_tokens), 1)
        )

        table_nums = set(cls._NUMERIC_ENTITY_PATTERN.findall(table_markdown))
        if not table_nums:
            # Textual table fallback: length heuristic gated by keyword relevance
            return min(len(table_markdown) / 2000.0, 0.3) * max(keyword_coverage, 0.2)

        evidence_nums = set(
            cls._NUMERIC_ENTITY_PATTERN.findall(existing_evidence or "")
        )
        novel_nums = table_nums - evidence_nums
        novelty = len(novel_nums) / len(table_nums)

        # Final score: numeric novelty gated by keyword relevance
        return novelty * max(keyword_coverage, 0.2)

    @staticmethod
    def _deduplicate_table_sections(
        primary_ev: str, secondary_ev: str,
    ) -> str:
        """Remove table sections from *secondary_ev* whose pages already
        appear in *primary_ev*.

        Matching is based on ``[Table from page N]`` and ``[Tables pp.X-Y]``
        headers.  Non-table content in *secondary_ev* is preserved intact.
        """
        if not primary_ev or not secondary_ev:
            return secondary_ev

        covered: Set[int] = {
            int(m.group(1))
            for m in re.finditer(r"\[Table from page (\d+)\]", primary_ev)
        }
        for m in re.finditer(r"\[Tables pp\.(\d+)-(\d+)\]", primary_ev):
            covered.update(range(int(m.group(1)), int(m.group(2)) + 1))

        if not covered:
            return secondary_ev

        blocks = secondary_ev.split("\n\n")
        kept: List[str] = []
        for block in blocks:
            page_m = re.search(r"\[Table from page (\d+)\]", block)
            if page_m and int(page_m.group(1)) in covered:
                continue
            kept.append(block)

        result = "\n\n".join(kept)
        return result if result.strip() else ""

    @staticmethod
    def _format_table_evidence(
        tables: List[Dict[str, Any]],
        max_chars: int = 20_000,
        query: str = "",
    ) -> str:
        """Format table digest entries as LLM-friendly evidence text.

        When *query* is provided, tables are **sorted by relevance** to the
        query before budget truncation, ensuring critical tables are included
        even when they appear late in page order.

        Strategy:
        - Query-relevant tables are prioritised via keyword overlap scoring
        - Each table prefixed with "[Table from page N]"
        - Large tables truncated with "(truncated)" note

        Returns concatenated formatted table evidence string.
        """
        if not tables:
            return ""

        ordered = tables
        if query:
            query_tokens = frozenset(
                tok for tok in query.lower().split() if len(tok) >= 2
            )
            if query_tokens:
                struct_bonus = AgenticSearch._TABLE_STRUCTURE_BONUS
                scored = [
                    (
                        AgenticSearch._score_table_relevance(
                            t.get("markdown", ""), query_tokens,
                        )
                        + struct_bonus * AgenticSearch._score_table_structure(
                            t.get("markdown", ""),
                        ),
                        idx,
                        t,
                    )
                    for idx, t in enumerate(tables)
                ]
                scored.sort(key=lambda x: (-x[0], x[1]))
                ordered = [t for _, _, t in scored]

        parts: List[str] = []
        remaining = max_chars

        for table in ordered:
            if remaining <= 0:
                break

            page = table.get("page_number", "?")
            markdown = table.get("markdown", "")

            if not markdown:
                continue

            header = f"[Table from page {page}]"

            if len(markdown) <= remaining:
                parts.append(f"{header}\n{markdown}")
                remaining -= len(markdown) + len(header) + 2
            else:
                truncated = markdown[:remaining]
                parts.append(f"{header}\n{truncated}\n(truncated)")
                remaining = 0

        return "\n\n".join(parts)

    @staticmethod
    def _append_evidence_part(
        parts: List[str], fname: str, leaf, segment: str,
        *, max_chars: int = 3000,
    ) -> None:
        """Format and append one leaf's evidence to *parts* (in-place)."""
        text = segment[:max_chars]
        if not text.strip():
            return
        page_info = ""
        if getattr(leaf, 'page_range', None):
            ps, pe = leaf.page_range
            page_info = f" (pp.{ps}-{pe})" if ps != pe else f" (p.{ps})"
        type_tag = " [TABLE]" if getattr(leaf, 'content_type', 'text') == 'table' else ""
        header = f"[{fname} \u2192 {leaf.title}{page_info}{type_tag}]"
        parts.append(f"{header}\n{text}")

    @guard_source("file_path")
    async def _navigate_tree_for_evidence(
        self,
        file_path: str,
        query: str,
        *,
        max_results: int = 8,
        match_objects: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[str]:
        """LLM-driven tree navigation: select relevant sections and read leaf content.

        Uses 1 LLM call to drill into the compiled tree index for
        *file_path*, returning concatenated leaf content as evidence.
        Returns None when no tree cache is available.

        When *match_objects* (RGA hit dicts) are provided, keyword-level
        context windows are appended as supplementary evidence after tree
        navigation, fusing structural and keyword signals.

        Extraction priority (highest first):
          1. char_range   – compile-time ENHANCED content slice (preserves tables)
          2. page_range   – page-level extraction via DocumentExtractor (fallback)
          3. leaf.summary – last resort
        """
        indexer = self._get_tree_indexer()
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N1] _navigate_tree_for_evidence: file_path={file_path}")
        if indexer is None:
            return None
        tree = indexer.load_tree(file_path)
        if tree is None or tree.root is None:
            return None

        try:
            leaves = await indexer.navigate(tree, query, max_results=max_results)
        except Exception:
            return None

        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N2] navigate_result: {len(leaves) if leaves else 0} leaves")

        if not leaves:
            return None

        fname = Path(file_path).name
        parts: List[str] = []

        # ── Phase 1: classify leaves by available extraction method ──
        page_leaves, char_leaves, summary_only = self._classify_leaves(leaves)
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N3] classify_leaves: page={len(page_leaves)}, char={len(char_leaves)}, summary={len(summary_only)}")

        for leaf in summary_only:
            self._append_evidence_part(
                parts, fname, leaf, leaf.summary,
            )

        # ── Phase 2: batch page-level extraction (single IO) ──
        if page_leaves:
            all_pages: set = set()
            for _leaf, (sp, ep) in page_leaves:
                all_pages.update(range(
                    max(1, sp - self._NAV_PAGE_MARGIN),
                    ep + self._NAV_PAGE_MARGIN + 1,
                ))
            try:
                page_contents = DocumentExtractor.extract_pages(
                    file_path, sorted(all_pages),
                )
                page_map = {pc.page_number: pc.content for pc in page_contents}

                for leaf, (sp, ep) in page_leaves:
                    segment_parts = []
                    for p in range(sp, ep + 1):
                        text = page_map.get(p, "")
                        if text.strip():
                            segment_parts.append(text)
                    if segment_parts:
                        self._append_evidence_part(
                            parts, fname, leaf, "\n".join(segment_parts),
                        )
                    elif getattr(leaf, 'summary', None):
                        self._append_evidence_part(
                            parts, fname, leaf, leaf.summary,
                        )
            except (FileNotFoundError, PermissionError):
                raise  # Propagate filesystem errors.
            except Exception as e:
                _loguru_logger.warning(
                    f"[TreeNav] Page extraction failed for {fname}: {e}, "
                    f"falling back to char_range for {len(page_leaves)} leaves"
                )
                # Demote page_leaves → char_leaves for char_range fallback
                for leaf, _ in page_leaves:
                    if hasattr(leaf, 'char_range') and leaf.char_range:
                        char_leaves.append(leaf)
                    elif getattr(leaf, 'summary', None):
                        self._append_evidence_part(
                            parts, fname, leaf, leaf.summary,
                        )
                _loguru_logger.debug("SEARCH_WIKI_DEBUG [N4] page_extraction: page_leaves_ok=False")
            else:
                _loguru_logger.debug("SEARCH_WIKI_DEBUG [N4] page_extraction: page_leaves_ok=True")

        # ── Phase 3: char_range extraction (compile-consistent content) ──
        if char_leaves:
            # Prefer compile-time ENHANCED content (matches char_range offsets
            # exactly).  Fall back to fast_extract only when cache is absent.
            full_text = self._load_compile_content(self.work_path, file_path)
            if not full_text:
                try:
                    from sirchmunk.utils.file_utils import fast_extract
                    extraction = await fast_extract(file_path=file_path)
                    full_text = extraction.content or ""
                except Exception:
                    full_text = ""

            # Leaves whose char_range is invalid but have a valid page_range
            # are demoted to page extraction instead of discarding to summary.
            page_fallback_leaves: List[tuple] = []

            for leaf in char_leaves:
                start, end = leaf.char_range
                if self._is_valid_char_range(start, end, len(full_text)) and full_text:
                    segment = full_text[start:end]
                    if segment.strip():
                        self._append_evidence_part(
                            parts, fname, leaf, segment,
                        )
                    elif getattr(leaf, 'summary', None):
                        self._append_evidence_part(
                            parts, fname, leaf, leaf.summary,
                        )
                else:
                    # char_range covers too much of the document (or text is
                    # empty).  Try page_range extraction before falling back
                    # to summary.
                    pr = getattr(leaf, 'page_range', None)
                    if (
                        pr
                        and len(pr) == 2
                        and pr[0] is not None
                        and pr[0] > 0
                    ):
                        page_fallback_leaves.append((leaf, pr))
                    elif getattr(leaf, 'summary', None):
                        _loguru_logger.debug(
                            f"[TreeNav] char_range degraded for '{leaf.title}' "
                            f"(span_ratio={(end - start) / max(len(full_text), 1):.2f}), "
                            f"using summary"
                        )
                        self._append_evidence_part(
                            parts, fname, leaf, leaf.summary,
                        )

            # Batch page extraction for demoted leaves (same pattern as Phase 2)
            if page_fallback_leaves:
                all_fb_pages: set = set()
                for _lf, (sp, ep) in page_fallback_leaves:
                    all_fb_pages.update(range(
                        max(1, sp - self._NAV_PAGE_MARGIN),
                        ep + self._NAV_PAGE_MARGIN + 1,
                    ))
                try:
                    fb_contents = DocumentExtractor.extract_pages(
                        file_path, sorted(all_fb_pages),
                    )
                    fb_map = {pc.page_number: pc.content for pc in fb_contents}
                    for lf, (sp, ep) in page_fallback_leaves:
                        seg_parts = [
                            fb_map[p] for p in range(sp, ep + 1)
                            if fb_map.get(p, "").strip()
                        ]
                        if seg_parts:
                            self._append_evidence_part(
                                parts, fname, lf, "\n".join(seg_parts),
                            )
                        elif getattr(lf, 'summary', None):
                            self._append_evidence_part(
                                parts, fname, lf, lf.summary,
                            )
                except Exception:
                    for lf, _ in page_fallback_leaves:
                        if getattr(lf, 'summary', None):
                            self._append_evidence_part(
                                parts, fname, lf, lf.summary,
                            )

        # ── Phase 4: Complementary navigation for multi-component queries ──
        # When a query requires data from multiple document sections (e.g.
        # Balance Sheet + Income Statement for a ratio), the initial navigate
        # may only reach one component.  Detect missing components and run a
        # focused second navigate pass with a refined query.
        _query_components = self._decompose_query_components(query)
        if len(_query_components) >= self._NAV_COMPLEMENT_MIN_COMPONENTS:
            _covered, _missing = self._check_leaf_coverage(leaves, _query_components)
            if _missing:
                _complement_query = f"{query} — focus on: {', '.join(_missing)}"
                try:
                    _existing_ids = {id(leaf) for leaf in leaves}
                    comp_leaves = await indexer.navigate(
                        tree, _complement_query, max_results=max_results,
                    )
                    comp_new = [leaf for leaf in (comp_leaves or []) if id(leaf) not in _existing_ids]
                    if comp_new:
                        c_page, c_char, c_summary = self._classify_leaves(comp_new)
                        for cl in c_summary:
                            self._append_evidence_part(parts, fname, cl, cl.summary)
                        if c_page:
                            c_all_pages: set = set()
                            for _cl, (csp, cep) in c_page:
                                c_all_pages.update(range(csp, cep + 1))
                            try:
                                c_contents = DocumentExtractor.extract_pages(
                                    file_path, sorted(c_all_pages),
                                )
                                c_map = {pc.page_number: pc.content for pc in c_contents}
                                for cl, (csp, cep) in c_page:
                                    c_seg = [c_map[p] for p in range(csp, cep + 1) if c_map.get(p, "").strip()]
                                    if c_seg:
                                        self._append_evidence_part(parts, fname, cl, "\n".join(c_seg))
                            except Exception:
                                pass
                        if c_char:
                            c_text = self._load_compile_content(self.work_path, file_path) or ""
                            for cl in c_char:
                                s, e = cl.char_range
                                if self._is_valid_char_range(s, e, len(c_text)) and c_text:
                                    seg = c_text[s:e]
                                    if seg.strip():
                                        self._append_evidence_part(parts, fname, cl, seg)
                        leaves = list(leaves) + comp_new
                        _loguru_logger.debug(
                            f"SEARCH_WIKI_DEBUG [N3.2] complement_nav: "
                            f"missing={_missing}, new_leaves={len(comp_new)}",
                        )
                except Exception:
                    pass

        # ── Plan 3: Retry with expanded results if evidence is insufficient ──
        # Triggers on: (a) zero evidence parts, OR (b) evidence too thin.
        _current_ev_text = "\n\n".join(parts)
        _needs_retry = (
            max_results < self._NAV_RETRY_EXPANDED_RESULTS
            and not self._is_evidence_sufficient(
                _current_ev_text, self._NAV_RETRY_MIN_EVIDENCE_CHARS,
            )
        )
        if _needs_retry:
            try:
                retry_leaves = await indexer.navigate(
                    tree, query,
                    max_results=self._NAV_RETRY_EXPANDED_RESULTS,
                )
                if retry_leaves:
                    r_page, r_char, r_summary = self._classify_leaves(retry_leaves)
                    for rl in r_summary:
                        self._append_evidence_part(parts, fname, rl, rl.summary)

                    # Page-level extraction for retry (mirrors Phase 2)
                    if r_page:
                        r_all_pages: set = set()
                        for _rl, (rsp, rep) in r_page:
                            r_all_pages.update(range(rsp, rep + 1))
                        try:
                            r_page_contents = DocumentExtractor.extract_pages(
                                file_path, sorted(r_all_pages),
                            )
                            r_page_map = {pc.page_number: pc.content for pc in r_page_contents}
                            for rl, (rsp, rep) in r_page:
                                r_seg = [r_page_map[p] for p in range(rsp, rep + 1) if r_page_map.get(p, "").strip()]
                                if r_seg:
                                    self._append_evidence_part(parts, fname, rl, "\n".join(r_seg))
                        except Exception:
                            pass

                    # Char-range extraction for retry (mirrors Phase 3)
                    if r_char:
                        r_text = self._load_compile_content(self.work_path, file_path) or ""
                        for rl in r_char:
                            s, e = rl.char_range
                            if self._is_valid_char_range(s, e, len(r_text)) and r_text:
                                seg = r_text[s:e]
                                if seg.strip():
                                    self._append_evidence_part(parts, fname, rl, seg)

                    leaves = retry_leaves
                    _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N3.1] retry_nav: {len(retry_leaves)} leaves")
            except Exception:
                pass

        if not parts:
            return None

        # Supplement with table evidence if available
        _all_tables = None
        try:
            from sirchmunk.utils.file_utils import get_fast_hash
            _file_hash = get_fast_hash(file_path)
            if _file_hash:
                _all_tables = self._load_table_digest(
                    self.work_path, _file_hash,
                )
                if _all_tables and leaves:
                    _seen_pages: set = set()
                    for leaf in leaves:
                        if leaf.page_range:
                            ps, pe = leaf.page_range
                            page_key = (ps, pe)
                            if page_key in _seen_pages:
                                continue
                            _seen_pages.add(page_key)
                            leaf_tables = self._filter_tables_by_page_range(
                                _all_tables, ps, pe,
                            )
                            if leaf_tables:
                                table_text = self._format_table_evidence(
                                    leaf_tables,
                                    max_chars=self._TABLE_EVIDENCE_PER_RANGE_CHARS,
                                    query=query,
                                )
                                if table_text:
                                    parts.append(
                                        f"[Tables pp.{ps}-{pe}]\n{table_text}"
                                    )
        except Exception:
            pass

        # ── Phase 5.5: Cross-section table supplement (conditional) ──
        # Triggers when either (a) existing tree-nav evidence is below
        # threshold, OR (b) the query carries strong quantitative intent
        # that warrants pulling numerical tables from distant document
        # sections regardless of evidence volume.
        _current_ev_len = sum(len(p) for p in parts)
        # Prefer LLM-piggybacked intent (computed in Phase 1 at zero cost);
        # fall back to heuristic if unavailable.
        _quant_intent = (
            self._multi_source_intent
            if self._multi_source_intent is not None
            else self._detect_quantitative_intent(query)
        )
        _should_cross_section = (
            _current_ev_len < self._DEEP_CROSS_SECTION_MIN_EVIDENCE
            or _quant_intent >= self._QUANTITATIVE_INTENT_THRESHOLD
        )
        _loguru_logger.debug(
            f"SEARCH_WIKI_DEBUG [N5.5] phase5_5_decision: "
            f"intent={_quant_intent:.3f}, "
            f"source={'piggyback' if self._multi_source_intent is not None else 'heuristic'}, "
            f"threshold={self._QUANTITATIVE_INTENT_THRESHOLD}, "
            f"current_ev_len={_current_ev_len}, "
            f"min_evidence={self._DEEP_CROSS_SECTION_MIN_EVIDENCE}, "
            f"triggered={_should_cross_section}",
        )
        if _all_tables and leaves and _should_cross_section:
            _leaf_page_set: Set[int] = set()
            for _lf in leaves:
                _pr = getattr(_lf, "page_range", None)
                if _pr and len(_pr) == 2 and _pr[0] is not None:
                    _leaf_page_set.update(range(
                        max(1, _pr[0] - self._NAV_PAGE_MARGIN),
                        _pr[1] + self._NAV_PAGE_MARGIN + 1,
                    ))
            _cross_tables = [
                t for t in _all_tables
                if t.get("page_number") is not None
                and t["page_number"] not in _leaf_page_set
            ]
            if _cross_tables:
                # Dynamic budget: scale linearly with quantitative intent.
                _cross_budget = int(
                    self._TABLE_CROSS_SECTION_CHARS
                    * (1.0 + self._TABLE_CROSS_SECTION_BUDGET_SCALE
                       * _quant_intent)
                )
                # Re-rank cross-section tables by relevance + structure
                # + complementarity (information gain over existing
                # evidence) so that data-dense tables filling gaps are
                # preferred over those duplicating retrieved content.
                _query_tokens: Set[str] = {
                    tok for tok in query.lower().split() if len(tok) >= 2
                }
                _q_frozen = frozenset(_query_tokens)
                _existing_ev = "\n\n".join(parts)
                _struct_bonus = self._TABLE_STRUCTURE_BONUS
                _scored: List[Tuple[float, int, Dict[str, Any]]] = []
                for _idx, _t in enumerate(_cross_tables):
                    _md = _t.get("markdown", "") or ""
                    _rel = self._score_table_relevance(_md, _q_frozen)
                    _stru = _struct_bonus * self._score_table_structure(_md)
                    _comp = self._score_table_novelty(
                        _md, _existing_ev, _query_tokens,
                    )
                    _scored.append((_rel + _stru + _comp, _idx, _t))
                _scored.sort(key=lambda x: (-x[0], x[1]))
                _ranked_cross_tables = [t for _, _, t in _scored]
                # query="" preserves our explicit complementarity ranking
                # rather than letting _format_table_evidence re-sort.
                _cross_ev = self._format_table_evidence(
                    _ranked_cross_tables,
                    max_chars=_cross_budget,
                    query="",
                )
                if _cross_ev:
                    parts.append(
                        f"[{fname} - Cross-section Tables]\n{_cross_ev}"
                    )
                    _loguru_logger.debug(
                        f"SEARCH_WIKI_DEBUG [N5.3] cross_section_tables: "
                        f"uncovered_tables={len(_cross_tables)}, "
                        f"ev_len={len(_cross_ev)}, "
                        f"quantitative_intent={_quant_intent:.2f}, "
                        f"budget={_cross_budget}",
                    )

        # Plan 3: If evidence is still too thin, add full table digest as standalone
        evidence = "\n\n".join(parts)
        if (
            not self._is_evidence_sufficient(
                evidence, self._NAV_RETRY_MIN_EVIDENCE_CHARS,
            )
            and _all_tables
        ):
            standalone_table_ev = self._format_table_evidence(
                _all_tables,
                max_chars=self._TABLE_EVIDENCE_STANDALONE_CHARS,
                query=query,
            )
            if standalone_table_ev:
                parts.append(
                    f"[{fname} - Standalone Table Evidence]\n{standalone_table_ev}"
                )
                evidence = "\n\n".join(parts)
                _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N5.1] standalone_table_fallback: len={len(standalone_table_ev)}")

        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N5] table_supplement: tables_loaded={len(_all_tables) if _all_tables else 0}")

        # ── Phase 6: Referenced-page gap-fill ──
        # Scan evidence for page cross-references (e.g. TOC entries
        # pointing to financial statements) and extract any that were
        # not covered by the navigated leaves.
        if parts:
            _covered_pages: Set[int] = set()
            for leaf in leaves:
                pr = getattr(leaf, "page_range", None)
                if pr and len(pr) == 2 and pr[0] is not None:
                    _covered_pages.update(range(
                        max(1, pr[0] - self._NAV_PAGE_MARGIN),
                        pr[1] + self._NAV_PAGE_MARGIN + 1,
                    ))
            _referenced = self._extract_referenced_pages("\n\n".join(parts))
            _gap_pages = sorted(_referenced - _covered_pages)[
                : self._NAV_REF_PAGE_MAX
            ]
            if _gap_pages:
                try:
                    _gap_contents = DocumentExtractor.extract_pages(
                        file_path, _gap_pages,
                    )
                    for pc in _gap_contents:
                        if pc.content and pc.content.strip():
                            parts.append(
                                f"[{fname} \u2192 referenced p.{pc.page_number}]"
                                f"\n{pc.content}"
                            )
                    evidence = "\n\n".join(parts)
                    _loguru_logger.debug(
                        f"SEARCH_WIKI_DEBUG [N5.2] ref_page_gap_fill: "
                        f"pages={_gap_pages}",
                    )
                except Exception:
                    pass

        # --- RGA keyword supplement: fuse keyword hits into tree evidence ---
        if match_objects:
            _ev_len = sum(len(p) for p in parts)
            _rga_budget = max(0, self._FAST_MAX_EVIDENCE_CHARS - _ev_len)
            if _rga_budget > 200:
                hit_lines: List[int] = [
                    m.get("data", {}).get("line_number")
                    for m in match_objects
                    if isinstance(m.get("data", {}).get("line_number"), int)
                ]
                ext = Path(file_path).suffix.lower()
                rga_ctx: Optional[str] = None
                if ext in self._FAST_TEXT_EXTENSIONS and hit_lines:
                    rga_ctx = self._read_context_windows(
                        file_path, hit_lines,
                        window=self._FAST_CONTEXT_WINDOW,
                        max_chars=_rga_budget,
                    )
                else:
                    snippet_parts: List[str] = []
                    snippet_total = 0
                    for m in match_objects:
                        text = m.get("data", {}).get("lines", {}).get("text", "").rstrip()
                        if text and snippet_total + len(text) < _rga_budget:
                            snippet_parts.append(text)
                            snippet_total += len(text)
                    if snippet_parts:
                        rga_ctx = "\n".join(snippet_parts)
                if rga_ctx:
                    parts.append(f"[{fname} \u2192 keyword hits]\n{rga_ctx}")
                    evidence = "\n\n".join(parts)

        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [N6] _navigate_tree_for_evidence result: len={len(evidence) if evidence else 0}")
        await self._logger.info(
            f"[FAST:TreeNav] Extracted {len(parts)} sections, "
            f"{len(evidence)} chars from {fname}"
        )
        return evidence

    async def _retrieve_similar_cluster_evidence(
        self,
        query: str,
        *,
        top_k: int = 2,
        similarity_threshold: float = 0.50,
        max_chars_per_cluster: int = 3000,
        max_snippet_chars: int = 500,
    ) -> Optional[str]:
        """Retrieve evidence from semantically similar knowledge clusters.

        Shared by both FAST and DEEP self-correction paths.  Returns
        concatenated cluster content + snippet evidence, or ``None``
        when no suitable clusters are found.
        """
        if not self.embedding_client or not self.knowledge_storage:
            return None
        try:
            qe = self.embedding_client.encode(query)
            if qe is None:
                return None
            vec = qe.tolist() if hasattr(qe, "tolist") else list(qe)
            hits = await self.knowledge_storage.search_similar_clusters(
                query_embedding=vec,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
            if not hits:
                return None
            parts: List[str] = []
            for h in hits[:top_k]:
                cluster = await self.knowledge_storage.get(h["id"])
                if not cluster or not cluster.content:
                    continue
                parts.append(str(cluster.content)[:max_chars_per_cluster])
                for ev in (cluster.evidences or [])[:3]:
                    for s in (ev.snippets or [])[:2]:
                        parts.append(s[:max_snippet_chars])
            return "\n\n---\n\n".join(parts) if parts else None
        except Exception:
            return None

    async def _fast_self_correct(
        self,
        query: str,
        best_files: Optional[List[Dict[str, Any]]],
        catalog_routed_files: List[str],
        context: SearchContext,
    ) -> Optional[str]:
        """Attempt to gather alternative evidence when the first answer is rejected.

        Four strategies tried in order:
        D) Re-sample the same primary file with expanded parameters.
        A) Tree-navigate a 2nd catalog-routed file not yet tried.
        B) Retrieve semantically similar knowledge cluster evidence.
        C) Tree-navigate the 2nd-best rga file if available.

        Returns alternative evidence string, or None if all strategies fail.
        """
        first_file = best_files[0]["path"] if best_files else ""

        if first_file:
            expanded_tree_ev = await self._navigate_tree_for_evidence(
                first_file, query,
                max_results=self._SELF_CORRECT_EXPANDED_NAV_RESULTS,
            )
            if expanded_tree_ev and len(expanded_tree_ev.strip()) > 50:
                await self._logger.info(
                    "[FAST:SelfCorrect] Strategy D succeeded: "
                    "expanded same-file tree navigation"
                )
                return expanded_tree_ev

        for fp in catalog_routed_files:
            if fp == first_file:
                continue
            tree_ev = await self._navigate_tree_for_evidence(fp, query)
            if tree_ev and len(tree_ev.strip()) > 50:
                context.mark_file_read(fp)
                return tree_ev

        cluster_ev = await self._retrieve_similar_cluster_evidence(query)
        if cluster_ev:
            return cluster_ev

        if best_files and len(best_files) > 1:
            fp2 = best_files[1]["path"]
            tree_ev = await self._navigate_tree_for_evidence(fp2, query)
            if tree_ev and len(tree_ev.strip()) > 50:
                context.mark_file_read(fp2)
                return tree_ev

        return None

    _BRIDGE_MAX_TERMS: int = 2
    """Maximum bridge entities mined from partial evidence per re-search."""

    async def _bridge_research(
        self,
        query: str,
        data_reqs: "DataRequirements",
        initial_retrieval: "RetrievalResult",
        exclude_files: List[str],
        context: "SearchContext",
        paths: Optional[List[str]] = None,
    ) -> Optional["RetrievalResult"]:
        """One posterior-driven corpus-wide re-search for bridge entities.

        Multi-hop questions frequently die in a specific way: the first-hop
        evidence names the entity the answer depends on ("the author is Will
        Self"), but that entity was never part of the initial keyword prior,
        so its own document is never retrieved and synthesis refuses. This
        step mines up to ``_BRIDGE_MAX_TERMS`` such entities from the gathered
        evidence with one LLM call, searches the raw corpus for them, and
        extracts from the newly discovered files. The second-hop evidence is
        merged with the first-hop evidence so synthesis sees both hops. All
        LLM usage stays inside the normal budget accounting.
        """
        evidence = (initial_retrieval.evidence or "").strip()
        if not evidence or not paths:
            return None
        missing = ", ".join(str(dp) for dp in (data_reqs.data_points or [])[:6]) or query
        prompt = (
            "The evidence below is relevant to the question but incomplete.\n"
            f"Question: {query}\n"
            f"Information still needed: {missing}\n\n"
            f"Evidence so far:\n{evidence[:6000]}\n\n"
            "From the evidence, identify up to 2 named entities (person, work, "
            "organization, place) that the answer depends on but whose own "
            "details are NOT present in the evidence. Return ONLY a JSON array "
             'of short search strings, e.g. ["Will Self"]. Return [] if none.'
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            raw = (resp.content or "").strip()
            start, end = raw.find("["), raw.rfind("]")
            terms = json.loads(raw[start:end + 1]) if 0 <= start < end else []
        except Exception as exc:
            await self._logger.warning(f"[DEEP:Bridge] term mining failed: {exc}")
            return None
        terms = [str(t).strip() for t in terms if str(t).strip()][: self._BRIDGE_MAX_TERMS]
        if not terms:
            return None
        await self._logger.info(f"[DEEP:Bridge] re-searching corpus for: {terms}")

        try:
            found = await self._retrieve_by_keywords(terms, paths)
        except Exception as exc:
            await self._logger.warning(f"[DEEP:Bridge] corpus re-search failed: {exc}")
            return None
        excluded = {str(fp) for fp in exclude_files or []}
        new_files = [fp for fp in found if str(fp) not in excluded][: self._AGENTIC_MAX_FILES]
        self._record_context_telemetry(
            context,
            bridge_research_used=True,
            bridge_research_terms=terms,
            bridge_research_files=new_files,
        )
        if not new_files:
            return None

        bridge = await self._agentic_retrieve(query, data_reqs, new_files, context)
        if not bridge.evidence.strip():
            return None
        combined = (
            f"{evidence}\n\n[Bridge evidence: {', '.join(terms)}]\n\n{bridge.evidence}"
        )[: self._AGENTIC_EVIDENCE_MAX_CHARS]
        pages = {fp: sorted(ps) for fp, ps in initial_retrieval.pages_extracted.items()}
        for fp, ps in bridge.pages_extracted.items():
            pages[fp] = sorted(set(pages.get(fp, [])) | set(ps))
        return RetrievalResult(
            evidence=combined,
            pages_extracted=pages,
            is_complete=bridge.is_complete or initial_retrieval.is_complete,
            rounds_used=initial_retrieval.rounds_used + bridge.rounds_used,
        )

    async def _loop_bridge_recover(
        self,
        query: str,
        answer: str,
        data_reqs: "DataRequirements",
        context: "SearchContext",
        paths: Optional[List[str]],
    ) -> str:
        """Loop-path second hop: mine a bridge entity, re-search, re-synthesize.

        The posterior-driven bridge re-search was built for the split path and
        gated behind the disabled legacy flag, so the default loop never ran it,
        which is a leading cause of confident wrong answers on bridge questions
        whose first hop resolved to the wrong entity. This adapter feeds the
        loop's own gathered evidence into the same mechanism and re-synthesizes
        with the existing evidence synthesizer, so no new synthesis logic is
        introduced. The re-searched answer is kept only when the second hop adds
        evidence and yields a valid span; otherwise the loop's answer stands, so
        the step can only add a recovered hop, never blank out a good answer.
        """
        if not paths:
            return answer
        evidence = self._loop_evidence_text(context)
        if not evidence.strip():
            return answer
        seed = RetrievalResult(
            evidence=evidence, pages_extracted={}, is_complete=False, rounds_used=0,
        )
        exclude = [str(fp) for fp in (getattr(context, "read_file_ids", set()) or set())]
        try:
            bridge_rr = await self._bridge_research(
                query, data_reqs, seed, exclude, context, paths,
            )
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.7] loop bridge re-search failed: {exc}")
            return answer
        if bridge_rr is None or not (bridge_rr.evidence or "").strip():
            return answer
        candidate = await self._forced_guess_from_evidence(
            query, bridge_rr.evidence, data_reqs, context,
        )
        if (
            not candidate
            or self._is_no_answer_value(candidate)
            or self._is_reserved_answer_span(candidate)
            or self._is_rescuable_refusal(candidate)
        ):
            return answer
        before = self._extract_answer_span(answer) or ""
        if candidate.strip() == before.strip():
            return answer
        self._record_context_telemetry(
            context,
            loop_bridge_recovered=True,
            loop_bridge_before=before[:200],
            loop_bridge_after=candidate[:200],
        )
        await self._logger.info(
            f"[Phase 4.7] loop bridge recover: {before[:50]!r} -> {candidate[:50]!r}"
        )
        return self._replace_answer_span(answer, candidate)

    async def _deep_agentic_self_correct(
        self,
        query: str,
        data_reqs: "DataRequirements",
        initial_retrieval: "RetrievalResult",
        merged_files: List[str],
        target_files: List[str],
        context: "SearchContext",
        paths: Optional[List[str]] = None,
    ) -> Optional["RetrievalResult"]:
        """Recover evidence when DEEP synthesis is rejected.

        Strategies (tried in order, first success short-circuits):

        S0 — Bridge re-search: when the gathered evidence names a bridge
             entity the query depends on but never retrieved (the classic
             multi-hop second hop), derive that entity from the evidence and
             run one corpus-wide keyword search for it, then extract from the
             newly discovered files. Selection stays posterior-driven: the
             extra oracle calls are only spent once the posterior says the
             evidence is incomplete.
        S1 — Expand candidate files: run agentic retrieval on files
             ranked below the initial ``target_files`` cut-off.
        S2 — Broaden page extraction on the same target files by
             re-running page selection with already-fetched pages
             excluded and doubled budget.
        S3 — Pull evidence from semantically similar knowledge
             clusters (shared with FAST via
             ``_retrieve_similar_cluster_evidence``).
        S4 — Tree-navigated evidence on tree-indexed files from the
             broader merged list (compile-dependent; skipped when no
             tree cache exists).
        """
        _min_evidence_len = 100

        # S0: bridge re-search over the whole corpus for a second-hop entity
        bridge_retrieval = await self._bridge_research(
            query, data_reqs, initial_retrieval, target_files, context, paths,
        )
        if bridge_retrieval is not None and len(bridge_retrieval.evidence.strip()) >= _min_evidence_len:
            await self._logger.info(
                "[DEEP:SelfCorrect] S0 succeeded: bridge re-search"
            )
            return bridge_retrieval

        # S1: try next-ranked files not in the initial target set
        target_set = set(target_files)
        extra_files = [fp for fp in merged_files if fp not in target_set]
        if extra_files:
            extra_targets = extra_files[: self._AGENTIC_MAX_FILES]
            await self._logger.info(
                f"[DEEP:SelfCorrect] S1: expanding to {len(extra_targets)} "
                f"additional files"
            )
            alt_retrieval = await self._agentic_retrieve(
                query, data_reqs, extra_targets, context,
            )
            if len(alt_retrieval.evidence.strip()) >= _min_evidence_len:
                await self._logger.info(
                    "[DEEP:SelfCorrect] S1 succeeded: alternative files"
                )
                return alt_retrieval

        # S2: broader page extraction on original targets
        already_fetched = initial_retrieval.pages_extracted
        if any(already_fetched.values()):
            await self._logger.info("[DEEP:SelfCorrect] S2: expanding pages")
            broader_reqs = DataRequirements(
                data_points=data_reqs.data_points,
                likely_sources=data_reqs.likely_sources,
                formula=data_reqs.formula,
                time_period=data_reqs.time_period,
                intent=data_reqs.intent,
            )
            broader = await self._agentic_retrieve(
                query, broader_reqs, target_files, context,
            )
            combined_ev = (
                initial_retrieval.evidence + "\n\n" + broader.evidence
            ).strip()
            if len(combined_ev) > len(initial_retrieval.evidence) + _min_evidence_len:
                await self._logger.info(
                    "[DEEP:SelfCorrect] S2 succeeded: broadened pages"
                )
                merged_pages: Dict[str, list] = {}
                for src in (initial_retrieval, broader):
                    for fp, pages in src.pages_extracted.items():
                        merged_pages.setdefault(fp, [])
                        merged_pages[fp] = sorted(
                            set(merged_pages[fp]) | set(pages)
                        )
                return RetrievalResult(
                    evidence=combined_ev[: self._AGENTIC_EVIDENCE_MAX_CHARS],
                    pages_extracted=merged_pages,
                    is_complete=broader.is_complete,
                    rounds_used=(
                        initial_retrieval.rounds_used + broader.rounds_used
                    ),
                )

        # S3: knowledge-cluster semantic retrieval
        await self._logger.info("[DEEP:SelfCorrect] S3: knowledge clusters")
        cluster_ev = await self._retrieve_similar_cluster_evidence(query)
        if cluster_ev and len(cluster_ev.strip()) >= _min_evidence_len:
            await self._logger.info(
                "[DEEP:SelfCorrect] S3 succeeded: knowledge cluster"
            )
            return RetrievalResult(
                evidence=cluster_ev[: self._AGENTIC_EVIDENCE_MAX_CHARS],
                pages_extracted={},
                is_complete=False,
                rounds_used=0,
            )

        # S4: tree navigation on broader file set
        indexer = self._get_tree_indexer()
        if indexer is not None:
            tree_candidates = [
                fp for fp in merged_files
                if fp not in target_set and indexer.has_tree(fp)
            ]
            for fp in tree_candidates[:2]:
                await self._logger.info(
                    f"[DEEP:SelfCorrect] S4: tree nav on {Path(fp).name}"
                )
                tree_ev = await self._navigate_tree_for_evidence(fp, query)
                if tree_ev and len(tree_ev.strip()) >= _min_evidence_len:
                    await self._logger.info(
                        "[DEEP:SelfCorrect] S4 succeeded: tree navigation"
                    )
                    return RetrievalResult(
                        evidence=tree_ev[: self._AGENTIC_EVIDENCE_MAX_CHARS],
                        pages_extracted={},
                        is_complete=False,
                        rounds_used=0,
                    )

        # S5: bounded free-exploration ReAct fallback (corpus-wide discovery)
        if _REACT_EXPLORE_FALLBACK:
            await self._logger.info("[DEEP:SelfCorrect] S5: ReAct exploration")
            explored = await self._react_explore_files(query, paths, context)
            explored = [fp for fp in explored if fp not in target_set]
            if explored:
                react_retrieval = await self._agentic_retrieve(
                    query, data_reqs, explored[: self._AGENTIC_MAX_FILES], context,
                )
                if len(react_retrieval.evidence.strip()) >= _min_evidence_len:
                    await self._logger.info(
                        "[DEEP:SelfCorrect] S5 succeeded: ReAct exploration"
                    )
                    self._record_context_telemetry(
                        context,
                        react_explore_fallback_used=True,
                        react_explore_files=explored[:10],
                    )
                    return react_retrieval

        await self._logger.info(
            "[DEEP:SelfCorrect] All strategies exhausted"
        )
        return None

    async def _react_explore_files(
        self,
        query: str,
        paths: Optional[List[str]],
        context: "SearchContext",
        *,
        max_loops: int = 6,
    ) -> List[str]:
        """Discover candidate files through a bounded free-exploration session.

        S0–S4 all reason over files the pipeline has *already* shortlisted, so
        they cannot recover when Phase 2 shortlisted nothing at all. This
        fallback hands the query to the ReAct loop, whose LLM-driven query
        reformulation can find files that a single literal keyword pass misses.

        Only the *file discovery* is delegated: the returned paths are fed back
        through the DEEP extraction chain so evidence provenance, page-level
        traces and telemetry stay owned by the DEEP pipeline.

        Returns:
            Discovered file paths (possibly empty), capped for downstream use.
        """
        from sirchmunk.agentic.react_agent import ReActAgent

        search_paths = list(paths or [])
        if not search_paths:
            return []

        registry = self._ensure_tool_registry(search_paths, enable_dir_scan=True)
        agent = ReActAgent(
            llm=self.llm,
            tool_registry=registry,
            max_loops=max_loops,
            max_token_budget=max(8_000, context.budget_remaining),
            log_callback=self._log_callback,
        )
        relaxed = self._relax_keywords([], query)
        try:
            _answer, react_ctx = await agent.run(
                query, initial_keywords=relaxed[:5] or None,
            )
        except Exception as exc:
            await self._logger.warning(
                f"[DEEP:SelfCorrect] S5 ReAct exploration failed: {exc}"
            )
            return []

        # Charge the exploration's LLM spend to the DEEP session budget.
        for usage in react_ctx.llm_usages:
            if isinstance(usage, dict):
                total = usage.get("total_tokens", 0) or (
                    usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                )
                context.add_llm_tokens(total, usage=usage)

        discovered: List[str] = []
        for log_entry in react_ctx.retrieval_logs:
            for fp in log_entry.metadata.get("files_discovered", []) or []:
                if fp not in discovered:
                    discovered.append(fp)
        for fp in react_ctx.read_file_ids:
            if fp not in discovered:
                discovered.append(fp)

        await self._logger.info(
            f"[DEEP:SelfCorrect] S5 exploration discovered {len(discovered)} files"
        )
        return discovered[: self._AGENTIC_MAX_FILES]

    @staticmethod
    def _parse_fast_json(text: str) -> Dict[str, Any]:
        """Extract JSON from the FAST query analysis LLM response."""
        text = text.strip()
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass
        cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, TypeError):
            pass
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except (json.JSONDecodeError, TypeError):
                pass
        return {}

    # ------------------------------------------------------------------
    # Phase 1 probes (each designed to run concurrently)
    # ------------------------------------------------------------------

    @staticmethod
    def _query_intelligence_data_requirements(
        qi: QueryIntelligence,
    ) -> DataRequirements:
        """Project merged query intelligence onto the legacy requirements type."""
        return DataRequirements(
            data_points=qi.data_points,
            likely_sources=qi.likely_sources,
            formula=qi.formula,
            time_period=qi.time_period,
            intent=qi.intent,
            expected_answer_type=qi.expected_answer_type,
            target_slot=qi.target_slot,
            answer_constraints=qi.answer_constraints,
            hop_type=qi.hop_type,
        )

    async def _build_query_intelligence(self, query: str) -> QueryIntelligence:
        """Analyze *query* once for every retrieval path.

        This merged call replaces the legacy keyword, intent, and data-
        requirement calls while also producing multi-query reformulations,
        entities, concepts, and document-structure hypotheses.  A complete
        fallback to the legacy analyzers keeps the DEEP path operational when
        the model returns malformed JSON or omits required fields.
        """

        def _strings(value: Any, *, limit: int = 8) -> List[str]:
            if not isinstance(value, list):
                return []
            result: List[str] = []
            for item in value:
                text = str(item).strip()
                if text and text not in result:
                    result.append(text)
                if len(result) >= limit:
                    break
            return result

        def _weighted_map(value: Any) -> Dict[str, float]:
            if not isinstance(value, dict):
                return {}
            result: Dict[str, float] = {}
            for raw_term, raw_weight in value.items():
                term = str(raw_term).strip()
                if not term:
                    continue
                try:
                    weight = max(0.0, min(10.0, float(raw_weight)))
                except (TypeError, ValueError):
                    weight = 5.0
                result[term] = weight
            return result

        try:
            response = await self.llm.achat(
                messages=[{
                    "role": "user",
                    "content": QUERY_INTELLIGENCE_PROMPT.format(query=query),
                }],
                stream=False,
            )
            self.llm_usages.append(response.usage)
            data = self._extract_json_object((response.content or "").strip())
            if not data:
                raise ValueError("query intelligence response contained no JSON object")

            level1 = _weighted_map(data.get("keywords_level1"))
            level2 = _weighted_map(data.get("keywords_level2"))
            alternatives = _weighted_map(data.get("keywords_alt"))
            if not level1 and not level2 and not alternatives:
                raise ValueError("query intelligence response contained no keywords")

            # Compound phrases lead the ordered mapping so exact rga searches
            # run before atomic recall terms, matching the legacy behavior.
            keywords: Dict[str, float] = {}
            for source in (level1, level2):
                for term, weight in source.items():
                    keywords.setdefault(term, weight)

            intent = str(data.get("intent") or "lookup").lower()
            if intent not in self._VALID_INTENTS:
                intent = "lookup"
            complexity = str(data.get("complexity") or "simple").lower()
            if complexity not in self._VALID_COMPLEXITIES:
                complexity = self._classify_query_complexity(query)
            hop_type = str(data.get("hop_type") or "").lower()
            if hop_type not in {"single", "bridge", "comparison"}:
                hop_type = self._detect_hop_type(query)
            if not _SEARCH_DEPTH_ENHANCEMENT:
                hop_type = "single"

            doc_type = str(data.get("expected_doc_type") or "general").lower()
            if doc_type not in {"wiki", "article", "report", "code", "data", "general"}:
                doc_type = "general"
            location_hint = str(data.get("location_hint") or "any").lower()
            if location_hint not in {"heading", "table", "body", "beginning", "any"}:
                location_hint = "any"
            try:
                multi_source_score = max(
                    0.0, min(1.0, float(data.get("multi_source_score") or 0.0))
                )
            except (TypeError, ValueError):
                multi_source_score = 0.0

            qi = QueryIntelligence(
                keywords=keywords,
                alt_keywords=alternatives,
                intent=intent,
                complexity=complexity,
                data_points=_strings(data.get("data_points"), limit=8) or [query],
                likely_sources=_strings(data.get("likely_sources"), limit=8),
                formula=(str(data["formula"]).strip() if data.get("formula") else None),
                time_period=(
                    str(data["time_period"]).strip() if data.get("time_period") else None
                ),
                expected_answer_type=str(data.get("expected_answer_type") or ""),
                target_slot=str(data.get("target_slot") or ""),
                answer_constraints=_strings(data.get("answer_constraints"), limit=8),
                hop_type=hop_type,
                reformulations=_strings(data.get("reformulations"), limit=5),
                entities=_strings(data.get("entities"), limit=8),
                concepts=_strings(data.get("concepts"), limit=8),
                expected_doc_type=doc_type,
                expected_sections=_strings(data.get("expected_sections"), limit=10),
                location_hint=location_hint,
                multi_source_score=multi_source_score,
            )
            self._multi_source_intent = multi_source_score
            await self._logger.info(
                "[QueryIntelligence] "
                f"keywords={len(qi.keywords)}, reformulations={len(qi.reformulations)}, "
                f"entities={len(qi.entities)}, hop={qi.hop_type}, doc_type={doc_type}"
            )
            return qi
        except Exception as exc:
            await self._logger.warning(
                f"[QueryIntelligence] merged analysis failed ({exc}); using legacy fallback"
            )

        # Legacy analyzers are independent and can recover concurrently.
        kw_result, analysis_result = await asyncio.gather(
            self._probe_keywords(query),
            self._analyze_query_for_retrieval(query),
            return_exceptions=True,
        )
        if isinstance(kw_result, Exception):
            keyword_map, _ = {}, []
        else:
            keyword_map, _ = kw_result
        if isinstance(analysis_result, Exception):
            complexity = self._classify_query_complexity(query)
            intent = "computation" if complexity != "simple" else "lookup"
            reqs = DataRequirements(
                data_points=[query], likely_sources=[], formula=None,
                time_period=None, intent=intent,
                hop_type=self._detect_hop_type(query) if _SEARCH_DEPTH_ENHANCEMENT else "single",
            )
        else:
            complexity, intent, reqs = analysis_result
        return QueryIntelligence(
            keywords=dict(keyword_map),
            intent=intent,
            complexity=complexity,
            data_points=reqs.data_points,
            likely_sources=reqs.likely_sources,
            formula=reqs.formula,
            time_period=reqs.time_period,
            expected_answer_type=reqs.expected_answer_type,
            target_slot=reqs.target_slot,
            answer_constraints=reqs.answer_constraints,
            hop_type=reqs.hop_type,
            reformulations=[query],
            entities=[],
            concepts=[],
        )

    @staticmethod
    def _expand_keywords_from_reformulations(
        qi: QueryIntelligence,
        *,
        max_terms: int = 32,
    ) -> Dict[str, float]:
        """Expand the search prior from entities, concepts and reformulations.

        This step is deterministic and indexless.  Ordered insertion preserves
        the priority of original compound phrases, then entity phrases,
        concepts, and finally broad reformulation tokens.
        """
        expanded: Dict[str, float] = dict(qi.keywords)
        for term, weight in qi.alt_keywords.items():
            expanded.setdefault(term, weight)
        for entity in qi.entities:
            expanded.setdefault(entity, 9.0)
        for concept in qi.concepts:
            expanded.setdefault(concept, 6.0)

        for reformulation in qi.reformulations:
            tokens = re.findall(
                r"[a-zA-Z0-9][a-zA-Z0-9_\-]{2,}|[\u4e00-\u9fff]{2,}",
                reformulation,
            )
            for token in tokens:
                cleaned = token.strip()
                if cleaned.lower() in _STOP_WORDS:
                    continue
                expanded.setdefault(cleaned, 5.0)
                if len(expanded) >= max_terms:
                    return expanded
        return dict(list(expanded.items())[:max_terms])

    async def _probe_multi_query_matches(
        self,
        qi: QueryIntelligence,
        expanded_keywords: List[str],
        paths: List[str],
        *,
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> Tuple[
        List[str], Dict[str, List[str]], Dict[str, float], Dict[str, Dict[str, Any]],
    ]:
        """Path A: search three query views with at most three rga processes.

        Each group is escaped and submitted as one regex alternation.  This
        avoids the legacy one-subprocess-per-keyword fan-out while preserving
        independent evidence from original terms, concepts, and reformulations.
        """
        entity_keys = {entity.lower() for entity in qi.entities}
        base_terms = [
            term for term in dict.fromkeys([
                *qi.keywords.keys(), *qi.alt_keywords.keys(),
            ])
            if term.lower() not in entity_keys
        ][:12]
        concept_terms = list(dict.fromkeys(qi.concepts))[:8]
        reserved = {
            term.lower() for term in base_terms + concept_terms + qi.entities
        }
        broad_terms = [
            term for term in expanded_keywords
            if term.lower() not in reserved
        ][:12]
        groups = [
            (1.0, base_terms),
            (0.7, concept_terms),
            (0.5, broad_terms),
        ]

        async def _search_group(terms: List[str]) -> List[Dict[str, Any]]:
            if not terms:
                return []
            escaped = [re.escape(term) for term in terms if term]
            if not escaped:
                return []
            raw = await self.grep_retriever.retrieve(
                terms=escaped,
                path=paths,
                logic="or",
                case_sensitive=False,
                literal=False,
                regex=True,
                max_depth=max_depth if max_depth is not None else 5,
                include=include,
                exclude=exclude,
                rank=False,
            )
            return self.grep_retriever.merge_results(raw, limit=10)

        grouped_results = await asyncio.gather(
            *[_search_group(terms) for _weight, terms in groups],
            return_exceptions=True,
        )
        scores: Dict[str, float] = {}
        snippets: Dict[str, List[str]] = {}
        first_seen: Dict[str, int] = {}
        file_groups: Dict[str, Set[int]] = {}
        file_terms: Dict[str, Set[str]] = {}
        term_documents: Dict[str, Set[str]] = {}
        file_match_counts: Dict[str, int] = {}
        file_backends: Dict[str, Set[str]] = {}
        file_search_ms: Dict[str, float] = {}
        file_fallback_reasons: Dict[str, Set[str]] = {}
        active_groups = [terms for _weight, terms in groups if terms]
        normalized_terms = {
            term.lower(): term
            for terms in active_groups for term in terms if term
        }
        for group_index, ((weight, _terms), results) in enumerate(
            zip(groups, grouped_results)
        ):
            if isinstance(results, Exception):
                await self._logger.warning(
                    f"[Retrieve:MultiQuery] group {group_index} failed: {results}"
                )
                continue
            for item in results:
                file_path = str(item.get("path") or "")
                if not file_path:
                    continue
                first_seen.setdefault(file_path, len(first_seen))
                total_matches = max(1, int(item.get("total_matches") or 1))
                scores[file_path] = scores.get(file_path, 0.0) + weight * (
                    1.0 + math.log1p(total_matches)
                )
                file_match_counts[file_path] = (
                    file_match_counts.get(file_path, 0) + total_matches
                )
                file_groups.setdefault(file_path, set()).add(group_index)
                bucket = snippets.setdefault(file_path, [])
                item_matches = [
                    match for match in item.get("matches", [])
                    if isinstance(match, dict)
                ]
                for match in item_matches:
                    file_backends.setdefault(file_path, set()).add(
                        str(match.get("_search_backend", "rga"))
                    )
                    file_search_ms[file_path] = max(
                        file_search_ms.get(file_path, 0.0),
                        float(match.get("_search_elapsed_ms", 0.0) or 0.0),
                    )
                    if match.get("_fallback_reason"):
                        file_fallback_reasons.setdefault(file_path, set()).add(
                            str(match["_fallback_reason"])
                        )
                item_lines = [str(line) for line in item.get("lines", [])[:10]]
                joined = "\n".join(item_lines).lower()
                matched_terms = {
                    normalized for normalized in normalized_terms
                    if normalized in joined
                }
                file_terms.setdefault(file_path, set()).update(matched_terms)
                for term in matched_terms:
                    term_documents.setdefault(term, set()).add(file_path)
                for line in item_lines[:5]:
                    text = str(line).strip()
                    if text and text not in bucket:
                        bucket.append(text)

        use_v2 = os.getenv(
            "LENS_LEXICAL_CONFIDENCE_VERSION", "v2",
        ).strip().lower() == "v2"
        confidences: Dict[str, float] = {}
        feature_telemetry: Dict[str, Dict[str, Any]] = {}
        candidate_count = max(len(scores), 1)
        active_group_count = max(len(active_groups), 1)
        all_term_count = max(len(normalized_terms), 1)
        base_compounds = [
            term.lower() for term in base_terms
            if " " in term.strip() or "-" in term.strip()
        ]
        for file_path, raw_score in scores.items():
            matched = file_terms.get(file_path, set())
            rarity_values = [
                math.log((candidate_count + 1) / (len(term_documents.get(term, set())) + 1))
                / max(math.log(candidate_count + 1), 1e-9)
                for term in matched
            ]
            features = LexicalConfidenceFeatures(
                term_coverage=len(matched) / all_term_count,
                group_coverage=len(file_groups.get(file_path, set())) / active_group_count,
                rarity=(statistics.mean(rarity_values) if rarity_values else 0.0),
                density=min(
                    1.0,
                    math.log1p(file_match_counts.get(file_path, 0)) / math.log(11),
                ),
                exact_phrase=any(
                    phrase in "\n".join(snippets.get(file_path, [])).lower()
                    for phrase in base_compounds
                ),
            )
            confidence = (
                calibrate_lexical_features(features)
                if use_v2 else round(calibrate_match_score(raw_score), 4)
            )
            confidences[file_path] = confidence
            feature_telemetry[file_path] = {
                "term_coverage": round(features.term_coverage, 4),
                "group_coverage": round(features.group_coverage, 4),
                "rarity": round(features.rarity, 4),
                "density": round(features.density, 4),
                "exact_phrase": features.exact_phrase,
                "confidence": confidence,
                "search_backends": sorted(file_backends.get(file_path, set())),
                "search_elapsed_ms": round(file_search_ms.get(file_path, 0.0), 3),
                "fallback_reasons": sorted(
                    file_fallback_reasons.get(file_path, set())
                ),
            }
        ranked = sorted(
            scores,
            key=lambda path: (
                -confidences.get(path, 0.0),
                -scores[path],
                first_seen.get(path, 0),
            ),
        )
        await self._logger.info(
            f"[Retrieve:MultiQuery] {len(ranked)} files from "
            f"{sum(1 for _weight, terms in groups if terms)} batched rga groups"
        )
        return ranked[:60], snippets, confidences, {
            path: feature_telemetry[path] for path in ranked[:20]
        }

    async def _probe_entity_phrases(
        self,
        entities: List[str],
        paths: List[str],
        *,
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> Tuple[List[str], Dict[str, List[str]], Dict[str, float]]:
        """Path B: exact-phrase retrieval for named entities.

        ``KeywordSearchTool`` already uses one literal ``rga -F`` invocation
        per term, so this dedicated path preserves exact multi-word entity
        boundaries and remains independent of broad reformulation terms.
        """
        phrases: List[str] = []
        for entity in entities:
            normalized = str(entity).strip()
            if len(normalized) >= 3 and normalized not in phrases:
                phrases.append(normalized)
        if not phrases:
            return [], {}, {}
        files, snippets = await self._probe_keyword_matches(
            phrases[:8],
            paths,
            max_depth=max_depth,
            include=include,
            exclude=exclude,
        )
        normalized_phrases = [phrase.lower() for phrase in phrases[:8]]
        confidences: Dict[str, float] = {}
        for file_path in files:
            evidence = " ".join(snippets.get(file_path, [])).lower()
            matched = sum(1 for phrase in normalized_phrases if phrase in evidence)
            coverage = matched / max(len(normalized_phrases), 1)
            # Exact phrases are high-precision; a unique full-entity hit may
            # dominate through the explicit unique_exact_entity policy.
            confidences[file_path] = round(
                min(0.95, 0.55 + 0.4 * coverage), 4,
            )
        await self._logger.info(
            f"[Retrieve:EntityPhrase] {len(files)} files for {len(phrases[:8])} entities"
        )
        return files, snippets, confidences

    @staticmethod
    def _structure_probe_tokens(text: str) -> Set[str]:
        """Normalize text into multilingual structure-matching tokens."""
        tokens: Set[str] = set()
        for token in re.findall(
            r"[a-zA-Z0-9][a-zA-Z0-9_\-]{1,}|[\u4e00-\u9fff]{2,}",
            text or "",
        ):
            normalized = token.lower()
            if normalized in _STOP_WORDS:
                continue
            tokens.add(normalized)
            if re.fullmatch(r"[\u4e00-\u9fff]{3,}", normalized):
                for width in (2, 3):
                    tokens.update(
                        normalized[index:index + width]
                        for index in range(len(normalized) - width + 1)
                    )
        return tokens

    async def _structure_guided_probe(
        self,
        qi: QueryIntelligence,
        artifacts: Optional[CompileArtifacts],
        scope: "_PathScope",
    ) -> List[Tuple[str, float, List[Tuple[int, int]]]]:
        """Path C: rank compiled files by local tree/TOC structure signals.

        No LLM is used.  Expected section names are matched against node titles
        using token Jaccard overlap, while query entities/concepts are matched
        against titles and summaries.  Character ranges from the best nodes are
        returned as evidence-sampling anchors.
        """
        if artifacts is None or not artifacts.tree_available_paths:
            return []
        indexer = artifacts.tree_indexer or self._get_tree_indexer()
        if indexer is None:
            return []

        section_tokens = [
            self._structure_probe_tokens(section)
            for section in qi.expected_sections
            if section
        ]
        entity_terms = [
            term.lower().strip() for term in qi.entities if str(term).strip()
        ]
        concept_terms = [
            term.lower().strip() for term in qi.concepts if str(term).strip()
        ]
        semantic_terms = entity_terms + concept_terms
        if not section_tokens and not semantic_terms:
            return []

        # Bound tree loads for large corpora.  Catalog summaries and paths form
        # a cheap first-stage shortlist; the full node walk only runs for the
        # most plausible trees.  If metadata has no overlap, retain a bounded
        # deterministic sample so structure discovery never disappears.
        hint_tokens = set().union(*section_tokens) if section_tokens else set()
        hint_tokens.update(self._structure_probe_tokens(" ".join(semantic_terms)))
        candidate_scores: List[Tuple[float, str]] = []
        scoped_paths = sorted(
            file_path
            for file_path in artifacts.tree_available_paths
            if scope.contains(file_path)
        )
        for file_path in scoped_paths:
            catalog_entry = artifacts.catalog_map.get(file_path, {})
            metadata = " ".join([
                file_path,
                str(catalog_entry.get("name", "")),
                str(catalog_entry.get("summary", "")),
            ])
            metadata_tokens = self._structure_probe_tokens(metadata)
            overlap = len(hint_tokens & metadata_tokens)
            substring_hits = sum(
                1 for term in semantic_terms if term in metadata.lower()
            )
            candidate_scores.append((overlap + 0.5 * substring_hits, file_path))
        candidate_scores.sort(key=lambda item: (-item[0], item[1]))
        positive = [item[1] for item in candidate_scores if item[0] > 0]
        candidate_paths = (
            positive[: self._TREE_CACHE_SCAN_LIMIT]
            if positive else scoped_paths[: self._TREE_CACHE_SCAN_LIMIT]
        )

        results: List[Tuple[str, float, List[Tuple[int, int]]]] = []
        for file_path in candidate_paths:
            try:
                tree = indexer.load_tree(file_path)
            except Exception:
                continue
            if tree is None or tree.root is None:
                continue

            scored_nodes: List[Tuple[float, Tuple[int, int]]] = []
            stack = [tree.root]
            while stack:
                node = stack.pop()
                stack.extend(getattr(node, "children", []) or [])
                title = str(getattr(node, "title", "") or "")
                summary = str(getattr(node, "summary", "") or "")
                node_tokens = self._structure_probe_tokens(title)

                section_score = 0.0
                for expected in section_tokens:
                    union = node_tokens | expected
                    if union:
                        section_score = max(
                            section_score, len(node_tokens & expected) / len(union)
                        )

                haystack = f"{title}\n{summary}".lower()
                term_hits = sum(1 for term in semantic_terms if term in haystack)
                entity_hits = sum(1 for term in entity_terms if term in haystack)
                semantic_score = term_hits / max(len(semantic_terms), 1)
                type_bonus = 0.0
                if qi.location_hint == "table" and (
                    getattr(node, "content_type", "text") == "table"
                    or getattr(node, "table_count", 0) > 0
                ):
                    type_bonus = 0.2
                score = 0.65 * section_score + 0.35 * semantic_score
                if entity_hits:
                    score = max(score, 0.75)
                score = min(1.0, score + type_bonus)

                raw_range = getattr(node, "char_range", None)
                if score >= 0.15 and raw_range and len(raw_range) == 2:
                    start, end = int(raw_range[0]), int(raw_range[1])
                    if end > start >= 0:
                        scored_nodes.append((score, (start, end)))

            if not scored_nodes:
                continue
            scored_nodes.sort(key=lambda item: item[0], reverse=True)
            anchors = [item[1] for item in scored_nodes[:4]]
            file_score = min(
                1.0,
                scored_nodes[0][0] + 0.05 * min(len(scored_nodes) - 1, 4),
            )
            results.append((file_path, round(file_score, 4), anchors))

        results.sort(key=lambda item: item[1], reverse=True)
        await self._logger.info(
            f"[Probe:Structure] matched {len(results)} tree-indexed files"
        )
        return results

    async def _probe_corpus_topic_map(
        self,
        qi: QueryIntelligence,
        artifacts: Optional[CompileArtifacts],
        scope: "_PathScope",
    ) -> List[Tuple[str, float]]:
        """Path E: discover files through cross-document section topics."""
        if artifacts is None or artifacts.topic_map is None:
            return []
        terms = qi.entities + qi.concepts + qi.expected_sections
        if not terms:
            return []
        try:
            ranked = artifacts.topic_map.search(terms, top_k=30)
        except Exception:
            return []
        scoped = [item for item in ranked if scope.contains(item[0])]
        await self._logger.info(
            f"[Probe:CorpusTopicMap] matched {len(scoped)} files"
        )
        return scoped

    @staticmethod
    def _fuse_retrieval_results(
        keyword_results: List[str],
        phrase_results: List[str],
        structure_results: List[Tuple[str, float, List[Tuple[int, int]]]],
        directory_results: List[Tuple[str, float]],
        existing_results: List[str],
        *,
        rrf_k: int = 60,
    ) -> Tuple[List[str], Dict[str, float]]:
        """Fuse independent retrieval rankings with weighted RRF.

        RRF is robust to incomparable raw score scales and lets an exact entity
        hit, a structural match, and a broad lexical hit reinforce one another
        without a learned ranker or persistent index.
        """
        rankings: List[Tuple[float, List[str]]] = [
            (1.0, keyword_results),
            (1.2, phrase_results),
            (0.8, [item[0] for item in structure_results]),
            (0.5, [item[0] for item in directory_results]),
            (0.7, existing_results),
        ]
        scores: Dict[str, float] = {}
        first_seen: Dict[str, int] = {}
        ordinal = 0
        for weight, ranking in rankings:
            seen_in_path: Set[str] = set()
            path_rank = 0
            for file_path in ranking:
                if not file_path or file_path in seen_in_path:
                    continue
                seen_in_path.add(file_path)
                path_rank += 1
                if file_path not in first_seen:
                    first_seen[file_path] = ordinal
                    ordinal += 1
                scores[file_path] = scores.get(file_path, 0.0) + (
                    weight / (rrf_k + path_rank)
                )

        ranked = sorted(
            scores,
            key=lambda path: (-scores[path], first_seen.get(path, 0)),
        )
        return ranked, {
            path: round(scores[path], 8)
            for path in ranked[:50]
        }

    async def _probe_keywords(
        self, query: str,
    ) -> Tuple[Dict[str, float], List[str]]:
        """Extract multi-level keywords from the query via LLM.

        Also extracts cross-lingual alternative keywords from the
        ``<KEYWORDS_ALT>`` block and merges them into the result list.

        Additionally synthesises rga-friendly compound phrases from
        Level 1 keywords so that downstream ``_retrieve_by_keywords``
        tries exact multi-word matches before falling back to atomic
        terms (mirrors the strategy used by FAST mode).

        Returns:
            Tuple of (keyword_idf_dict, keyword_list).
        """
        await self._logger.info("[Probe:Keywords] Extracting keywords...")
        dynamic_prompt = generate_keyword_extraction_prompt(num_levels=2)
        keyword_prompt = dynamic_prompt.replace(KEYWORD_QUERY_PLACEHOLDER, query)
        kw_response = await self.llm.achat(
            messages=[{"role": "user", "content": keyword_prompt}],
            stream=False,
        )
        self.llm_usages.append(kw_response.usage)

        # --- Piggyback: extract multi-source intent from the same LLM response ---
        _piggyback_intent = self._extract_multi_source_intent(kw_response.content)
        if _piggyback_intent is not None:
            self._multi_source_intent = _piggyback_intent

        keyword_sets = self._extract_and_validate_multi_level_keywords(
            kw_response.content, num_levels=2,
        )

        alt_keywords = self._extract_alt_keywords(kw_response.content)
        if alt_keywords:
            await self._logger.info(f"[Probe:Keywords] Cross-lingual alt: {list(alt_keywords.keys())}")

        for kw_set in keyword_sets:
            if kw_set:
                merged = {**kw_set, **alt_keywords}
                # Synthesise rga-friendly compound phrases: promote
                # multi-word Level-1 keywords to the front with boosted
                # IDF so _retrieve_by_keywords tries them first as exact
                # phrases (similar to FAST's primary/fallback strategy).
                compound_phrases: Dict[str, float] = {}
                atomic_terms: Dict[str, float] = {}
                for kw, idf in merged.items():
                    if " " in kw.strip() and len(kw.split()) >= 2:
                        compound_phrases[kw] = max(idf, 7.0)
                    else:
                        atomic_terms[kw] = idf
                # Compounds first, then atomics — preserves ordering for
                # _retrieve_by_keywords which iterates keywords in order.
                ordered = {**compound_phrases, **atomic_terms}
                kw_list = list(ordered.keys())
                await self._logger.info(
                    f"[Probe:Keywords] Extracted: {kw_list} "
                    f"(compounds={len(compound_phrases)})"
                )
                return ordered, kw_list

        if alt_keywords:
            return alt_keywords, list(alt_keywords.keys())

        return {}, []

    @staticmethod
    def _has_directory_paths(paths: List[str]) -> bool:
        """Return True if any element in *paths* is a directory."""
        return any(Path(p).is_dir() for p in paths)

    @staticmethod
    @guard_source("paths")
    def _resolve_file_hints(
        paths: List[str],
        file_hints: List[str],
        max_depth: int = 8,
    ) -> List[str]:
        """Resolve file_hints (filenames) to absolute paths under *paths*.

        Lightweight name-only search: no metadata extraction. Used when the
        user clearly asks for a specific document (e.g. "summarize foo.pdf")
        so we can skip full dir scan + LLM rank.

        Returns:
            List of absolute path strings that match any hint (deduplicated,
            order preserved). Empty if no matches.
        """
        if not file_hints:
            return []

        hints = [h.strip() for h in file_hints if (h and isinstance(h, str))]
        if not hints:
            return []

        def _name_matches(name: str, hint: str) -> bool:
            name_n = name.strip()
            hint_n = hint.strip()
            if not hint_n:
                return False
            if name_n == hint_n:
                return True
            if hint_n.lower() in name_n.lower():
                return True
            if Path(name_n).stem == Path(hint_n).stem:
                return True
            return False

        seen: set = set()
        out: List[str] = []

        def walk_dir(d: Path, depth: int) -> None:
            if depth > max_depth or len(out) >= 20:
                return
            try:
                for entry in sorted(d.iterdir(), key=lambda p: p.name):
                    if len(out) >= 20:
                        return
                    if entry.name.startswith(".") or not source_allowed(entry):
                        continue
                    if entry.is_file():
                        for hint in hints:
                            if _name_matches(entry.name, hint):
                                resolved = str(entry.resolve())
                                if resolved not in seen:
                                    seen.add(resolved)
                                    out.append(resolved)
                                break
                    elif entry.is_dir():
                        walk_dir(entry, depth + 1)
            except PermissionError:
                pass

        for p_str in paths:
            p = Path(p_str).resolve()
            if p.is_file():
                for hint in hints:
                    if _name_matches(p.name, hint):
                        resolved = str(p)
                        if resolved not in seen:
                            seen.add(resolved)
                            out.append(resolved)
                        break
            elif p.is_dir():
                walk_dir(p, 0)

        return out

    async def _probe_dir_scan(
        self,
        paths: List[str],
        enable: bool = True,
        max_files: Optional[int] = None,
    ):
        """Scan directories for file metadata (filesystem only, no LLM).

        Automatically skips scanning when all *paths* are single files.

        Args:
            paths: Normalised list of path strings to scan.
            enable: Whether directory scanning is enabled.
            max_files: Cap on number of files to scan (lower = faster).

        Returns:
            ScanResult or None if disabled / all paths are files.
        """
        if not enable or not self._has_directory_paths(paths):
            return None

        from sirchmunk.scan.dir_scanner import DirectoryScanner

        if max_files is None:
            try:
                max_files = max(1, int(os.getenv("SIRCHMUNK_DIR_SCAN_MAX_FILES", "2000")))
            except ValueError:
                max_files = 2000
        if self._dir_scanner is None or self._dir_scanner.max_files != max_files:
            self._dir_scanner = DirectoryScanner(
                llm=self.llm,
                max_files=max_files,
                cache_dir=self.work_path / ".cache" / "dir_scan",
            )

        await self._logger.info("[Probe:DirScan] Scanning directories...")
        scan_result = await self._dir_scanner.scan(paths)
        await self._logger.info(
            f"[Probe:DirScan] Found {scan_result.total_files} files "
            f"in {scan_result.total_dirs} dirs ({scan_result.scan_duration_ms:.0f}ms, "
            f"cache={scan_result.cache_mode}:{'hit' if scan_result.cache_hit else 'miss'})"
        )
        return scan_result

    async def _probe_knowledge_cache(
        self, query: str,
    ) -> KnowledgeProbeResult:
        """Structured knowledge probe: embedding search with graph expansion.

        Uses embedding similarity (threshold 0.50) when available, falling back
        to SQL LIKE.  Extracts file paths, topic keywords, and background
        context from matched clusters and their graph neighbours.
        """
        empty = KnowledgeProbeResult([], [], "")
        try:
            clusters: List[KnowledgeCluster] = []

            # Prefer embedding search for semantic quality
            if self.embedding_client and self.embedding_client.is_ready():
                try:
                    qe = (await self.embedding_client.embed([query]))[0]
                    similar = await self.knowledge_storage.search_similar_clusters(
                        query_embedding=qe, top_k=5, similarity_threshold=0.50,
                    )
                    for m in (similar or []):
                        c = await self.knowledge_storage.get(m["id"])
                        if c:
                            clusters.append(c)
                except Exception:
                    pass

            # Fallback to SQL LIKE when embedding unavailable or empty
            if not clusters:
                clusters = await self.knowledge_storage.find(query, limit=3)

            if not clusters:
                return empty

            seen_paths: set = set()
            file_paths: List[str] = []
            extra_keywords: List[str] = []
            context_parts: List[str] = []
            seen_kw: set = set()

            def _collect_cluster(c: KnowledgeCluster) -> None:
                if not cached_sources_allowed(c):
                    return
                for ev in getattr(c, "evidences", []):
                    fp = str(getattr(ev, "file_or_url", ""))
                    if fp and fp not in seen_paths and Path(fp).exists():
                        seen_paths.add(fp)
                        file_paths.append(fp)
                for p in getattr(c, "patterns", []) or []:
                    if p and p.lower() not in seen_kw:
                        seen_kw.add(p.lower())
                        extra_keywords.append(p)
                content = c.content
                if isinstance(content, list):
                    content = "\n".join(content)
                if content:
                    context_parts.append(str(content)[:500])

            for c in clusters:
                _collect_cluster(c)

            # One-hop graph expansion via WeakSemanticEdge
            neighbour_ids: set = set()
            for c in clusters:
                for edge in getattr(c, "related_clusters", []):
                    tid = getattr(edge, "target_cluster_id", None)
                    if tid and tid not in neighbour_ids:
                        neighbour_ids.add(tid)

            for nid in list(neighbour_ids)[:6]:
                try:
                    neighbour = await self.knowledge_storage.get(nid)
                    if neighbour:
                        _collect_cluster(neighbour)
                except Exception:
                    pass

            if file_paths:
                await self._logger.info(
                    f"[Probe:Knowledge] {len(file_paths)} files, "
                    f"{len(extra_keywords)} keywords from "
                    f"{len(clusters)} clusters + {len(neighbour_ids)} neighbours"
                )

            return KnowledgeProbeResult(
                file_paths=file_paths,
                extra_keywords=extra_keywords[:15],
                background_context="\n\n".join(context_parts[:3]),
            )
        except Exception:
            return empty

    def _load_cached_trees(self) -> list:
        """Load DocumentTree objects from the tree cache directory.

        Returns a list of ``DocumentTree`` instances whose file paths exist
        on disk.  Returns an empty list when the tree cache is absent or
        contains no valid entries.
        """
        tree_cache = self.work_path / ".cache" / "compile" / "trees"
        if not tree_cache.exists():
            return []
        try:
            from sirchmunk.learnings.tree_indexer import DocumentTree

            trees = []
            for tree_file in sorted(tree_cache.glob("*.json"))[:self._TREE_CACHE_SCAN_LIMIT]:
                try:
                    t = DocumentTree.from_json(
                        tree_file.read_text(encoding="utf-8")
                    )
                    if (t.root and t.file_path and source_allowed(t.file_path)
                            and Path(t.file_path).exists()):
                        trees.append(t)
                except Exception:
                    continue
            return trees
        except Exception:
            return []

    @staticmethod
    def _prefilter_trees_by_query(
        query: str, trees: list, max_candidates: int, min_score: float,
    ) -> list:
        """Rule-based pre-filter: score trees by query-token overlap with filenames.

        Extracts meaningful tokens from the query (alphanumeric words, 4-digit
        years, multi-word entity fragments) and scores each tree's filename by
        weighted token overlap.  Returns the top-scoring candidates, or the
        full list if fewer than *max_candidates* pass the threshold.

        This avoids sending hundreds of root summaries to the LLM.
        """
        raw_tokens = re.findall(r"[A-Za-z0-9]+", query.lower())
        tokens = [t for t in raw_tokens if len(t) >= 2 and t not in _STOP_WORDS]
        if not tokens:
            return trees

        # Extract years: bare "2018" and compound prefixed forms "fy2018", "cy2023"
        year_tokens: Set[str] = set()
        for t in tokens:
            if re.fullmatch(r"(?:19|20)\d{2}", t):
                year_tokens.add(t)
            else:
                m = re.search(r"((?:19|20)\d{2})", t)
                if m:
                    year_tokens.add(m.group(1))
        entity_tokens = {t for t in tokens if len(t) >= 2 and t not in year_tokens}

        scored: List[Tuple[float, int]] = []
        for idx, tree in enumerate(trees):
            name_lower = Path(tree.file_path).stem.lower()
            name_parts = set(re.findall(r"[a-z0-9]+", name_lower))

            score = 0.0
            for tok in entity_tokens:
                if tok in name_lower:
                    score += 2.0
                elif any(tok[:4] in part for part in name_parts if len(tok) >= 4):
                    score += 0.5
            for yr in year_tokens:
                if yr in name_lower:
                    score += 3.0

            scored.append((score, idx))

        scored.sort(key=lambda x: -x[0])

        candidates = [trees[idx] for sc, idx in scored if sc >= min_score]
        if not candidates:
            return [trees[idx] for _, idx in scored[:max_candidates]]
        return candidates[:max_candidates]

    async def _llm_select_from_trees(
        self, query: str, trees: list, max_select: int,
    ) -> List[str]:
        """Two-stage LLM-driven file selection from tree root summaries.

        Stage 1 (rule-based): when the pool exceeds ``_TREE_PREFILTER_THRESHOLD``,
        narrow candidates by query-token / filename overlap.
        Stage 2 (LLM): present root summaries of the narrowed set for precise selection.

        When the number of trees is at most *max_select*, returns all paths
        without an LLM call.
        """
        if not trees:
            return []
        if len(trees) <= max_select:
            return [t.file_path for t in trees]

        pool = trees
        if len(pool) > self._TREE_PREFILTER_THRESHOLD:
            pool = self._prefilter_trees_by_query(
                query, pool,
                max_candidates=self._TREE_PREFILTER_MAX_CANDIDATES,
                min_score=self._TREE_PREFILTER_MIN_SCORE,
            )
            if len(pool) <= max_select:
                return [t.file_path for t in pool]

        listing = "\n".join(
            f"[{i}] {Path(t.file_path).name}: "
            f"{(t.root.summary or '')[:self._CATALOG_SUMMARY_TRUNCATE]}"
            for i, t in enumerate(pool)
        )
        prompt = (
            f'Given the query: "{query}"\n\n'
            f"Select the 1-{max_select} most relevant documents "
            f"(by index number):\n{listing}\n\n"
            f"Return ONLY a JSON array of index numbers, e.g. [0, 2]"
        )
        resp = await self.llm.achat([{"role": "user", "content": prompt}])
        self.llm_usages.append(resp.usage)

        selected_indices: List[int] = []
        try:
            raw = resp.content.strip()
            m = re.search(r"\[[\d\s,]+\]", raw)
            if m:
                selected_indices = [
                    idx for idx in json.loads(m.group())
                    if isinstance(idx, int) and 0 <= idx < len(pool)
                ]
        except (json.JSONDecodeError, TypeError):
            pass

        if not selected_indices:
            selected_indices = list(range(min(max_select, len(pool))))

        return [
            pool[idx].file_path
            for idx in selected_indices[:max_select]
            if Path(pool[idx].file_path).exists()
        ]

    async def _probe_tree_index(
        self,
        query: str,
        *,
        scope: Optional["_PathScope"] = None,
    ) -> List[str]:
        """LLM-driven file discovery via compiled tree root summaries (PageIndex).

        Loads all cached document trees, presents their root summaries to the
        LLM, and asks it to select the most relevant documents.  When *scope*
        is provided, trees outside the search path are filtered out before
        LLM selection to prevent cross-project contamination.
        """
        try:
            trees = self._load_cached_trees()
            if not trees:
                return []
            if scope:
                trees = {fp: t for fp, t in trees.items() if scope.contains(fp)}
                if not trees:
                    return []
            result = await self._llm_select_from_trees(
                query, trees, max_select=self._DEEP_TREE_PROBE_MAX_FILES,
            )
            if result:
                await self._logger.info(
                    f"[Probe:TreeIndex] LLM selected {len(result)} documents "
                    f"from {len(trees)} tree indices"
                )
            return result
        except Exception:
            return []

    async def _probe_compile_hints(
        self,
        keywords: List[str],
        *,
        scope: Optional["_PathScope"] = None,
    ) -> CompileHints:
        """Zero-LLM enrichment from compile manifest and tree cache.

        Scans the compile manifest for clusters whose patterns overlap with
        the query keywords, and scans cached tree root summaries for keyword
        matches.  No LLM calls — only local JSON reads and in-memory DB lookups.

        When *scope* is provided, only file paths falling within the scope
        are included in the returned hints.
        """
        empty = CompileHints([], [])
        if not keywords:
            return empty

        kw_lower = {k.lower() for k in keywords}
        file_paths: List[str] = []
        extra_keywords: List[str] = []
        seen_paths: set = set()
        seen_kw: set = set(kw_lower)

        def _accept(fp: str) -> bool:
            return bool(fp) and fp not in seen_paths and Path(fp).exists() and (
                scope is None or scope.contains(fp)
            )

        # --- Cluster pattern matching via manifest ---
        manifest_path = self.work_path / ".cache" / "compile" / "manifest.json"
        if manifest_path.exists():
            try:
                from sirchmunk.learnings.compiler import CompileManifest
                manifest = CompileManifest.from_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                cluster_ids: set = set()
                for entry in manifest.files.values():
                    cluster_ids.update(entry.cluster_ids)

                for cid in list(cluster_ids)[:50]:
                    try:
                        c = await self.knowledge_storage.get(cid)
                    except Exception:
                        continue
                    if not c:
                        continue
                    cluster_patterns = [
                        p.lower() for p in (getattr(c, "patterns", []) or []) if p
                    ]
                    if kw_lower & set(cluster_patterns):
                        for ev in getattr(c, "evidences", []):
                            fp = str(getattr(ev, "file_or_url", ""))
                            if _accept(fp):
                                seen_paths.add(fp)
                                file_paths.append(fp)
                        for p in cluster_patterns:
                            if p not in seen_kw:
                                seen_kw.add(p)
                                extra_keywords.append(p)
            except Exception:
                pass

        # --- Tree root summary scanning (keyword substring match) ---
        tree_cache = self.work_path / ".cache" / "compile" / "trees"
        if tree_cache.exists():
            try:
                from sirchmunk.learnings.tree_indexer import DocumentTree
                for tree_file in sorted(tree_cache.glob("*.json"))[:100]:
                    try:
                        tree = DocumentTree.from_json(
                            tree_file.read_text(encoding="utf-8")
                        )
                    except Exception:
                        continue
                    if not tree.root or not tree.file_path or not source_allowed(tree.file_path):
                        continue
                    summary_lower = (tree.root.summary or "").lower()
                    if any(kw in summary_lower for kw in kw_lower):
                        fp = tree.file_path
                        if _accept(fp):
                            seen_paths.add(fp)
                            file_paths.append(fp)
            except Exception:
                pass

        return CompileHints(
            file_paths=file_paths[:15],
            extra_keywords=extra_keywords[:10],
        )

    @staticmethod
    def _merge_compile_hints(base: "CompileHints", supplement: "CompileHints") -> "CompileHints":
        """Merge two CompileHints, deduplicating file paths and keywords."""
        seen_fps = set(base.file_paths)
        merged_fps = list(base.file_paths)
        for fp in supplement.file_paths:
            if fp not in seen_fps:
                seen_fps.add(fp)
                merged_fps.append(fp)
        seen_kws = set(base.extra_keywords)
        merged_kws = list(base.extra_keywords)
        for kw in supplement.extra_keywords:
            if kw not in seen_kws:
                seen_kws.add(kw)
                merged_kws.append(kw)
        return CompileHints(file_paths=merged_fps[:15], extra_keywords=merged_kws[:10])

    async def _probe_summary_index(
        self,
        query: str,
        artifacts: Optional["CompileArtifacts"] = None,
        *,
        scope: Optional["_PathScope"] = None,
    ) -> List[str]:
        """Zero-LLM file discovery via compile-time summary index (BM25 only).

        Uses the pre-built summary index's BM25 channel to find files whose
        summaries are lexically similar to the query.  No LLM or embedding
        calls — pure local computation.

        When *scope* is provided, results are post-filtered to only include
        file paths within the search scope.

        Args:
            query: User query string.
            artifacts: Compile artifacts (uses summary_index field).
            scope: Optional path scope for filtering results.

        Returns:
            File paths of top-k matching documents, or empty list.
        """
        if artifacts is None or artifacts.summary_index is None:
            return []

        try:
            from sirchmunk.utils.tokenizer_util import TokenizerUtil
            _tokenizer = TokenizerUtil()
            query_tokens = _tokenizer.segment(query)

            if not query_tokens:
                return []

            # BM25-only search: pass query_embedding=None to skip embedding channel
            results = artifacts.summary_index.search(
                query_embedding=None,
                query_tokens=query_tokens,
                top_k=self._SUMMARY_INDEX_TOP_K,
            )

            file_paths = [
                fp for fp, score in results
                if score > 0.0 and Path(fp).exists()
                and (scope is None or scope.contains(fp))
            ]

            if file_paths:
                await self._logger.info(
                    f"[SummaryIndex:BM25] Found {len(file_paths)} files "
                    f"from {artifacts.summary_index.num_entries} indexed docs"
                )
            return file_paths
        except Exception as exc:
            await self._logger.warning(f"[SummaryIndex:BM25] Probe failed: {exc}")
            return []

    async def _probe_catalog_for_deep(
        self,
        query: str,
        artifacts: Optional["CompileArtifacts"] = None,
    ) -> List[str]:
        """Zero-LLM file discovery via document catalog keyword overlap.

        Scores each catalog entry by counting query token overlap with the
        document summary.  Returns top-k file paths sorted by overlap score.

        Args:
            query: User query string.
            artifacts: Compile artifacts (uses catalog field).

        Returns:
            File paths of top-k matching documents, or empty list.
        """
        if not artifacts or not artifacts.catalog:
            return []

        try:
            query_tokens = self._tokenize_for_matching(query.lower())
            if not query_tokens:
                return []

            scored: List[Tuple[str, float]] = []
            for entry in artifacts.catalog:
                fp = entry.get("path", "")
                if not fp or not Path(fp).exists():
                    continue
                summary = (entry.get("summary", "") or "").lower()
                name = (entry.get("name", "") or "").lower()
                doc_tokens = self._tokenize_for_matching(f"{name} {summary}")
                overlap = len(query_tokens & doc_tokens)
                if overlap > 0:
                    # Normalize by query length to avoid bias toward long summaries
                    score = overlap / max(1, len(query_tokens))
                    scored.append((fp, score))

            if not scored:
                return []

            scored.sort(key=lambda x: x[1], reverse=True)
            result_paths = [fp for fp, _ in scored[:self._DEEP_CATALOG_TOP_K]]

            if result_paths:
                await self._logger.info(
                    f"[DEEP:CatalogProbe] Found {len(result_paths)} files "
                    f"from {len(artifacts.catalog)} catalog entries"
                )
            return result_paths
        except Exception as exc:
            await self._logger.warning(f"[DEEP:CatalogProbe] Failed: {exc}")
            return []

    async def _probe_tree_for_fast(
        self, query: str, artifacts: Optional["CompileArtifacts"] = None,
    ) -> List[str]:
        """Active tree-based file discovery for FAST mode (1 LLM call).

        When compiled tree indices are available and cover more than 2 files,
        asks the LLM to select the most relevant 1-2 documents from root
        summaries.  Delegates to the shared ``_llm_select_from_trees`` helper.

        Returns file paths of selected documents, or empty list when trees
        are unavailable or cover too few files to justify an LLM call.
        """
        _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D4] _probe_tree_for_fast: tree_available_paths={len(artifacts.tree_available_paths) if artifacts else 0}")
        if not artifacts or not artifacts.tree_available_paths:
            return []

        try:
            trees = self._load_cached_trees()
            # Scope-filter: only keep trees whose files are in artifacts
            if artifacts and artifacts.tree_available_paths:
                scoped = artifacts.tree_available_paths
                trees = [t for t in trees if t.file_path in scoped]
            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D5] loaded_trees: {len(trees)} trees, paths={[t.file_path for t in trees][:3]}")
            if not trees:
                return []
            result = await self._llm_select_from_trees(
                query, trees, max_select=self._FAST_TREE_PROBE_MAX_FILES,
            )
            _loguru_logger.debug(f"SEARCH_WIKI_DEBUG [D6] llm_select_result: {result}")
            if result:
                await self._logger.info(
                    f"[FAST:TreeProbe] Selected {len(result)} files "
                    f"from {len(trees)} tree indices"
                )
            return result
        except Exception as exc:
            await self._logger.warning(f"[FAST:TreeProbe] Failed: {exc}")
            return []

    @staticmethod
    async def _async_noop(default=None):
        """No-op coroutine used as placeholder in gather()."""
        return default

    # ------------------------------------------------------------------
    # Phase 2 retrievers
    # ------------------------------------------------------------------

    async def _retrieve_by_keywords(
        self,
        keywords: List[str],
        paths: List[str],
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> List[str]:
        """Run keyword search via rga and return discovered file paths."""
        discovered, _ = await self._probe_keyword_matches(
            keywords, paths, max_depth=max_depth, include=include, exclude=exclude,
        )
        return discovered

    async def _probe_keyword_matches(
        self,
        keywords: List[str],
        paths: List[str],
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        """Run keyword search via rga, keeping both files and matched lines.

        Each keyword is searched concurrently (literal per-term strategy). The
        search already computes *where* in every file the keywords hit, which
        is the highest-precision evidence pointer an index-free pipeline
        produces; returning it alongside the file list lets downstream stages
        anchor extraction and answer spans on those lines instead of rereading
        each document blind.

        Returns ``(file_paths, {file_path: matched_lines})``.
        """
        from sirchmunk.agentic.tools import KeywordSearchTool

        tool = KeywordSearchTool(
            retriever=self.grep_retriever,
            paths=paths,
            max_depth=max_depth if max_depth is not None else 5,
            max_results=20,
            include=include,
            exclude=exclude,
        )
        ctx = SearchContext()  # lightweight context for this probe
        _, meta = await tool.execute(context=ctx, keywords=keywords)

        # Extract discovered file paths from the tool's context logs
        discovered: List[str] = []
        for log_entry in ctx.retrieval_logs:
            discovered.extend(log_entry.metadata.get("files_discovered", []))
        raw_snippets = meta.get("snippets_by_file") if isinstance(meta, dict) else None
        snippets: Dict[str, List[str]] = {}
        if isinstance(raw_snippets, dict):
            for path, lines in raw_snippets.items():
                if isinstance(lines, list) and lines:
                    snippets[str(path)] = [str(line) for line in lines]

        await self._logger.info(
            f"[Retrieve:Keywords] {len(discovered)} files from rga search, "
            f"{len(snippets)} with matched lines"
        )
        return discovered, snippets

    @staticmethod
    def _relax_keywords(keywords: List[str], query: str) -> List[str]:
        """Decompose compound keyword phrases into literal-matchable terms.

        Multi-word probe keywords such as ``"hardcore punk origins"`` are
        searched literally, so a corpus that only ever writes ``hardcore
        punk`` (or just ``nintendocore``) yields zero matches. This helper
        expands every phrase into its constituent unigrams plus adjacent
        bigrams, which keeps entity phrases intact while still allowing
        single-term recall. Query tokens are appended as a final safety net
        so that rescue never depends solely on the extracted keywords.

        Args:
            keywords: Original probe keywords (may contain phrases).
            query: Raw user query, used as a fallback term source.

        Returns:
            Ordered, de-duplicated list of relaxed search terms.
        """
        relaxed: List[str] = []

        def _push(term: str) -> None:
            cleaned = term.strip().strip("\"'`.,;:!?()[]{}").strip()
            if len(cleaned) < 3:
                return
            if cleaned.lower() in _STOP_WORDS:
                return
            if cleaned not in relaxed:
                relaxed.append(cleaned)

        for keyword in keywords or []:
            tokens = [t for t in re.split(r"\s+", str(keyword).strip()) if t]
            if len(tokens) <= 1:
                _push(str(keyword))
                continue
            # Adjacent bigrams first: they preserve entity boundaries and are
            # far more selective than single words.
            for i in range(len(tokens) - 1):
                _push(f"{tokens[i]} {tokens[i + 1]}")
            for token in tokens:
                _push(token)

        # Fallback: capitalised or long tokens straight from the query.
        for token in re.split(r"[^\w\u4e00-\u9fff]+", query or ""):
            if token and (token[0].isupper() or len(token) >= 6):
                _push(token)

        return relaxed[:16]

    async def _zero_hit_rescue(
        self,
        query: str,
        initial_keywords: List[str],
        paths: List[str],
        scan_result,
        *,
        enable_dir_scan: bool = False,
        max_depth: Optional[int] = 5,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        context: Optional["SearchContext"] = None,
    ) -> Tuple[List[str], List[str]]:
        """Recover candidate files when every Phase 1/2 probe returned nothing.

        Two relaxations are applied, both bounded to a single extra attempt:

        R1 — keyword decomposition: re-run the rga search with phrases split
             into unigrams and bigrams (see :meth:`_relax_keywords`).
        R2 — dir-scan gate relaxation: re-rank the already-scanned candidates
             accepting ``medium`` relevance in addition to ``high``, which
             costs one LLM ranking call and no additional filesystem walk.

        Returns:
            ``(keyword_files, dir_scan_files)`` — either may be empty.
        """
        rescue_keywords = self._relax_keywords(initial_keywords, query)
        await self._logger.warning(
            f"[Phase 2.5:ZeroHitRescue] All probes empty; retrying with "
            f"{len(rescue_keywords)} relaxed terms: {rescue_keywords[:8]}"
        )

        keyword_files: List[str] = []
        if rescue_keywords:
            try:
                keyword_files = await self._retrieve_by_keywords(
                    rescue_keywords, paths,
                    max_depth=max_depth, include=include, exclude=exclude,
                )
            except Exception as exc:
                await self._logger.warning(
                    f"[Phase 2.5:ZeroHitRescue] relaxed keyword search failed: {exc}"
                )

        dir_scan_files: List[str] = []
        if not keyword_files and scan_result is not None and enable_dir_scan:
            try:
                dir_scan_files = await self._rank_dir_scan_candidates(
                    query, scan_result, include_medium=True,
                )
            except Exception as exc:
                await self._logger.warning(
                    f"[Phase 2.5:ZeroHitRescue] relaxed dir_scan rank failed: {exc}"
                )

        recovered = len(keyword_files) + len(dir_scan_files)
        await self._logger.info(
            f"[Phase 2.5:ZeroHitRescue] Recovered {recovered} files "
            f"(keywords={len(keyword_files)}, dir_scan={len(dir_scan_files)})"
        )
        self._record_context_telemetry(
            context,
            zero_hit_rescue_used=True,
            zero_hit_rescue_terms=rescue_keywords,
            zero_hit_rescue_recovered_files=recovered,
        )
        return keyword_files, dir_scan_files

    async def _directory_semantic_probe(
        self,
        qi: QueryIntelligence,
        scan_result,
        *,
        top_k: int = 30,
    ) -> Tuple[List[Tuple[str, float]], Dict[str, Dict[str, Any]]]:
        """Path D: zero-LLM semantic ranking with auditable confidence."""
        if scan_result is None or self._dir_scanner is None:
            return [], {}
        detailed = self._dir_scanner.semantic_rank_detailed(
            scan_result,
            expected_doc_type=qi.expected_doc_type,
            entities=qi.entities,
            concepts=qi.concepts,
            expected_sections=qi.expected_sections,
            top_k=top_k,
        )
        ranked = [(hit.path, hit.confidence) for hit in detailed]
        details = {
            hit.path: {
                "confidence": hit.confidence,
                "signal_count": hit.signal_count,
                "direct_match": hit.direct_match,
                "components": hit.components,
            }
            for hit in detailed
        }
        await self._logger.info(
            f"[Probe:DirectorySemantic] ranked {len(ranked)} files without LLM"
        )
        return ranked, details

    async def _rank_dir_scan_candidates(
        self,
        query: str,
        scan_result,
        *,
        top_k: int = 20,
        include_medium: bool = False,
    ) -> List[str]:
        """Run LLM ranking on dir_scan candidates and return relevant paths.

        Args:
            include_medium: When True, include both high and medium relevance.
        """
        if self._dir_scanner is None:
            return []

        ranked = await self._dir_scanner.rank(query, scan_result, top_k=top_k)
        accept = {"high", "medium"} if include_medium else {"high"}
        paths = [
            c.path for c in ranked.ranked_candidates
            if c.relevance in accept
        ]
        await self._logger.info(
            f"[Retrieve:DirScan] {len(paths)} relevant files "
            f"(accept={accept})"
        )
        return paths

    async def _scan_and_rank_paths(
        self,
        query: str,
        paths: List[str],
        *,
        max_files: int = 300,
        top_k: int = 20,
        include_medium: bool = True,
    ) -> List[str]:
        """Scan directories and return LLM-ranked relevant file paths.

        Combines :meth:`_probe_dir_scan` (filesystem walk) and
        :meth:`_rank_dir_scan_candidates` (LLM ranking) in one call.
        Automatically skips scanning when all *paths* are single files.

        Returns:
            Ranked file paths (high + optionally medium relevance),
            or empty list when scanning is not applicable.
        """
        scan_result = await self._probe_dir_scan(
            paths, enable=True, max_files=max_files,
        )
        if scan_result is None:
            return []

        return await self._rank_dir_scan_candidates(
            query, scan_result,
            top_k=top_k, include_medium=include_medium,
        )

    # ------------------------------------------------------------------
    # Phase 3: Merge + cluster build
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_file_paths(
        keyword_files: List[str],
        dir_scan_files: List[str],
        knowledge_hits: List[str],
    ) -> List[str]:
        """Merge file paths from all retrieval paths, dedup, preserve priority.

        Priority: keyword_search > knowledge_cache > dir_scan.
        """
        seen: set = set()
        merged: List[str] = []

        for fp in keyword_files + knowledge_hits + dir_scan_files:
            if fp and fp not in seen:
                seen.add(fp)
                merged.append(fp)

        return merged

    def _get_tree_indexer(self):
        """Lazily construct a DocumentTreeIndexer for search-time tree navigation."""
        from sirchmunk.learnings.tree_indexer import DocumentTreeIndexer

        tree_cache = self.work_path / ".cache" / "compile" / "trees"
        if not tree_cache.exists():
            return None
        _cb = getattr(self._logger, 'log_callback', None)
        return DocumentTreeIndexer(
            llm=self.llm,
            cache_dir=tree_cache,
            log_callback=_cb,
        )

    # ------------------------------------------------------------------
    # Phase 4: Answer generation
    # ------------------------------------------------------------------

    _INTENT_PROMPT_MAP = {
        "lookup": ROI_LOOKUP_SYNTHESIS,
        "computation": ROI_COMPUTATION_SYNTHESIS,
        "comparison": ROI_COMPARISON_SYNTHESIS,
    }

    @classmethod
    def _select_synthesis_prompt(
        cls,
        query: str,
        evidence: str,
        intent: str = "",
        *,
        document_context: Optional[str] = None,
        answer_contract: str = "",
    ) -> str:
        """Select and format the synthesis prompt based on query intent.

        Falls back to ``ROI_RESULT_SUMMARY`` for unknown intents or when
        the caller passes no intent (FAST mode compatibility).
        """
        template = cls._INTENT_PROMPT_MAP.get(intent, ROI_RESULT_SUMMARY)

        prompt = template.format(user_input=query, text_content=evidence)

        if answer_contract:
            prompt = f"{prompt}\n\n### Answer Contract\n{answer_contract}"

        if document_context:
            prompt = (
                f"{prompt}\n\n### Document Context\n{document_context}"
            )
        return prompt

    @staticmethod
    def _format_answer_contract(data_reqs: Optional[DataRequirements]) -> str:
        if data_reqs is None:
            return ""
        lines: List[str] = []
        if data_reqs.expected_answer_type:
            lines.append(f"- Expected answer type: {data_reqs.expected_answer_type}")
        if data_reqs.target_slot:
            lines.append(f"- Target slot/relation: {data_reqs.target_slot}")
        for constraint in data_reqs.answer_constraints or []:
            if constraint:
                lines.append(f"- Constraint: {constraint}")
        if lines:
            lines.append("- Copy the answer span VERBATIM from evidence text \u2014 exact spelling, full name form, original punctuation.")
            lines.append("- PRECISE_ANSWER must be the minimal answer span only; do not include explanations, multiple candidates, or SHOULD_ANSWER=false as the answer text.")
            lines.append("- Align PRECISE_ANSWER to how the evidence names the answer entity: copy the complete form the evidence uses for that entity, without adding qualifiers the evidence does not attach to it and without dropping parts of the name the evidence includes. Do not lengthen or shorten it beyond that surface form.")
            lines.append("- If evidence is relevant but partial, provide the best supported concise answer instead of refusing.")
        return "\n".join(lines)

    @classmethod
    def _finalize_answer(
        cls,
        query: str,
        answer: str,
        data_reqs: Optional[DataRequirements] = None,
    ) -> str:
        """Conservatively normalize final answer text for benchmark evaluation."""
        if not answer or answer == _NO_RESULTS_MESSAGE:
            return answer
        expected = (data_reqs.expected_answer_type if data_reqs else "").lower()
        short = cls._extract_answer_span(answer)
        if not short:
            return answer
        if cls._is_no_answer_value(short):
            return _NO_RESULTS_MESSAGE
        if cls._is_reserved_answer_span(short):
            extracted = cls._extract_marked_answer_value(answer, "Extracted value")
            if extracted and not cls._is_reserved_answer_span(extracted) and not cls._is_no_answer_value(extracted):
                short = extracted
            else:
                return _NO_RESULTS_MESSAGE
        if expected == "yes_no" or cls._looks_yes_no_question(query):
            yes_no = cls._extract_yes_no(short)
            if yes_no:
                short = yes_no
        elif expected in {"location", "list", "phrase"}:
            short = cls._expand_composite_answer(short, answer, expected)
        elif expected in {"single_entity", "person", "organization", "work_title"}:
            short = cls._trim_single_entity_answer(short, expected)
        if cls._is_no_answer_value(short) or cls._is_reserved_answer_span(short):
            return _NO_RESULTS_MESSAGE
        if answer.startswith("**Answer:"):
            return re.sub(
                r"^\*\*Answer:\s*.*?\*\*",
                f"**Answer: {short}**",
                answer,
                count=1,
                flags=re.DOTALL,
            )
        return f"**Answer: {short}**\n\n{answer}"

    @classmethod
    def _extract_answer_span(cls, answer: str) -> str:
        """Pull the concise answer span out of a synthesized response.

        This shapes what the *pipeline returns to its caller*, and understands
        the pipeline's own markers (``<PRECISE_ANSWER>``, ``Extracted value``).

        It deliberately stays separate from the evaluation-side extractor in
        ``benchmarks/hotpotqa/judge.py::extract_short_answer``, which defines a
        scoring caliber rather than an output contract: the two disagree on a
        small number of response shapes (for example a bold-prefixed name that
        is followed by its longer titled form, where this method keeps the short
        name and the scorer keeps the full line). Merging them would silently
        move published metrics, so any unification must be justified by a
        re-scored comparison rather than by their surface similarity.
        """
        no_answer_candidate = ""
        precise = cls._extract_marked_answer_value(answer, "PRECISE_ANSWER", xml_tag=True)
        if precise:
            if cls._is_no_answer_value(precise):
                no_answer_candidate = precise
            elif not cls._is_reserved_answer_span(precise):
                return precise
        patterns = [
            r"^\*\*Answer:\s*(.+?)\*\*",
            r"(?:^|\n)Answer\s*:\s*(.+?)(?:\n|$)",
            r"(?:^|\n)Final answer\s*:\s*(.+?)(?:\n|$)",
        ]
        for pattern in patterns:
            match = re.search(pattern, answer, flags=re.IGNORECASE | re.DOTALL)
            if not match:
                continue
            candidate = cls._clean_answer_candidate(match.group(1))
            if not candidate:
                continue
            if cls._is_no_answer_value(candidate):
                no_answer_candidate = candidate
                continue
            if not cls._is_reserved_answer_span(candidate):
                return candidate
        extracted = cls._extract_marked_answer_value(answer, "Extracted value")
        if extracted:
            if cls._is_no_answer_value(extracted):
                no_answer_candidate = extracted
            elif not cls._is_reserved_answer_span(extracted):
                return extracted
        if no_answer_candidate:
            return no_answer_candidate
        first = next((line.strip() for line in answer.splitlines() if line.strip()), "")
        return cls._clean_answer_candidate(first[:500])

    @classmethod
    def _extract_marked_answer_value(cls, text: str, label: str, *, xml_tag: bool = False) -> str:
        if not text:
            return ""
        if xml_tag:
            match = re.search(
                rf"<{re.escape(label)}>\s*(.*?)\s*</{re.escape(label)}>",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            return cls._clean_answer_candidate(match.group(1)) if match else ""
        match = re.search(
            rf"(?:^|\n)\s*\**{re.escape(label)}\**\s*:\s*(.+?)(?=\n\s*\n|\n\s*\**[A-Z][^:\n]{{0,80}}\**\s*:|\Z)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return cls._clean_answer_candidate(match.group(1)) if match else ""

    @staticmethod
    def _clean_answer_candidate(text: str) -> str:
        value = re.sub(r"\s+", " ", str(text or "")).strip()
        value = value.strip().strip("` ").strip()
        value = re.sub(r"^\*+", "", value).strip()
        value = re.sub(r"\*+$", "", value).strip()
        value = value.strip('"').strip("'").strip()
        return value

    @staticmethod
    def _is_reserved_answer_span(text: str) -> bool:
        cleaned = re.sub(r"\s+", " ", str(text or "")).strip().strip("*:： ").lower()
        cleaned = re.sub(r"[^a-z0-9 ]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        reserved = {
            "answer",
            "source",
            "source passage",
            "evidence",
            "extracted value",
            "precise answer",
            "summary",
            "not found in evidence",
        }
        return cleaned in reserved or any(cleaned.startswith(f"{label} ") for label in reserved)

    @staticmethod
    def _is_no_answer_value(text: str) -> bool:
        cleaned = re.sub(r"\s+", " ", str(text or "")).strip().strip("*:： ").lower()
        norm = re.sub(r"[\s_:\-=]+", "", cleaned)
        if norm in {"shouldanswerfalse", "false", "noanswer", "notfound", "na", "n/a", "unknown"}:
            return True
        no_answer_phrases = (
            "not found",
            "not provided",
            "not stated",
            "not available",
            "not mentioned",
            "does not provide",
            "does not mention",
            "does not state",
            "does not contain",
            "no such",
            "specific value requested is not found",
        )
        return any(phrase in cleaned for phrase in no_answer_phrases)

    @classmethod
    def _expand_composite_answer(cls, short: str, answer: str, expected: str) -> str:
        if expected not in {"location", "list", "phrase"}:
            return short
        extracted = cls._extract_marked_answer_value(answer, "Extracted value")
        if not extracted or cls._is_no_answer_value(extracted) or cls._is_reserved_answer_span(extracted):
            return short
        if len(extracted) > 240:
            return short
        composite = bool(re.search(r"\b(?:and|or)\b|[,;]", extracted, flags=re.IGNORECASE))
        if not composite:
            return short
        short_norm = re.sub(r"\W+", " ", short.lower()).strip()
        extracted_norm = re.sub(r"\W+", " ", extracted.lower()).strip()
        if short_norm and short_norm in extracted_norm:
            return extracted
        if expected == "list":
            return extracted
        return short

    @staticmethod
    def _looks_yes_no_question(query: str) -> bool:
        return bool(re.match(r"\s*(are|is|was|were|do|does|did|has|have|had|can|could|will|would|should)\b", query, re.I))

    @staticmethod
    def _extract_yes_no(text: str) -> str:
        match = re.search(r"\b(yes|no)\b", text, flags=re.IGNORECASE)
        return match.group(1).capitalize() if match else ""

    @staticmethod
    def _trim_single_entity_answer(text: str, expected: str = "") -> str:
        cleaned = re.sub(r"\s+", " ", text).strip()
        # Work titles legitimately contain coordinating conjunctions
        # (e.g. "Phineas and Ferb"), so trimming them at and/or would cut the
        # gold span itself; only structural separators are safe there.
        if expected == "work_title":
            split = re.split(r"\s*(?:;|\n)\s*", cleaned, maxsplit=1)
        else:
            split = re.split(r"\s*(?:,|;|\n|\band\b|\bor\b)\s*", cleaned, maxsplit=1, flags=re.I)
        return split[0].strip() if split and split[0].strip() else cleaned

    @staticmethod
    def _refusal_fallback_enabled() -> bool:
        """Deprecated shim: the decision now lives on the answer policy.

        Retained so that the legacy environment flag keeps working for callers
        that have not yet supplied an ``answer_policy``.
        """
        return os.environ.get("SIRCHMUNK_REFUSAL_FALLBACK", "").strip().lower() in {"1", "true", "yes", "on"}

    def _prefers_span_over_refusal(self) -> bool:
        """Whether a weak-but-supported span should replace a refusal.

        Delegates to the caller-supplied answer policy. The legacy environment
        flag is honoured as a fallback so existing evaluation configs keep
        their behaviour until they pass a policy explicitly.
        """
        policy = getattr(self, "answer_policy", None)
        if policy is not None and policy.prefers_span_over_refusal():
            return True
        return self._refusal_fallback_enabled()

    def _allows_forced_guess(self) -> bool:
        """Whether one extra best-effort synthesis may run on a refusal."""
        policy = getattr(self, "answer_policy", None)
        if policy is not None and policy.allows_forced_guess():
            return True
        return self._refusal_fallback_enabled()

    def _apply_answer_presentation(
        self, answer: str, context: Optional["SearchContext"] = None,
    ) -> str:
        """Withhold a candidate answer only when the policy says to.

        The agent always commits to a candidate and rates the evidence behind
        it, which separates "what did we find" from "is it worth showing". This
        applies the second decision: consumers that score abstention as a wrong
        answer show everything, while the default product contract suppresses a
        candidate the agent itself rated as unsupported.

        An unrated answer is shown as-is: a missing rating means the agent did
        not claim its evidence was unrelated, and suppressing on that silence
        would reintroduce the failure this design removes.
        """
        if not answer or answer == _NO_RESULTS_MESSAGE:
            return answer
        telemetry = getattr(context, "telemetry", None)
        sufficiency = ""
        if isinstance(telemetry, dict):
            sufficiency = str(telemetry.get("evidence_sufficiency") or "").strip().lower()
        if not sufficiency:
            return answer
        policy = getattr(self, "answer_policy", None)
        renders_refusal = getattr(policy, "renders_refusal_for", None) if policy else None
        if callable(renders_refusal):
            withhold = bool(renders_refusal(sufficiency))
        else:
            # No policy supplied (product default, or a legacy policy): keep the
            # honest contract unless the caller opted out of abstention.
            withhold = sufficiency == "absent" and not self._prefers_span_over_refusal()
        if not withhold:
            return answer
        self._record_context_telemetry(context, answer_withheld_by_policy=True)
        return _NO_RESULTS_MESSAGE

    _SPAN_CALIBRATION_INTENTS: frozenset = frozenset({"lookup", "factoid", "comparison", "extraction"})

    @staticmethod
    def _is_verbatim_span(span: str, evidence: str) -> bool:
        """Check that *span* occurs verbatim in *evidence*.

        Comparison is whitespace- and case-insensitive so that reflowed or
        re-cased extractions still count, while any span the model invented
        (not present in the sources) is rejected. This keeps calibration
        inside the source-fidelity contract.
        """
        if not span or not evidence:
            return False
        norm_span = re.sub(r"\s+", " ", span).strip().lower()
        norm_ev = re.sub(r"\s+", " ", evidence).lower()
        return bool(norm_span) and norm_span in norm_ev

    async def _calibrate_answer_span(
        self,
        query: str,
        answer: str,
        evidence: str,
        data_reqs: Optional["DataRequirements"] = None,
        context: Optional["SearchContext"] = None,
    ) -> str:
        """Align the final answer span with the wording of its source evidence.

        Synthesis tends to paraphrase: it expands a span with helpful context
        ("Stadio Olimpico in Rome, Italy"), contracts it to a head noun
        ("Allure"), or re-inflects it ("Pizza" for "pizzas"). All three carry
        the right information yet diverge from the source wording, which any
        span-overlap metric penalises.

        One bounded LLM pass therefore re-selects the *minimal contiguous span
        copied verbatim from the evidence* that answers the question. The
        candidate is accepted only when it really is present in the evidence
        (see :meth:`_is_verbatim_span`), so calibration can tighten wording but
        never introduce unsourced text. On any failure the original answer is
        returned unchanged.
        """
        if not _SPAN_CALIBRATION:
            return answer
        if not answer or answer == _NO_RESULTS_MESSAGE or not evidence.strip():
            return answer

        intent = (data_reqs.intent if data_reqs else "") or ""
        if intent and intent.lower() not in self._SPAN_CALIBRATION_INTENTS:
            return answer

        current = self._extract_answer_span(answer)
        if not current or self._is_no_answer_value(current):
            return answer

        expected = (data_reqs.expected_answer_type if data_reqs else "") or "unconstrained"
        prompt = (
            "You are aligning an answer span with its source wording.\n\n"
            f"Question: {query}\n"
            f"Current answer: {current}\n"
            f"Expected answer type: {expected}\n\n"
            f"Evidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Return the shortest contiguous span, copied VERBATIM from the "
            "evidence, that fully answers the question.\n"
            "Rules:\n"
            "- Copy characters exactly as they appear in the evidence; do not "
            "paraphrase, translate, re-inflect or re-case.\n"
            "- Include every word the answer needs, and no extra descriptive "
            "context, qualifiers or trailing location/date clauses.\n"
            "- Keep an entity's canonical full form when the evidence writes it "
            "that way.\n"
            "- If the current answer is already the best verbatim span, repeat it.\n"
            "Reply with exactly one line: **Answer: <span>**"
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.8] span calibration failed: {exc}")
            return answer

        candidate = self._clean_answer_candidate(
            self._extract_answer_span(resp.content or "")
        )
        if (
            not candidate
            or candidate == current
            or self._is_no_answer_value(candidate)
            or self._is_reserved_answer_span(candidate)
            or not self._is_verbatim_span(candidate, evidence)
        ):
            return answer

        await self._logger.info(
            f"[Phase 4.8] Span calibrated: {current[:60]!r} -> {candidate[:60]!r}"
        )
        self._record_context_telemetry(
            context,
            span_calibration_used=True,
            span_calibration_before=current,
            span_calibration_after=candidate,
        )
        return re.sub(
            r"^\*\*Answer:\s*.*?\*\*",
            f"**Answer: {candidate}**",
            answer,
            count=1,
            flags=re.DOTALL,
        ) if answer.startswith("**Answer:") else f"**Answer: {candidate}**\n\n{answer}"

    # ------------------------------------------------------------------
    # Phase 4.9: Loop-mode answer resolution stack
    # ------------------------------------------------------------------

    _REASONING_LEAK_RE: "re.Pattern[str]" = re.compile(
        r"^(?:let me|let's|looking at|i(?: will|'ll| need| found| am| see|"
        r" notice| apologize| cannot determine yet)|first,? i|now (?:i|let)|"
        r"based on (?:the|my) (?:search|evidence so far)|the (?:search|evidence)"
        r" (?:results?|so far)|searching for|re-?reading|wait[, ]|hmm|"
        r"okay,? (?:so|let)|to answer this)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _is_reasoning_leak_answer(cls, text: str) -> bool:
        """Detect chain-of-thought narration leaking into the answer span.

        The agent loop occasionally emits its thought ("let me reconsider the
        evidence …") inside the <ANSWER> tags. Such text is never a valid
        answer span for any corpus, so it is rejected mechanically: either it
        opens with a narration marker, or it is an overlong multi-clause
        sentence talking about the search itself.
        """
        cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
        if not cleaned:
            return False
        if cls._REASONING_LEAK_RE.match(cleaned):
            return True
        return len(cleaned.split()) > 24 and bool(
            re.search(r"\b(?:evidence|search(?:ing|es)?|file|document)\b", cleaned, re.I)
        )

    @staticmethod
    def _loop_evidence_text(context: "SearchContext") -> str:
        """Assemble the evidence text the loop actually read from telemetry.

        ``evidence_snippets`` accumulates every bounded extract recorded by
        :meth:`_record_deep_evidence_read` (warm-start files) and
        :meth:`_record_evidence_snippet` (files the loop read itself), so it
        is the loop-mode equivalent of the split path's ``retrieval.evidence``.
        """
        telemetry = getattr(context, "telemetry", None)
        if not isinstance(telemetry, dict):
            return ""
        return "\n\n".join(
            s for s in (telemetry.get("evidence_snippets") or []) if s
        )

    @staticmethod
    def _replace_answer_span(answer: str, new_span: str) -> str:
        """Swap the leading ``**Answer: …**`` span, preserving the body."""
        if answer.startswith("**Answer:"):
            return re.sub(
                r"^\*\*Answer:\s*.*?\*\*",
                lambda _m: f"**Answer: {new_span}**",
                answer,
                count=1,
                flags=re.DOTALL,
            )
        return f"**Answer: {new_span}**\n\n{answer}"

    # ------------------------------------------------------------------
    # Phase 1B: Output Sanitization
    # ------------------------------------------------------------------

    # Pre-compiled patterns for tool-call / reasoning artifact removal.
    _SANITIZE_TOOL_CALL_PATTERNS: list = [
        re.compile(r"keyword_search\([^)]*\)", re.DOTALL),
        re.compile(r"file_read\([^)]*\)", re.DOTALL),
        re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL),
        re.compile(r'\{\s*"tool"\s*:\s*"[^"]+".*?\}', re.DOTALL),
    ]
    _SANITIZE_REASONING_PREFIX_RE = re.compile(
        r"^(Thought|Action|Observation|Let me|I need to|I'll|Based on).*$",
        re.MULTILINE,
    )
    _SANITIZE_FORMAT_PATTERNS: list = [
        # **Answer: xyz** — bold wrapper around label+content (must come first)
        re.compile(r"\*\*(?:Answer|Final Answer|ANSWER)\s*(?::|：)\s*(.*?)\*\*", re.DOTALL),
        # **Answer:** or **Answer ** or **Final Answer:** with bold markers
        re.compile(r"\*\*(?:Answer|Final Answer|ANSWER)\s*(?::|：|\s)\s*\*\*\s*"),
        # **Answer: — bold prefix without closing before content
        re.compile(r"\*\*(?:Answer|Final Answer|ANSWER)\s*(?::|：|\s)\s*"),
        # Markdown heading answer lines
        re.compile(r"^#+\s*(?:Answer|Final Answer|ANSWER)\s*[:：]?\s*\n?", re.MULTILINE),
    ]
    _SANITIZE_ANSWER_IS_PREFIX_RE = re.compile(
        r"^(?:The answer is|My answer is|Final answer is|Answer is)\s*[:：]\s*",
        re.IGNORECASE,
    )
    _SANITIZE_BOLD_WRAPPER_RE = re.compile(r"^\*\*(.+?)\*\*$", re.DOTALL)
    _SANITIZE_TRAILING_REASONING_RE = re.compile(
        r"\n+(?:(?:This is|This was|Based on|I found|I need|The evidence|The search|According to|From the|Let me|Note:|Source:|Evidence:).*)$",
        re.DOTALL,
    )
    _SANITIZE_MULTILINE_JSON_RE = re.compile(
        r"(?:\{[^{}]*\n[^{}]*\}|\[[^\[\]]*\n[^\[\]]*\])", re.DOTALL,
    )
    _SANITIZE_FENCED_CODE_RE = re.compile(
        r"```(?:json|python|text)?\s*\n?.*?\n?```", re.DOTALL,
    )
    _SANITIZE_BARE_JSON_LITERAL_RE = re.compile(
        r"^\s*(?:\{\s*\}|\[\s*\]|null|undefined)\s*$", re.MULTILINE,
    )

    def _is_garbage_answer(self, answer: str) -> bool:
        """Detect if answer is JSON garbage / code block residue."""
        if not answer or not answer.strip():
            return True
        stripped = answer.strip()
        # Pure JSON-like literals
        if stripped in ('{}', '[]', 'null', 'undefined', 'None', '""', "''"):
            return True
        # Code fenced blocks
        if stripped.startswith('```') and stripped.endswith('```'):
            return True
        # JSON object/array patterns with no natural language
        if (stripped.startswith('{') and stripped.endswith('}')) or \
           (stripped.startswith('[') and stripped.endswith(']')):
            try:
                import json
                json.loads(stripped)
                return True  # Valid JSON = not a natural language answer
            except (json.JSONDecodeError, ValueError):
                pass
        # Very short meaningless strings (single char, punctuation, etc.)
        if len(stripped) <= 2 and stripped.lower() not in ('no', 'yes'):
            return True
        return False

    def _sanitize_answer_output(self, answer: str) -> str:
        """Phase 1B: Remove tool-call artifacts and reasoning traces from *answer*.

        A pure regex-based cleanup applied before D-layer answer resolution.
        Conservative: if sanitization empties the string, the original is returned.
        """
        if not answer:
            return answer

        cleaned = answer

        # 1. Remove tool call patterns.
        for pat in self._SANITIZE_TOOL_CALL_PATTERNS:
            cleaned = pat.sub("", cleaned)

        # 1b. Remove fenced code blocks (```json...```, ```...```).
        cleaned = self._SANITIZE_FENCED_CODE_RE.sub("", cleaned)

        # 2. Remove multi-line JSON blocks (objects/arrays spanning newlines).
        cleaned = self._SANITIZE_MULTILINE_JSON_RE.sub("", cleaned)

        # 2b. Remove bare JSON literals ({}, [], null, undefined).
        cleaned = self._SANITIZE_BARE_JSON_LITERAL_RE.sub("", cleaned)

        # 3. Remove formatting headers ("**Answer:**", "## Answer", etc.).
        for pat in self._SANITIZE_FORMAT_PATTERNS:
            cleaned = pat.sub("", cleaned)

        # 4. Remove bold answer prefix patterns — strip remaining stray ** markers
        #    that wrapped the entire answer (e.g. "**Hank Azaria**").
        bold_match = self._SANITIZE_BOLD_WRAPPER_RE.match(cleaned.strip())
        if bold_match:
            cleaned = bold_match.group(1)

        # 5. Remove "The answer is:" style prefix.
        cleaned = self._SANITIZE_ANSWER_IS_PREFIX_RE.sub("", cleaned)

        # 6. Remove reasoning-trace lines only if they precede the substantive
        #    answer (i.e. remove leading reasoning, not embedded references).
        lines = cleaned.split("\n")
        first_substantive = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if self._SANITIZE_REASONING_PREFIX_RE.match(stripped):
                first_substantive = i + 1
            else:
                break
        if first_substantive > 0:
            cleaned = "\n".join(lines[first_substantive:])

        # 7. Truncate trailing reasoning after newline — only when the first
        #    line looks like a concise answer (< 100 chars) to avoid
        #    over-truncating legitimate multi-line answers.
        cleaned = cleaned.strip()
        first_line = cleaned.split("\n", 1)[0] if "\n" in cleaned else cleaned
        if len(first_line) < 100 and "\n" in cleaned:
            truncated = self._SANITIZE_TRAILING_REASONING_RE.sub("", cleaned)
            if truncated.strip():
                cleaned = truncated

        # 8. Final whitespace cleanup.
        cleaned = cleaned.strip()

        # Safety: never return empty if original had content.
        return cleaned if cleaned else answer

    async def _resolve_loop_answer(
        self,
        query: str,
        answer: str,
        intent: str,
        data_reqs: Optional["DataRequirements"],
        context: "SearchContext",
    ) -> str:
        """Answer resolution stack for the prior-warmed loop path (Phase 4.9).

        The loop owns retrieval and drafting, but its single-shot <ANSWER>
        span bypasses the exit checks the legacy split path ran as Phases
        4.6-4.8 (self-correct, forced guess, span calibration). This stack
        restores that exit discipline against the evidence the loop actually
        read, in four independently switchable layers:

        - D0 hygiene: reject chain-of-thought narration as the answer and
          rescue with one best-effort span call;
        - D3 slot retry: one constrained re-ask when the target-slot verifier
          rejects the answer's type;
        - D2 typed comparison: deterministic date/number comparison for
          comparison questions;
        - D1 resolution: re-anchor the final span verbatim on the evidence at
          the granularity the question's target slot asks for.

        Every layer is conservative: a replacement must pass the verbatim
        gate and type checks, otherwise the previous answer is kept.
        """
        self._record_context_telemetry(
            context,
            loop_hygiene_leak_detected=False,
            slot_retry_used=False,
            typed_comparison_checked=False,
            answer_resolution_used=False,
            forced_guess_used=False,
        )
        evidence = self._loop_evidence_text(context)
        # Fallback: also try context.telemetry evidence_snippets directly
        if not evidence.strip():
            telemetry = getattr(context, "telemetry", None)
            if isinstance(telemetry, dict):
                snippets = telemetry.get("evidence_snippets") or []
                evidence = "\n\n".join(s for s in snippets if s)
        # Phase 1A: refusal rescue. The loop's answer contract is supposed to
        # forbid abstaining on partial evidence, but it still refuses on a
        # minority of samples while the evidence it read holds the answer, and
        # the legacy split path's forced-guess last resort is unreachable from
        # here. So make one best-effort attempt from that evidence. Gated on
        # the answer policy, keeping the honest "no results" contract as the
        # default product behaviour, and never persisted as knowledge.
        if self._is_rescuable_refusal(answer):
            if not evidence.strip() or not self._allows_forced_guess():
                return answer
            rescued = await self._forced_guess_from_evidence(
                query, evidence, data_reqs, context,
            )
            if not rescued or self._is_garbage_answer(rescued):
                rescued = await self._forced_guess_from_evidence_strict(
                    query, evidence, data_reqs, context,
                )
            if not rescued or self._is_garbage_answer(rescued):
                return answer
            await self._logger.info(
                f"[Phase 1A] refusal rescue: {rescued[:60]}"
            )
            answer = rescued
        # Phase 1B: sanitize tool-call / reasoning artifacts before D-layers.
        answer = self._sanitize_answer_output(answer)
        if not evidence.strip():
            return answer
        # Phase 1C: detect JSON garbage after sanitization — attempt forced synthesis.
        # NOTE: garbage recovery is UNCONDITIONAL (no _allows_forced_guess gate).
        # JSON/code garbage is never an acceptable output regardless of policy.
        if self._is_garbage_answer(answer):
            forced = await self._forced_guess_from_evidence(
                query, evidence, data_reqs, context,
            )
            if forced and not self._is_garbage_answer(forced):
                answer = forced
            else:
                # Retry with stricter prompt if first attempt failed
                forced_retry = await self._forced_guess_from_evidence_strict(
                    query, evidence, data_reqs, context,
                )
                if forced_retry and not self._is_garbage_answer(forced_retry):
                    answer = forced_retry
            if self._is_garbage_answer(answer):
                return answer
        if _LOOP_ANSWER_HYGIENE:
            answer = await self._hygiene_rescue_answer(
                query, answer, evidence, data_reqs, context,
            )
        if _SLOT_VERIFY_RETRY:
            answer = await self._slot_verify_retry(
                query, answer, evidence, data_reqs, context,
            )
        if _TYPED_COMPARISON and (
            (intent or "").lower() == "comparison"
            or self._looks_comparative_question(query)
        ):
            answer = await self._verify_comparison_answer(
                query, answer, evidence, data_reqs, context,
            )
        if _ANSWER_RESOLUTION:
            answer = await self._resolve_answer_span(
                query, answer, evidence, intent, data_reqs, context,
            )
        return answer

    async def _hygiene_rescue_answer(
        self,
        query: str,
        answer: str,
        evidence: str,
        data_reqs: Optional["DataRequirements"],
        context: "SearchContext",
    ) -> str:
        """D0: replace a leaked-narration answer with one best-effort span."""
        short = self._extract_answer_span(answer)
        if not short or not self._is_reasoning_leak_answer(short):
            return answer
        self._record_context_telemetry(
            context, loop_hygiene_leak_detected=True, loop_hygiene_leak_span=short[:200],
        )
        await self._logger.info(f"[Phase 4.9:D0] reasoning leak in answer: {short[:80]!r}")
        expected = (data_reqs.expected_answer_type if data_reqs else "") or "unconstrained"
        target_slot = (data_reqs.target_slot if data_reqs else "") or ""
        prompt = (
            "Answer the question with the single most plausible minimal span "
            "supported by the evidence. Do not narrate, do not explain, do not "
            "refuse.\n\n"
            f"Question: {query}\n"
            f"Expected answer type: {expected}\n"
            + (f"Target relation: {target_slot}\n" if target_slot else "")
            + f"\nEvidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Reply with exactly one line: **Answer: <span>**"
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.9:D0] rescue failed: {exc}")
            return answer
        candidate = self._clean_answer_candidate(
            self._extract_answer_span(resp.content or "")
        )
        if (
            not candidate
            or self._is_no_answer_value(candidate)
            or self._is_reserved_answer_span(candidate)
            or self._is_reasoning_leak_answer(candidate)
        ):
            return answer
        self._record_context_telemetry(context, loop_hygiene_rescue_used=True)
        await self._logger.info(f"[Phase 4.9:D0] rescued answer: {candidate[:80]!r}")
        return self._replace_answer_span(answer, candidate)

    _SLOT_RETRY_REASONS: frozenset = frozenset({
        "expected_yes_no", "expected_year", "expected_date", "expected_number",
        "expected_list", "overlong_entity_answer", "reserved_label_answer",
    })

    async def _slot_verify_retry(
        self,
        query: str,
        answer: str,
        evidence: str,
        data_reqs: Optional["DataRequirements"],
        context: "SearchContext",
    ) -> str:
        """D3: one constrained re-ask when the slot verifier rejects the type.

        Turns the previously telemetry-only target-slot verification into an
        active check: on a type-level rejection (wrong answer shape, not a
        judgement about content) a single re-ask restates the expected type
        and the failure, and the replacement is accepted only when it passes
        the same type check.
        """
        record = self._verify_target_slot_answer(query, answer, evidence, data_reqs)
        self._record_context_telemetry(context, **record)
        reason = record.get("target_slot_failure_reason") or ""
        if record.get("target_slot_verified") or reason not in self._SLOT_RETRY_REASONS:
            return answer
        short = self._extract_answer_span(answer)
        expected = ((data_reqs.expected_answer_type if data_reqs else "") or "").lower()
        target_slot = (data_reqs.target_slot if data_reqs else "") or ""
        await self._logger.info(
            f"[Phase 4.9:D3] slot check failed ({reason}); one constrained re-ask"
        )
        prompt = (
            "A draft answer failed a type check. Produce the corrected minimal "
            "answer span from the evidence.\n\n"
            f"Question: {query}\n"
            f"Draft answer: {short}\n"
            f"Problem: the answer must be of type '{expected or 'minimal span'}' "
            f"(check failed: {reason}).\n"
            + (f"Target relation: {target_slot}\n" if target_slot else "")
            + f"\nEvidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Reply with exactly one line: **Answer: <span>**"
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.9:D3] slot retry failed: {exc}")
            return answer
        candidate = self._clean_answer_candidate(
            self._extract_answer_span(resp.content or "")
        )
        if (
            not candidate
            or self._is_no_answer_value(candidate)
            or self._is_reserved_answer_span(candidate)
            or self._is_reasoning_leak_answer(candidate)
        ):
            return answer
        type_ok, _ = self._answer_matches_expected_type(candidate, expected, query)
        if not type_ok:
            return answer
        if expected not in {"yes_no", ""} and not self._is_verbatim_span(candidate, evidence):
            return answer
        self._record_context_telemetry(
            context, slot_retry_used=True,
            slot_retry_before=short[:200], slot_retry_after=candidate[:200],
        )
        await self._logger.info(
            f"[Phase 4.9:D3] slot retry: {short[:60]!r} -> {candidate[:60]!r}"
        )
        return self._replace_answer_span(answer, candidate)

    @staticmethod
    def _looks_comparative_question(query: str) -> bool:
        """Heuristic for comparison questions the intent classifier may miss.

        Requires both a comparative/superlative marker and an explicit
        alternative (" or "/"both"), so plain lookups with incidental
        adjectives do not trigger the comparison verifier.
        """
        text = f" {query.lower()} "
        has_marker = bool(re.search(
            r"\b(?:more|fewer|less|older|younger|earlier|later|first|longer|"
            r"shorter|taller|higher|larger|smaller|bigger|newer|same|"
            r"(?:old|young|earli|lat|long|short|tall|high|larg|small|big|new)est)\b",
            text,
        ))
        return has_marker and (" or " in text or " both " in text)

    @staticmethod
    def _parse_comparable_value(raw: str) -> Optional[Tuple[str, float]]:
        """Parse a value string into a comparable ``(kind, key)`` pair.

        Dates (full or bare year) map onto a single "date" timeline so that
        "12 May 1966" and "1970" stay mutually comparable; anything else with
        a leading numeric quantity becomes a "number". Returns ``None`` when
        no deterministic ordering key can be extracted.
        """
        text = re.sub(r"\s+", " ", str(raw or "")).strip().strip(".,")
        if not text:
            return None
        cleaned = text.replace(",", "")
        for fmt in ("%d %B %Y", "%B %d %Y", "%d %b %Y", "%b %d %Y", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(cleaned, fmt)
                return ("date", dt.timestamp())
            except ValueError:
                continue
        year_match = re.fullmatch(r"(1[0-9]{3}|20[0-9]{2})", cleaned)
        if year_match:
            return ("date", datetime(int(year_match.group(1)), 7, 1).timestamp())
        num_match = re.match(r"^[^\d\-]{0,3}(-?\d+(?:\.\d+)?)", cleaned)
        if num_match:
            return ("number", float(num_match.group(1)))
        return None

    async def _verify_comparison_answer(
        self,
        query: str,
        answer: str,
        evidence: str,
        data_reqs: Optional["DataRequirements"],
        context: "SearchContext",
    ) -> str:
        """D2: deterministic typed verification for comparison questions.

        Free-form synthesis miscounts and misorders ("neither, both have 1").
        One structured call extracts the per-entity values; the winner is then
        computed deterministically from parsed dates/numbers, and the draft is
        overridden only when every value parses cleanly and the winner is
        strictly unique — ambiguity always keeps the draft.
        """
        short = self._extract_answer_span(answer)
        if not short or self._is_no_answer_value(short):
            return answer
        self._record_context_telemetry(context, typed_comparison_checked=True)
        prompt = (
            "Extract the comparison asked by the question and each compared "
            "entity's value from the evidence.\n\n"
            f"Question: {query}\n\n"
            f"Evidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Reply ONLY with JSON:\n"
            '{"mode": "select" or "boolean",\n'
            ' "prefer": "largest" or "smallest",\n'
            ' "relation": "same" or "different",\n'
            ' "entities": [{"name": "...", "value": "<value from evidence>", '
            '"comparable": "<value converted to the unit the question compares, '
            'e.g. a year, a date, a count>"}]}\n'
            "Notes: mode=select when the question picks one entity (prefer says "
            "which side of the ordering wins, e.g. 'younger' prefers the "
            "largest birth date); mode=boolean when the question asks whether "
            "the values are the same. Copy values from the evidence; leave "
            "comparable empty if the evidence does not state the value."
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            data = self._extract_json_object((resp.content or "").strip()) or {}
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.9:D2] comparison extract failed: {exc}")
            return answer
        entities = [
            e for e in (data.get("entities") or [])
            if isinstance(e, dict) and (e.get("name") or "").strip()
        ]
        if len(entities) < 2:
            return answer
        parsed: List[Tuple[str, Tuple[str, float]]] = []
        for e in entities:
            value = self._parse_comparable_value(
                e.get("comparable") or e.get("value") or ""
            )
            if value is None:
                return answer  # any unparseable value -> keep the draft
            parsed.append(((e.get("name") or "").strip(), value))
        kinds = {kind for _, (kind, _) in parsed}
        if len(kinds) != 1:
            return answer
        mode = str(data.get("mode") or "select").lower()
        candidate = ""
        if mode == "boolean":
            keys = {key for _, (_, key) in parsed}
            equal = len(keys) == 1
            relation = str(data.get("relation") or "same").lower()
            candidate = ("Yes" if equal else "No") if relation == "same" else ("No" if equal else "Yes")
            if self._extract_yes_no(short).lower() == candidate.lower():
                return answer
        else:
            prefer = str(data.get("prefer") or "").lower()
            if prefer not in {"largest", "smallest"}:
                return answer
            ordered = sorted(parsed, key=lambda item: item[1][1], reverse=(prefer == "largest"))
            if ordered[0][1][1] == ordered[1][1][1]:
                return answer  # tie -> no strict winner
            winner = ordered[0][0]
            winner_norm = re.sub(r"\W+", " ", winner.lower()).strip()
            short_norm = re.sub(r"\W+", " ", short.lower()).strip()
            if not winner_norm or winner_norm in short_norm or short_norm in winner_norm:
                return answer  # draft already names the computed winner
            if not self._is_verbatim_span(winner, evidence):
                return answer
            candidate = winner
        self._record_context_telemetry(
            context, typed_comparison_overridden=True,
            typed_comparison_before=short[:200], typed_comparison_after=candidate[:200],
        )
        await self._logger.info(
            f"[Phase 4.9:D2] comparison override: {short[:60]!r} -> {candidate[:60]!r}"
        )
        return self._replace_answer_span(answer, candidate)

    _CANONICAL_FORM_TYPES: frozenset = frozenset({
        "person", "organization", "work_title", "single_entity",
    })

    @staticmethod
    def _shares_content_token(a: str, b: str) -> bool:
        """Coreference gate: do two spans share at least one content token?

        Guards answer re-anchoring against entity drift ("Hordaland" ->
        "Bergen"): a legitimate re-naming of the same referent keeps at least
        one content word ("Bob Iger" / "Robert A. Iger" share "iger"), while
        a switch to a different entity shares none.
        """
        def tokens(s: str) -> Set[str]:
            return {
                w for w in re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
                if len(w) > 1 and w not in _STOP_WORDS
            }
        ta, tb = tokens(a), tokens(b)
        return bool(ta and tb and ta & tb)

    _ROLE_PREFIX_TOKENS: frozenset = frozenset({
        "president", "congressman", "congresswoman", "senator", "governor",
        "general", "major", "colonel", "captain", "admiral", "commander",
        "sir", "lord", "lady", "dame", "dr", "doctor", "professor", "chief",
        "ceo", "chairman", "mayor", "judge", "justice", "reverend", "king",
        "queen", "prince", "princess", "us", "u.s.",
    })

    @classmethod
    def _is_role_prefixed_variant(cls, candidate: str, draft: str) -> bool:
        """Reject candidates that merely prepend a role/honorific to the draft.

        "Charlie Wilson" -> "U.S. Congressman Charlie Wilson" adds a closed-
        class role prefix, which answer-span conventions treat as part of the
        description, not the name. Additive prefixes outside this closed
        class ("1996 NBA Slam Dunk Contest") are legitimate refinements and
        are not rejected.
        """
        cand = re.sub(r"\s+", " ", candidate).strip().lower()
        drft = re.sub(r"\s+", " ", draft).strip().lower()
        if not cand.endswith(drft) or cand == drft:
            return False
        prefix = cand[: len(cand) - len(drft)]
        prefix_tokens = [t for t in re.sub(r"[^a-z0-9. ]", " ", prefix).split() if t]
        return bool(prefix_tokens) and all(
            t.strip(".") in cls._ROLE_PREFIX_TOKENS or t in cls._ROLE_PREFIX_TOKENS
            for t in prefix_tokens
        )

    @staticmethod
    def _is_suffix_extension(candidate: str, draft: str) -> bool:
        """Reject candidates that merely append trailing tokens to the draft.

        Observed net-negative pattern: an already-minimal draft gets extended
        with qualifiers the question does not ask for ("CBS" -> "CBS
        television", "Royal Air Force" -> "Royal Air Force (RAF)"). Prepends
        and internal insertions ("1996 NBA Slam Dunk Contest", "dice, cards,
        and boards") remain allowed — those refine rather than qualify.
        """
        def norm(value: str) -> str:
            return re.sub(r"[^a-z0-9 ]", " ", value.lower())

        cand = re.sub(r"\s+", " ", norm(candidate)).strip()
        drft = re.sub(r"\s+", " ", norm(draft)).strip()
        return bool(drft) and cand != drft and cand.startswith(drft + " ")

    _QUANTITY_UNIT_RE = re.compile(
        r"(?:[%％$€£¥]|\b(?:percent|percentage|thousand|million|billion|trillion|"
        r"usd|eur|gbp|cny|rmb|dollars?|euros?|yuan|qps|kqps|tflops?|gflops?|"
        r"ops(?:/s)?|km|kilometers?|kilometres?|meters?|metres?|kg|kilograms?|"
        r"hours?|days?|years?)\b|"
        r"(?:百分比|百分之|百万|千万|亿|万|美元|欧元|英镑|人民币|元|公里|千米|米|"
        r"公斤|千克|小时|天|年))",
        re.IGNORECASE,
    )

    @classmethod
    def _is_compact_quantity_with_unit(cls, value: str) -> bool:
        """Return whether *value* is a bounded numeric span with an explicit unit."""
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if not text or len(text) > 80:
            return False
        starts_with_number = bool(re.match(
            r"^(?:[$€£¥]|USD|EUR|GBP|CNY|RMB)?\s*[+-]?\d", text,
            flags=re.IGNORECASE,
        ))
        return starts_with_number and bool(cls._QUANTITY_UNIT_RE.search(text))

    @staticmethod
    def _number_answer_requires_unit(
        query: str,
        data_reqs: Optional["DataRequirements"],
    ) -> bool:
        """Infer whether a numeric answer is incomplete without its source unit."""
        signals = " ".join([
            query or "",
            (data_reqs.target_slot if data_reqs else "") or "",
            *((data_reqs.answer_constraints if data_reqs else []) or []),
        ]).lower()
        return bool(re.search(
            r"revenue|income|price|cost|amount|monetary|currency|percentage|"
            r"percent|throughput|bandwidth|distance|length|height|weight|duration|"
            r"营收|收入|金额|货币|价格|成本|百分比|吞吐|带宽|距离|长度|高度|重量|时长",
            signals,
        ))

    @staticmethod
    def _preserves_target_form(
        candidate: str,
        draft: str,
        data_reqs: Optional["DataRequirements"],
    ) -> bool:
        """Keep target-slot-specific surface forms such as complete filenames."""
        if data_reqs is None:
            return True
        signals = " ".join([
            data_reqs.target_slot or "",
            *(data_reqs.answer_constraints or []),
        ]).lower()
        if not re.search(r"filename|file name|文件名", signals):
            return True
        draft_extension = re.search(r"\.[a-z0-9]{1,12}$", draft.strip(), re.IGNORECASE)
        if not draft_extension:
            return True
        candidate_extension = re.search(
            r"\.[a-z0-9]{1,12}$", candidate.strip(), re.IGNORECASE,
        )
        return bool(
            candidate_extension
            and candidate_extension.group(0).lower()
            == draft_extension.group(0).lower()
        )

    @staticmethod
    def _preserves_numeric_tokens(candidate: str, draft: str) -> bool:
        """Prevent answer re-anchoring from silently changing numeric identifiers."""
        def numbers(value: str) -> Set[str]:
            return {
                token.replace(",", "").lstrip("0") or "0"
                for token in re.findall(r"\d[\d,]*(?:\.\d+)?", value or "")
            }

        draft_numbers = numbers(draft)
        return not draft_numbers or draft_numbers <= numbers(candidate)

    @staticmethod
    def _is_micro_edit(candidate: str, draft: str, max_edits: int = 2) -> bool:
        """Reject near-identical respellings of the draft (edit distance <= 2).

        The verbatim gate forces candidates to occur in the evidence, so when
        the model proposes a variant differing from the draft by a character
        or two it is usually anchoring on an evidence-side typo ("Martin
        Scorsese" -> "Martin Scorcese"). Such micro-edits carry no semantic
        information and can only lose exact-match credit.
        """
        a = re.sub(r"\s+", " ", candidate).strip().lower()
        b = re.sub(r"\s+", " ", draft).strip().lower()
        if a == b or abs(len(a) - len(b)) > max_edits:
            return False
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1] <= max_edits

    async def _resolve_answer_span(
        self,
        query: str,
        answer: str,
        evidence: str,
        intent: str,
        data_reqs: Optional["DataRequirements"],
        context: "SearchContext",
    ) -> str:
        """D1: evidence-anchored answer resolution (final form selection).

        Synthesis tends to echo the question's surface form of an entity
        ("bob iger") while the evidence names it differently in the sentence
        that states the asked relation ("Robert A. Iger"), or to attach
        granularity the question did not ask for ("panama city panama" for a
        city slot). One structured call proposes two verbatim candidates —
        the relational mention (how the evidence sentence stating the asked
        relation writes the answer) and the minimal slot-granularity span —
        and a deterministic gate picks the first candidate that is verbatim
        in the evidence, type-consistent, and coreferent with the draft
        (shared content token, guarding against entity drift). Candidate
        order comes from the expected answer type: entity-like types prefer
        the relational mention, everything else prefers the minimal span.
        When no candidate passes, the draft is kept unchanged.
        """
        if intent and intent.lower() not in self._SPAN_CALIBRATION_INTENTS:
            return answer
        expected = ((data_reqs.expected_answer_type if data_reqs else "") or "").lower()
        if expected == "yes_no" or self._looks_yes_no_question(query):
            return answer
        short = self._extract_answer_span(answer)
        if not short or self._is_no_answer_value(short):
            return answer
        target_slot = (data_reqs.target_slot if data_reqs else "") or ""
        prompt = (
            "You are selecting the final answer span for a question, anchored "
            "verbatim on the evidence.\n\n"
            f"Question: {query}\n"
            f"Draft answer: {short}\n"
            + (f"Target slot/relation: {target_slot}\n" if target_slot else "")
            + f"Expected answer type: {expected or 'unconstrained'}\n\n"
            f"Evidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Return JSON with two candidate spans, each copied VERBATIM "
            "(character-for-character) from the evidence:\n"
            '{"relational": "the span naming the answer exactly as it is '
            "written in the evidence sentence that states the relation the "
            'question asks about",\n'
            ' "minimal": "the shortest span answering exactly what the question '
            'asks, at exactly the granularity the target slot requests"}\n'
            "Rules:\n"
            "- Both spans must refer to the same answer as the draft; never "
            "switch to a related but different entity.\n"
            "- Drop qualifiers the question already implies: if it asks for a "
            "city, do not append the country or state; if it asks for a "
            "county, do not answer with a town inside it.\n"
            "- Never prepend roles, ranks or honorifics (President, "
            "Congressman, General) unless the question asks for the title.\n"
            "- A numeric monetary, percentage, or measured answer is incomplete "
            "without its magnitude and unit; keep both in the minimal span.\n"
            "- If the draft answer is already the best verbatim span, return "
            "it in both fields."
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            data = self._extract_json_object((resp.content or "").strip()) or {}
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.9:D1] resolution failed: {exc}")
            return answer
        relational = self._clean_answer_candidate(str(data.get("relational") or ""))
        minimal = self._clean_answer_candidate(str(data.get("minimal") or ""))
        quantity_unit_required = bool(re.search(r"\d", short)) and (
            self._number_answer_requires_unit(query, data_reqs)
        )
        if quantity_unit_required:
            ranked = sorted(
                [("minimal", minimal), ("relational", relational)],
                key=lambda item: not self._is_compact_quantity_with_unit(item[1]),
            )
        elif expected in self._CANONICAL_FORM_TYPES:
            ranked = [("relational", relational), ("minimal", minimal)]
        else:
            ranked = [("minimal", minimal), ("relational", relational)]
        short_norm = re.sub(r"\s+", " ", short).strip().lower()
        for choice, candidate in ranked:
            quantity_candidate = (
                quantity_unit_required
                and self._is_compact_quantity_with_unit(candidate)
            )
            if (
                not candidate
                or self._is_no_answer_value(candidate)
                or self._is_reserved_answer_span(candidate)
                or self._is_reasoning_leak_answer(candidate)
                or self._is_overlong_entity_answer(candidate)
                or not self._is_verbatim_span(candidate, evidence)
                or not self._shares_content_token(candidate, short)
                or not self._preserves_numeric_tokens(candidate, short)
                or not self._preserves_target_form(candidate, short, data_reqs)
                or self._is_role_prefixed_variant(candidate, short)
                or (
                    self._is_suffix_extension(candidate, short)
                    and not quantity_candidate
                )
                or self._is_micro_edit(candidate, short)
            ):
                continue
            type_ok, _ = self._answer_matches_expected_type(candidate, expected, query)
            if not type_ok:
                continue
            if re.sub(r"\s+", " ", candidate).strip().lower() == short_norm:
                return answer  # draft already is the selected span
            self._record_context_telemetry(
                context, answer_resolution_used=True,
                answer_resolution_choice=choice,
                answer_resolution_before=short[:200],
                answer_resolution_after=candidate[:200],
            )
            await self._logger.info(
                f"[Phase 4.9:D1] span resolved ({choice}): "
                f"{short[:60]!r} -> {candidate[:60]!r}"
            )
            return self._replace_answer_span(answer, candidate)
        return answer

    async def _forced_guess_answer(
        self,
        query: str,
        retrieval: "RetrievalResult",
        data_reqs: Optional["DataRequirements"],
        context: Optional["SearchContext"] = None,
    ) -> str:
        """Best-effort answer for benchmarks that give no abstention credit.

        Disabled unless ``SIRCHMUNK_REFUSAL_FALLBACK`` is set, so interactive
        and product behavior keeps the honest "no results" contract. When
        enabled, one extra synthesis call asks for the most plausible answer
        span supported by the partial evidence. The result is flagged in
        telemetry and never persisted as knowledge, so a guessed answer cannot
        contaminate the knowledge store or later warm-start priors.
        """
        if not self._allows_forced_guess():
            return ""
        evidence = (retrieval.evidence or "").strip() if retrieval is not None else ""
        if not evidence:
            return ""
        expected = (data_reqs.expected_answer_type if data_reqs else "") or "unconstrained"
        target_slot = (data_reqs.target_slot if data_reqs else "") or ""
        prompt = (
            "Answer the question with the single most plausible span supported "
            "by the evidence. The evidence may be incomplete; do not refuse and "
            "do not explain. If several candidates fit, pick the best supported "
            "one.\n\n"
            f"Question: {query}\n"
            f"Expected answer type: {expected}\n"
            + (f"Target relation: {target_slot}\n" if target_slot else "")
            + f"\nEvidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Reply with exactly one line: **Answer: <span>**"
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
        except Exception as exc:
            await self._logger.warning(f"[Phase 4.6] forced-guess failed: {exc}")
            return ""
        candidate = self._clean_answer_candidate(
            self._extract_answer_span(resp.content or "")
        )
        if not candidate or self._is_no_answer_value(candidate) or self._is_reserved_answer_span(candidate):
            return ""
        self._record_context_telemetry(
            context, forced_guess_used=True, forced_guess_answer=candidate,
        )
        await self._logger.info(f"[Phase 4.6] forced-guess answer: {candidate[:60]}")
        return f"**Answer: {candidate}**"

    async def _forced_guess_from_evidence(
        self,
        query: str,
        evidence: str,
        data_reqs: Optional["DataRequirements"] = None,
        context: Optional["SearchContext"] = None,
    ) -> Optional[str]:
        """Last-resort: extract a concise answer from available evidence when loop output is garbage.

        Similar to ``_forced_guess_answer`` but operates on the loop evidence
        text directly (no RetrievalResult wrapper). Returns a sanitized answer
        string or None.
        """
        if not evidence or len(evidence.strip()) < 50:
            return None
        expected = (data_reqs.expected_answer_type if data_reqs else "") or "unconstrained"
        target_slot = (data_reqs.target_slot if data_reqs else "") or ""
        prompt = (
            "Answer the question with ONLY the minimal answer span "
            "(a name, date, number, or yes/no). The evidence may be incomplete; "
            "do not refuse and do not explain. No JSON, no code blocks.\n\n"
            f"Question: {query}\n"
            f"Expected answer type: {expected}\n"
            + (f"Target relation: {target_slot}\n" if target_slot else "")
            + f"\nEvidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Reply with exactly one line: **Answer: <span>**"
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
        except Exception as exc:
            await self._logger.warning(f"[Phase 1C] forced-guess-from-evidence failed: {exc}")
            return None
        candidate = self._clean_answer_candidate(
            self._extract_answer_span(resp.content or "")
        )
        if not candidate or self._is_no_answer_value(candidate) or self._is_reserved_answer_span(candidate):
            return None
        self._record_context_telemetry(
            context, forced_guess_used=True, forced_guess_answer=candidate,
        )
        await self._logger.info(f"[Phase 1C] forced-guess-from-evidence: {candidate[:60]}")
        return candidate

    async def _forced_guess_from_evidence_strict(
        self,
        query: str,
        evidence: str,
        data_reqs: Optional["DataRequirements"] = None,
        context: Optional["SearchContext"] = None,
    ) -> Optional[str]:
        """Stricter retry for forced guess when first attempt returns garbage.

        Uses an even more explicit prompt that forbids any non-natural-language
        output. This is the last resort before accepting a garbage answer.
        """
        if not evidence or len(evidence.strip()) < 50:
            return None
        expected = (data_reqs.expected_answer_type if data_reqs else "") or "unconstrained"
        prompt = (
            "Output ONLY a name, date, number, or short phrase. "
            "Absolutely NO JSON, NO code, NO curly braces, NO square brackets, "
            "NO markdown, NO explanation. Just the raw answer words.\n\n"
            f"Question: {query}\n"
            f"Expected answer type: {expected}\n"
            f"\nEvidence:\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "Reply with exactly one line: **Answer: <span>**"
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
        except Exception as exc:
            await self._logger.warning(f"[Phase 1C] forced-guess-strict failed: {exc}")
            return None
        candidate = self._clean_answer_candidate(
            self._extract_answer_span(resp.content or "")
        )
        if not candidate or self._is_no_answer_value(candidate) or self._is_reserved_answer_span(candidate):
            return None
        self._record_context_telemetry(
            context, forced_guess_used=True, forced_guess_answer=candidate,
        )
        await self._logger.info(f"[Phase 1C] forced-guess-strict: {candidate[:60]}")
        return candidate

    def _refusal_fallback_answer(
        self,
        answer: str,
        evidence: str,
        context: Optional["SearchContext"] = None,
    ) -> Optional[str]:
        """Report a supported span instead of refusing, when policy allows it.

        Off by default, so product behavior keeps the honest "no results"
        contract. A consumer whose scoring gives no credit for abstention (see
        ``AnswerPolicy``) opts in; when synthesis already produced a valid short
        answer span backed by non-empty evidence, that span is returned instead
        of the refusal. The substitution is recorded in telemetry and the caller
        must not persist such answers as knowledge.
        """
        if not self._prefers_span_over_refusal():
            return None
        if not (evidence or "").strip() or not answer or answer == _NO_RESULTS_MESSAGE:
            return None
        short = self._extract_answer_span(answer)
        if not short or self._is_no_answer_value(short) or self._is_reserved_answer_span(short):
            return None
        self._record_context_telemetry(context, fallback_best_candidate=True)
        return answer

    @classmethod
    def _verify_target_slot_answer(
        cls,
        query: str,
        answer: str,
        evidence: str,
        data_reqs: Optional[DataRequirements],
    ) -> Dict[str, Any]:
        target_slot = (data_reqs.target_slot if data_reqs else "") or ""
        expected = ((data_reqs.expected_answer_type if data_reqs else "") or "").lower()
        short = cls._extract_answer_span(answer)
        record: Dict[str, Any] = {
            "target_slot": target_slot,
            "target_slot_expected_type": expected,
            "target_slot_answer": short,
            "target_slot_verified": True,
            "target_slot_failure_reason": "",
        }
        if not target_slot and not expected:
            record["target_slot_failure_reason"] = "no_target_slot"
            return record
        if not short or answer == _NO_RESULTS_MESSAGE or cls._is_no_answer_value(short):
            record["target_slot_verified"] = False
            record["target_slot_failure_reason"] = "no_answer"
            return record
        if cls._is_reserved_answer_span(short):
            record["target_slot_verified"] = False
            record["target_slot_failure_reason"] = "reserved_label_answer"
            return record
        type_ok, reason = cls._answer_matches_expected_type(short, expected, query)
        if not type_ok:
            record["target_slot_verified"] = False
            record["target_slot_failure_reason"] = reason
            return record
        if expected in {"single_entity", "person", "organization", "work_title"} and cls._is_overlong_entity_answer(short):
            record["target_slot_verified"] = False
            record["target_slot_failure_reason"] = "overlong_entity_answer"
            return record
        if expected not in {"yes_no", ""}:
            answer_norm = re.sub(r"\W+", " ", short.lower()).strip()
            evidence_norm = re.sub(r"\W+", " ", (evidence or "").lower()).strip()
            record["target_slot_answer_in_evidence"] = bool(answer_norm and answer_norm in evidence_norm)
        return record

    @classmethod
    def _answer_matches_expected_type(cls, answer: str, expected: str, query: str) -> Tuple[bool, str]:
        if not expected:
            return True, ""
        text = answer.strip()
        lower = text.lower()
        if expected == "yes_no" or cls._looks_yes_no_question(query):
            return (bool(cls._extract_yes_no(text)), "expected_yes_no")
        if expected == "year":
            # Accept any plausible historical year (1000-2099): gold years
            # before 1800 are common ("founded in 1755").
            return (bool(re.fullmatch(r"(?:1[0-9]|20)\d{2}", lower)), "expected_year")
        if expected == "date":
            has_date = bool(re.search(r"\b(?:1[0-9]|20)\d{2}\b", lower) or re.search(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b", lower))
            return (has_date, "expected_date")
        if expected == "number":
            return (bool(re.search(r"\d", lower)), "expected_number")
        if expected == "list":
            return (bool(re.search(r"\b(?:and|or)\b|[,;]", text, flags=re.I)), "expected_list")
        if expected in {"single_entity", "person", "organization", "location", "work_title"}:
            if cls._is_reserved_answer_span(text) or cls._is_no_answer_value(text):
                return False, f"expected_{expected}"
            return True, ""
        return True, ""

    @staticmethod
    def _is_overlong_entity_answer(answer: str) -> bool:
        cleaned = re.sub(r"\s+", " ", answer).strip()
        return len(cleaned.split()) > 16 or len(cleaned) > 160

    async def _summarise_fast_fallback(
        self, query: str, context: "SearchContext",
    ) -> Tuple[str, bool]:
        """Generate an answer using the FAST summary prompt with fallback evidence.

        Reuses the existing ``ROI_RESULT_SUMMARY`` prompt, feeding it the
        standard fallback text so that the LLM answers from its own knowledge.
        """
        answer_prompt = ROI_RESULT_SUMMARY.format(
            user_input=query,
            text_content=self._LLM_FALLBACK_EVIDENCE,
        )
        answer_resp = await self.llm.achat(
            messages=[{"role": "user", "content": answer_prompt}],
            stream=True,
        )
        self.llm_usages.append(answer_resp.usage)
        if answer_resp.usage and isinstance(answer_resp.usage, dict):
            context.add_llm_tokens(
                answer_resp.usage.get("total_tokens", 0), usage=answer_resp.usage,
            )
        answer, _, _ = self._parse_summary_response(answer_resp.content or "")
        return answer, False  # Never save fallback answers

    # ------------------------------------------------------------------
    # Agentic retrieval pipeline (DEEP mode)
    # ------------------------------------------------------------------

    import re as _re_module  # noqa: E402 – deferred to avoid top-level pollution

    # Compiled patterns for hop-type detection (class-level, compiled once).
    _HOP_COMPARISON_PATTERNS = [
        _re_module.compile(r"\bwhich of the (two|2)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\bboth\s+.+?\s+and\s+", _re_module.IGNORECASE),
        _re_module.compile(r"\bmore\b.+\bor\b.+\b(more|less)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\b(older|younger|taller|shorter|bigger|smaller|earlier|later|longer|shorter)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\bcompare\b", _re_module.IGNORECASE),
        _re_module.compile(r"\b(which|who)\s+(is|was|were|are)\s+(the\s+)?(more|most|less|least|bigger|smaller|older|younger|earlier|later)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\b(are|is)\s+.+\b(the same|different)\b", _re_module.IGNORECASE),
    ]
    _HOP_BRIDGE_PATTERNS = [
        _re_module.compile(r"\bthe\s+(director|author|writer|founder|creator|producer|composer|inventor|developer|designer|manager|owner|president|CEO|chairman|leader|star|actor|actress|singer|artist|painter|sculptor|architect|publisher|editor)\s+of\b", _re_module.IGNORECASE),
        _re_module.compile(r"\b(who|that)\s+(wrote|directed|founded|created|produced|composed|invented|developed|designed|manages?|owns?|leads?|stars?\s+in|acted\s+in|painted|published|edited|built|sang|performed)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\bborn\s+in\s+the\s+same\s+(city|country|town|state|year)\s+as\b", _re_module.IGNORECASE),
        _re_module.compile(r"\bthe\s+(city|country|town|state|university|school|company|band|team|film|movie|book|album|song|show)\s+(where|that|which|in which)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\b(member|employee|graduate|alumnus|alumna|resident|native|citizen)\s+of\s+the\s+same\b", _re_module.IGNORECASE),
        _re_module.compile(r"\bthe\s+.{2,40}\s+of\s+the\s+.{2,40}\s+(who|that|which)\b", _re_module.IGNORECASE),
        _re_module.compile(r"\bwhere\s+(did|does|was|is|were)\s+the\s+.{2,40}\s+(of|from|in)\b", _re_module.IGNORECASE),
    ]

    del _re_module  # clean up namespace after pattern compilation

    @classmethod
    def _detect_hop_type(cls, query: str) -> str:
        """Heuristic hop-type detection based on query structure.

        Uses compiled regex patterns to classify a query as 'comparison',
        'bridge', or 'single' hop — no LLM call, deterministic and fast.
        """
        if not query:
            return "single"
        # Check comparison patterns first (higher specificity)
        for pat in cls._HOP_COMPARISON_PATTERNS:
            if pat.search(query):
                return "comparison"
        # Check bridge patterns
        for pat in cls._HOP_BRIDGE_PATTERNS:
            if pat.search(query):
                return "bridge"
        return "single"

    async def _analyze_data_requirements(
        self, query: str, intent: str,
    ) -> DataRequirements:
        """Identify what data points the query needs before any retrieval."""
        try:
            prompt = DEEP_DATA_REQUIREMENTS.format(query=query, intent=intent)
            resp = await self.llm.achat(
                [{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            raw = (resp.content or "").strip()
            data = self._extract_json_object(raw)
            if data:
                reqs = DataRequirements(
                    data_points=data.get("data_points", [query]),
                    likely_sources=data.get("likely_sources", []),
                    formula=data.get("formula"),
                    time_period=data.get("time_period"),
                    intent=intent,
                    expected_answer_type=str(data.get("expected_answer_type") or ""),
                    target_slot=str(data.get("target_slot") or ""),
                    answer_constraints=[str(x) for x in data.get("answer_constraints", [])] if isinstance(data.get("answer_constraints"), list) else [],
                    hop_type=self._detect_hop_type(query) if _SEARCH_DEPTH_ENHANCEMENT else "single",
                )
                return reqs
        except Exception as exc:
            await self._logger.warning(
                f"[Phase 3] Data requirements analysis failed: {exc}"
            )
        return DataRequirements(
            data_points=[query], likely_sources=[], formula=None,
            time_period=None, intent=intent,
            expected_answer_type="",
            target_slot="",
            answer_constraints=[],
            hop_type=self._detect_hop_type(query) if _SEARCH_DEPTH_ENHANCEMENT else "single",
        )

    def _fast_track_requires_fallback(
        self,
        answer: str,
        context: Optional["SearchContext"],
    ) -> bool:
        """Return whether a dominant-route attempt lacks usable evidence."""
        if (
            not answer
            or answer == _NO_RESULTS_MESSAGE
            or self._is_rescuable_refusal(answer)
            or self._is_garbage_answer(answer)
        ):
            return True
        telemetry = getattr(context, "telemetry", None)
        if isinstance(telemetry, dict):
            sufficiency = str(
                telemetry.get("evidence_sufficiency") or ""
            ).strip().lower()
            if sufficiency in {"absent", "unsupported", "insufficient"}:
                return True
            snippets = telemetry.get("evidence_snippets") or []
            if not snippets and not getattr(context, "read_file_ids", set()):
                return True
        return False

    def _select_target_files(
        self,
        merged_files: List[str],
        scope: "_PathScope",
        artifacts: Optional["CompileArtifacts"],
        *,
        max_files: Optional[int] = None,
    ) -> List[str]:
        """Select top files for agentic retrieval, honoring requested top_k."""
        scoped = [fp for fp in merged_files if scope.contains(fp)]
        if not scoped:
            scoped = list(merged_files)

        # ``merged_files`` is already ordered by weighted RRF.  Older code
        # moved every tree-indexed file ahead of that ranking, which erased the
        # consensus signal from exact entities, lexical hits, and directory
        # semantics.  Tree availability now contributes inside the fusion
        # score, so selection must preserve the fused order.
        limit = max_files if max_files and max_files > 0 else self._AGENTIC_MAX_FILES
        return scoped[:limit]

    @contextlib.contextmanager
    def _phase(self, label: str):
        """Tag LLM usages appended within this block with *label*.

        Restores the previous phase on exit so nested or sequential phases
        attribute correctly. Purely observational: it only affects the
        ``_phase`` key stamped onto usage dicts, never control flow or budget.
        """
        previous = getattr(self, "_current_phase", "unattributed")
        self._current_phase = label
        try:
            yield
        finally:
            self._current_phase = previous

    @staticmethod
    def _record_context_telemetry(context: Optional["SearchContext"], **fields: Any) -> None:
        if context is None:
            return
        telemetry = getattr(context, "telemetry", None)
        if not isinstance(telemetry, dict):
            telemetry = {}
            setattr(context, "telemetry", telemetry)
        telemetry.update({key: value for key, value in fields.items() if value is not None})

    @classmethod
    def _evidence_coverage_terms(cls, query: str, data_reqs: Optional[DataRequirements]) -> set[str]:
        parts: List[str] = [query]
        if data_reqs is not None:
            parts.extend(str(item) for item in data_reqs.data_points or [])
            parts.extend(str(item) for item in data_reqs.likely_sources or [])
            parts.append(str(data_reqs.target_slot or ""))
            parts.extend(str(item) for item in data_reqs.answer_constraints or [])
        text = " ".join(parts).lower()
        stop = {
            "the", "and", "for", "that", "this", "with", "from", "what", "which", "where", "when",
            "who", "was", "were", "are", "is", "has", "have", "had", "does", "did", "its", "his",
            "her", "their", "about", "after", "before", "current", "specific", "answer", "return",
        }
        return {
            tok for tok in re.findall(r"[a-z0-9]{3,}", text)
            if tok not in stop
        }

    @classmethod
    def _file_requirement_coverage_score(cls, file_path: str, terms: set[str]) -> float:
        if not terms:
            return 0.0
        path = Path(file_path)
        title = re.sub(r"^\d+_", "", path.stem).replace("_", " ")
        text = " ".join([title, path.name, " ".join(path.parts[-3:])]).lower()
        file_tokens = set(re.findall(r"[a-z0-9]{3,}", text))
        if not file_tokens:
            return 0.0
        hits = terms & file_tokens
        substring_hits = {term for term in terms if term in text}
        score = len(hits) + 0.5 * len(substring_hits - hits)
        return round(score / max(len(terms), 1), 4)

    def _rerank_files_for_evidence_coverage(
        self,
        merged_files: List[str],
        query: str,
        data_reqs: Optional[DataRequirements],
        match_snippets: Optional[Dict[str, List[str]]] = None,
    ) -> Tuple[List[str], Dict[str, float]]:
        """Rerank files by evidence coverage using a dual scoring strategy.

        For files with meaningful names (e.g. ``Moscow_State_University.txt``),
        uses the existing filename-token scoring. For files with generic/
        meaningless names (e.g. ``wiki_00``), uses snippet-content scoring
        that examines the actual grep hit lines for query term coverage.

        Final score per file = max(filename_score, snippet_score), ensuring
        both .txt and JSON-shard scenarios produce useful rankings.
        """
        terms = self._evidence_coverage_terms(query, data_reqs)
        if not merged_files or not terms:
            return merged_files, {}
        order = {fp: idx for idx, fp in enumerate(merged_files)}

        # Filename-based scores (existing logic, always computed)
        filename_scores = {
            fp: self._file_requirement_coverage_score(fp, terms)
            for fp in merged_files
        }

        # Snippet-content scores (Phase 1A: format-agnostic)
        snippet_scores: Dict[str, float] = {}
        if _FORMAT_AGNOSTIC_RETRIEVAL and match_snippets:
            snippet_scores = self._score_files_by_snippet_content(
                match_snippets, query, data_reqs,
            )

        # Dual strategy: max(filename, snippet) per file
        scores: Dict[str, float] = {}
        for fp in merged_files:
            fn_score = filename_scores.get(fp, 0.0)
            sn_score = snippet_scores.get(fp, 0.0)
            scores[fp] = max(fn_score, sn_score)

        if not any(score > 0 for score in scores.values()):
            return merged_files, {}
        ranked = sorted(
            merged_files,
            key=lambda fp: (-scores.get(fp, 0.0), order.get(fp, 0)),
        )
        nonzero_scores = {fp: score for fp, score in scores.items() if score > 0}
        return ranked, dict(sorted(nonzero_scores.items(), key=lambda item: (-item[1], order.get(item[0], 0)))[:50])

    async def _select_pages_for_data(
        self,
        query: str,
        data_reqs: DataRequirements,
        section_map: str,
        evidence_so_far: str,
        fetched_pages: set,
        sections_meta: Optional[List[Dict[str, Any]]] = None,
        total_pages: Optional[int] = None,
    ) -> set:
        """LLM-driven page selection given document outline and data needs."""
        reqs_str = "\n".join(
            f"- {dp}" for dp in data_reqs.data_points
        )
        if data_reqs.formula:
            reqs_str += f"\nFormula: {data_reqs.formula}"

        fetched_str = (
            ", ".join(str(p) for p in sorted(fetched_pages))
            if fetched_pages else "None"
        )

        evidence_summary = (
            evidence_so_far[:2000] if evidence_so_far.strip() else "None yet"
        )

        prompt = DEEP_PAGE_SELECT.format(
            query=query,
            data_requirements=reqs_str,
            section_map=section_map,
            fetched_pages=fetched_str,
            evidence_summary=evidence_summary,
        )
        try:
            resp = await self.llm.achat(
                [{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            raw = (resp.content or "").strip()
            match = re.search(r"\[[\d\s,]+\]", raw)
            if match:
                pages = json.loads(match.group())
                result = {
                    int(p) for p in pages
                    if isinstance(p, (int, float)) and int(p) > 0
                }
                if result:
                    return result
        except Exception as exc:
            await self._logger.warning(
                f"[Phase 4] Page selection failed: {exc}"
            )

        return self._fallback_page_selection(
            data_reqs, sections_meta, fetched_pages, total_pages,
        )

    @staticmethod
    def _fallback_page_selection(
        data_reqs: DataRequirements,
        sections_meta: Optional[List[Dict[str, Any]]],
        fetched_pages: set,
        total_pages: Optional[int],
    ) -> set:
        """Heuristic page selection when LLM fails or returns empty."""
        candidates: set = set()

        if sections_meta:
            source_keywords = {
                s.lower() for s in data_reqs.likely_sources
            }
            for sec in sections_meta:
                title_lower = (sec.get("title") or "").lower()
                pr = sec.get("page_range")
                if not pr or not pr[0]:
                    continue
                if any(kw in title_lower for kw in source_keywords):
                    start, end = int(pr[0]), int(pr[1])
                    for p in range(start, min(start + 4, end + 1)):
                        candidates.add(p)

        if not candidates and total_pages and total_pages > 10:
            mid = total_pages // 2
            last_quarter = total_pages * 3 // 4
            for p in range(mid, min(mid + 4, total_pages + 1)):
                candidates.add(p)
            for p in range(last_quarter, min(last_quarter + 4, total_pages + 1)):
                candidates.add(p)

        return candidates - fetched_pages

    async def _check_data_requirements(
        self,
        query: str,
        data_reqs: DataRequirements,
        evidence: str,
    ) -> Tuple[bool, List[str]]:
        """Check if evidence satisfies all data requirements.

        Returns ``(is_complete, missing_data_points)``.
        """
        try:
            prompt = DEEP_CHECK_REQUIREMENTS.format(
                query=query,
                data_points="\n".join(f"- {dp}" for dp in data_reqs.data_points),
                formula=data_reqs.formula or "N/A",
                evidence=evidence[:self._AGENTIC_EVIDENCE_MAX_CHARS],
            )
            resp = await self.llm.achat(
                [{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            raw = (resp.content or "").strip()
            json_start = raw.find("{")
            json_end = raw.rfind("}")
            if json_start >= 0 and json_end > json_start:
                data = json.loads(raw[json_start : json_end + 1])
                is_complete = bool(data.get("complete", True))
                missing = data.get("missing", [])
                if isinstance(missing, list) and missing:
                    return False, [str(m) for m in missing[:5]]
                return is_complete, []
        except Exception as exc:
            await self._logger.warning(
                f"[Phase 4] Data requirements check failed: {exc}"
            )
        return True, []

    @guard_source("file_path")
    async def _extract_structured_anchor_content(
        self,
        file_path: str,
        anchors: List[Tuple[int, int]],
        *,
        max_chars: int,
        padding: int = 600,
    ) -> Optional[str]:
        """Extract bounded evidence around compiled structure ranges."""
        if max_chars <= 0 or not anchors or os.getenv(
            "LENS_STRUCTURE_ANCHORS", "true",
        ).strip().lower() != "true":
            return None
        try:
            from sirchmunk.utils.file_utils import fast_extract
            extraction = await fast_extract(file_path=file_path)
            content = extraction.content or ""
        except Exception:
            return None
        if not content.strip():
            return None
        parts: List[str] = []
        used = 0
        for start, end in anchors[:4]:
            bounded_start = max(0, int(start) - padding)
            bounded_end = min(len(content), int(end) + padding)
            if bounded_end <= bounded_start:
                continue
            segment = content[bounded_start:bounded_end].strip()
            if not segment:
                continue
            remaining = max_chars - used
            if remaining <= 0:
                break
            parts.append(segment[:remaining])
            used += min(len(segment), remaining)
        if not parts:
            return None
        return f"[{Path(file_path).name} structure anchors]\n" + "\n\n---\n\n".join(parts)

    @guard_source("file_path")
    async def _extract_non_paginated_content(
        self,
        file_path: str,
        query: str,
        *,
        max_chars: int = 0,
    ) -> Optional[str]:
        """Extract content from a non-paginated file (text, markdown, etc.).

        Uses three strategies in order:

        0. **JSON-lines article extraction** (Phase 1A) — for JSON-lines shards
           with known target article IDs from snippet scoring, extracts only the
           matching articles rather than reading the entire shard.
        1. **Text direct/window read** — for text-family files, including
           extensionless files whose byte sample looks like plain text, reads
           the full small file or query-matched context windows for large files.
        2. **Kreuzberg extraction** — for typed binary/office files, delegates to
           ``DocumentExtractor.extract`` which handles formats via kreuzberg
           (docx, html, xlsx, etc.).

        Returns the extracted text (capped to *max_chars*), or ``None``
        on failure.
        """
        budget = max_chars or self._AGENTIC_EVIDENCE_MAX_CHARS
        path = Path(file_path)
        fname = path.name
        ext = path.suffix.lower()

        # Strategy 0 (Phase 1A): targeted article extraction from JSON-lines.
        # When snippet scoring has identified specific article IDs in this shard,
        # extract only those articles instead of the whole file.
        if _FORMAT_AGNOSTIC_RETRIEVAL:
            article_ids = self._snippet_article_map.get(file_path)
            if article_ids and self._is_jsonlines_corpus(file_path):
                try:
                    content = self._extract_articles_from_jsonlines(
                        file_path, article_ids, query, budget,
                    )
                    if content and content.strip():
                        return content[:budget]
                except Exception:
                    pass  # Fall through to generic strategies

        # Strategy 1: direct/window read for text-family files. Raw corpora are
        # often shipped as extensionless plain-text shards (e.g. ``wiki_55``),
        # so relying on extension-based MIME detection sends them to kreuzberg
        # and causes "Could not determine MIME type" failures.
        if self._is_plain_text_candidate(path, ext):
            try:
                content = self._read_text_evidence(path, query, budget)
                if content and content.strip():
                    return f"[{fname}]\n{content}"[:budget]
            except Exception:
                pass

        # Strategy 2: kreuzberg-based extraction (docx, xlsx, html, etc.)
        try:
            from sirchmunk.utils.file_utils import fast_extract
            extraction = await fast_extract(file_path=file_path)
            content = extraction.content or ""
            if content.strip():
                return f"[{fname}]\n{content}"[:budget]
        except Exception:
            pass

        return None

    @classmethod
    @guard_source("path")
    def _is_plain_text_candidate(cls, path: Path, ext: str) -> bool:
        """Return True for files safe to read as text.

        Besides known text extensions, this accepts extensionless files when a
        small byte probe has no NUL bytes and decodes cleanly enough as UTF-8.
        This covers extensionless text shards while avoiding binary formats that
        should remain handled by kreuzberg.
        """
        if ext in cls._FAST_TEXT_EXTENSIONS:
            return True
        if ext:
            return False
        try:
            with open_source(path, "rb") as fh:
                sample = fh.read(4096)
        except Exception:
            return False
        if not sample or b"\x00" in sample:
            return False
        decoded = sample.decode("utf-8", errors="replace")
        if not decoded.strip():
            return False
        replacement_ratio = decoded.count("\ufffd") / max(len(decoded), 1)
        return replacement_ratio < 0.02

    @classmethod
    @guard_source("path")
    def _read_text_evidence(cls, path: Path, query: str, budget: int) -> str:
        """Read text evidence from *path*, using keyword windows for large files."""
        size = path.stat().st_size
        if size <= cls._FAST_SMALL_FILE_THRESHOLD:
            return read_source_text(path, encoding="utf-8", errors="replace")[:budget]

        windowed = cls._read_query_windows(path, query, budget)
        if windowed.strip():
            return windowed[:budget]

        # Last-resort fallback: keep the pipeline from returning zero evidence
        # for plain-text files even when keyword matching fails.
        with open_source(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(budget)

    @classmethod
    @guard_source("path")
    def _read_query_windows(cls, path: Path, query: str, budget: int) -> str:
        """Extract compact line windows around query terms from a large text file."""
        terms = cls._query_terms_for_text_sampling(query)
        if not terms:
            return ""

        context_radius = min(cls._FAST_CONTEXT_WINDOW, 8)
        previous: List[Tuple[int, str]] = []
        parts: List[str] = []
        emitted: Set[int] = set()
        pending_after = 0
        chars = 0

        def emit(line_no: int, text: str) -> None:
            nonlocal chars
            if line_no in emitted or chars >= budget:
                return
            snippet = f"L{line_no}: {text.rstrip()}\n"
            parts.append(snippet)
            emitted.add(line_no)
            chars += len(snippet)

        with open_source(path, "r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                lower = line.lower()
                hit = any(term in lower for term in terms)
                if hit:
                    if parts and chars < budget:
                        parts.append("...\n")
                        chars += 4
                    for prev_no, prev_line in previous:
                        emit(prev_no, prev_line)
                    emit(line_no, line)
                    pending_after = context_radius
                elif pending_after > 0:
                    emit(line_no, line)
                    pending_after -= 1

                previous.append((line_no, line))
                if len(previous) > context_radius:
                    previous.pop(0)
                if chars >= budget:
                    break
        return "".join(parts)

    @staticmethod
    def _query_terms_for_text_sampling(query: str) -> List[str]:
        tokens = re.findall(r"\b[a-z0-9]{3,}\b", query.lower())
        terms = sorted({t for t in tokens if t not in _STOP_WORDS}, key=len, reverse=True)
        return terms[:12]

    # ------------------------------------------------------------------
    # Phase 1A: Format-agnostic retrieval helpers
    # ------------------------------------------------------------------

    # Pattern matching generic/meaningless shard filenames where filename
    # tokens carry no semantic signal about the article content inside.
    _GENERIC_SHARD_TOKENS: Tuple[str, ...] = (
        "wiki", "shard", "chunk", "part", "split",
        "segment", "data", "doc", "file", "corpus",
    )
    """Stems that carry no topical meaning, only a collection position.

    Raw corpora are frequently delivered as positionally-named shards
    (``shard_07``, ``part-3``, ``corpus_12``). Such names give filename-based
    scoring nothing to work with, so they are detected and routed to
    content-based scoring instead. Override on a subclass to extend the list
    for a collection with its own naming convention.
    """
    _GENERIC_SHARD_RE = re.compile(
        r"^(wiki|shard|chunk|part|split|segment|data|doc|file|corpus)"
        r"[_\-]?\d*$",
        re.IGNORECASE,
    )

    @guard_source("path")
    def _is_jsonlines_corpus(self, path: str) -> bool:
        """Detect if *path* is a JSON-lines corpus shard.

        Uses two heuristics (either sufficient):
        1. Filename matches a generic shard pattern (no meaningful words).
        2. First bytes of the file start with a JSON object containing an
           ``"id"`` key — the common shape for article-per-line corpora.

        Results are cached per-file for the duration of the search.
        """
        if path in self._jsonlines_cache:
            return self._jsonlines_cache[path]

        p = Path(path)
        stem = p.stem

        # Heuristic 1: generic filename
        if self._GENERIC_SHARD_RE.match(stem):
            # Verify with a byte-probe that it looks like JSON-lines
            try:
                with open_source(p, "rb") as fh:
                    head = fh.read(512).lstrip()
                if head.startswith(b"{") and b'"id"' in head[:256]:
                    self._jsonlines_cache[path] = True
                    return True
            except Exception:
                pass

        # Heuristic 2: extensionless file whose first bytes are JSON objects
        if not p.suffix:
            try:
                with open_source(p, "rb") as fh:
                    head = fh.read(512).lstrip()
                if head.startswith(b"{") and b'"id"' in head[:256]:
                    self._jsonlines_cache[path] = True
                    return True
            except Exception:
                pass

        self._jsonlines_cache[path] = False
        return False

    @staticmethod
    def _has_meaningful_filename(file_path: str) -> bool:
        """Return True if the filename carries semantic content.

        Files like ``Moscow_State_University.txt`` have meaningful names;
        files like ``wiki_00``, ``shard_3``, ``data_12`` do not. The existing
        filename-based scoring is only useful for the former.
        """
        stem = Path(file_path).stem
        # Strip leading numeric prefix (e.g. "001_Some_Document")
        cleaned = re.sub(r"^\d+[_\-]", "", stem)
        # After stripping, if only digits/generic tokens remain, not meaningful
        if re.match(
            r"^(wiki|shard|chunk|part|split|segment|data|doc|file|corpus)"
            r"[_\-]?\d*$",
            cleaned,
            re.IGNORECASE,
        ):
            return False
        # Must have at least one alphabetic run of 3+ chars to be meaningful
        alpha_tokens = re.findall(r"[a-zA-Z]{3,}", cleaned)
        return len(alpha_tokens) >= 1

    def _score_files_by_snippet_content(
        self,
        keyword_results: Dict[str, List[str]],
        query: str,
        data_reqs: Optional["DataRequirements"],
    ) -> Dict[str, float]:
        """Score files by the semantic content of their match snippets.

        For JSON-lines shards, parses snippet lines to extract article IDs
        (the ``"id"`` or ``"title"`` fields), then scores by how many query/
        data-requirement terms appear in those snippets. Also populates
        ``self._snippet_article_map`` with discovered article IDs per shard
        for downstream extraction.

        Returns a dict of ``{file_path: score}``.
        """
        terms = self._evidence_coverage_terms(query, data_reqs)
        if not terms:
            return {}

        scores: Dict[str, float] = {}

        for file_path, snippet_lines in keyword_results.items():
            if not snippet_lines:
                continue

            # Combine all snippet text for term matching
            snippet_text = "\n".join(str(line) for line in snippet_lines).lower()
            term_hits = sum(1 for t in terms if t in snippet_text)
            line_count = len(snippet_lines)

            # Extract article IDs from JSON-lines snippets
            article_ids: List[str] = []
            if self._is_jsonlines_corpus(file_path):
                for line in snippet_lines:
                    aid = self._extract_article_id_from_snippet(str(line))
                    if aid and aid not in article_ids:
                        article_ids.append(aid)
                if article_ids:
                    self._snippet_article_map[file_path] = article_ids

            # Score: term coverage × line density
            if term_hits > 0:
                scores[file_path] = round(
                    (term_hits / max(len(terms), 1)) * math.log2(line_count + 1),
                    4,
                )

        return scores

    @staticmethod
    def _extract_article_id_from_snippet(line: str) -> Optional[str]:
        """Try to extract an article ID or title from a JSON-lines snippet.

        Handles both full JSON lines and grep-formatted partial lines.
        Defensive: returns None on any parse failure.
        """
        # Try to find a JSON object in the line
        start = line.find("{")
        if start < 0:
            return None
        fragment = line[start:]

        # Fast regex extraction for common patterns (avoids full JSON parse)
        # Pattern: "id": "Some Article Title" or "title": "Some Title"
        match = re.search(
            r'"(?:id|title)"\s*:\s*"([^"]{1,200})"',
            fragment,
        )
        if match:
            return match.group(1).strip()

        # Fallback: try full JSON parse (for well-formed lines)
        try:
            obj = json.loads(fragment)
            if isinstance(obj, dict):
                return str(obj.get("id") or obj.get("title") or "").strip() or None
        except (json.JSONDecodeError, ValueError):
            pass

        return None

    @guard_source("shard_path")
    def _extract_articles_from_jsonlines(
        self,
        shard_path: str,
        article_ids: List[str],
        query: str,
        budget: int,
    ) -> str:
        """Extract target articles from a JSON-lines shard file.

        Reads the file line by line, parses each JSON object, and extracts
        articles whose ``"id"`` (or ``"title"``) matches any entry in
        *article_ids*. The article's ``"text"`` field (typically a list of
        paragraphs) is joined into plain text. Respects *budget* (total chars).

        Returns extracted text in a format consistent with other extraction
        methods: ``[filename]\n<content>``.
        """
        target_set = set(article_ids)
        parts: List[str] = []
        chars = 0
        fname = Path(shard_path).name

        try:
            with open_source(shard_path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if chars >= budget:
                        break
                    line = line.strip()
                    if not line or not line.startswith("{"):
                        continue
                    try:
                        obj = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if not isinstance(obj, dict):
                        continue

                    art_id = str(obj.get("id") or obj.get("title") or "").strip()
                    if not art_id or art_id not in target_set:
                        continue

                    # Extract text content
                    text_field = obj.get("text", "")
                    if isinstance(text_field, list):
                        # Article-per-line corpora often store ``text`` as a
                        # list of paragraphs, each a list of sentences or a
                        # plain string.
                        paragraphs: List[str] = []
                        for para in text_field:
                            if isinstance(para, list):
                                paragraphs.append(" ".join(str(s) for s in para))
                            elif isinstance(para, str):
                                paragraphs.append(para)
                        content = "\n".join(paragraphs)
                    elif isinstance(text_field, str):
                        content = text_field
                    else:
                        content = str(text_field)

                    if content.strip():
                        article_block = f"[Article: {art_id}]\n{content.strip()}"
                        remaining = budget - chars
                        parts.append(article_block[:remaining])
                        chars += min(len(article_block), remaining)

        except Exception:
            # Defensive: on any I/O or parse failure, return what we have
            pass

        if not parts:
            return ""
        return f"[{fname}]\n" + "\n\n".join(parts)

    async def _expand_sibling_text_evidence(
        self,
        seed_files: List[str],
        evidence_parts: List[str],
        pages_extracted: Dict[str, set],
        query: str,
        context: "SearchContext",
    ) -> None:
        """Add sibling text docs whose title is mentioned in already-read evidence.

        This targets multi-hop collections where documents cross-reference each
        other by title: the first-hop document may say "professor at Moscow State
        University", while the second-hop document is a sibling file named
        ``Moscow State University``.
        """
        evidence_lower = "\n".join(evidence_parts).lower()
        seen = set(pages_extracted)
        candidate_dirs = []
        for fp in seed_files:
            parent = Path(fp).parent
            if parent not in candidate_dirs:
                candidate_dirs.append(parent)

        for parent in candidate_dirs:
            try:
                siblings = sorted(parent.glob("*.txt"))
            except Exception:
                continue
            for sibling in siblings:
                sibling_str = str(sibling)
                if sibling_str in seen:
                    continue
                title = re.sub(r"^\d+_", "", sibling.stem).replace("_", " ").strip()
                if not title or len(title.split()) < 2:
                    continue
                if title.lower() not in evidence_lower:
                    continue
                remaining = self._AGENTIC_EVIDENCE_MAX_CHARS - sum(
                    len(p) for p in evidence_parts
                )
                if remaining <= 0:
                    return
                content = await self._extract_non_paginated_content(
                    sibling_str,
                    query,
                    max_chars=remaining,
                )
                if content:
                    evidence_parts.append(content)
                    pages_extracted[sibling_str] = set()
                    self._record_deep_evidence_read(
                        context,
                        sibling_str,
                        content,
                        source="sibling_text",
                    )
                    seen.add(sibling_str)

    @staticmethod
    def _record_deep_evidence_read(
        context: "SearchContext",
        file_path: str,
        content: str,
        *,
        source: str,
    ) -> None:
        """Record DEEP-mode evidence reads for downstream benchmark telemetry.

        Besides marking the file read and logging the retrieval op, a bounded
        snippet of the extracted text is accumulated on the context telemetry
        under ``evidence_snippets``. Sentence-level evidence metrics need the
        actual extracted text to match gold supporting sentences against;
        without it, sentence recall is structurally always zero. The snippet is
        length-capped per read and count-capped overall so telemetry stays
        bounded regardless of corpus size.
        """
        context.mark_file_read(file_path)
        context.add_log(
            tool_name="deep_file_extract",
            tokens=max(len(content) // 4, 1),
            metadata={
                "file_path": file_path,
                "path": file_path,
                "source": source,
            },
        )
        text = (content or "").strip()
        if not text:
            return
        telemetry = getattr(context, "telemetry", None)
        if not isinstance(telemetry, dict):
            telemetry = {}
            setattr(context, "telemetry", telemetry)
        snippets = telemetry.setdefault("evidence_snippets", [])
        if len(snippets) < AgenticSearch._EVIDENCE_SNIPPET_MAX_COUNT:
            snippets.append(text[: AgenticSearch._EVIDENCE_SNIPPET_MAX_CHARS])
        if _DEEP_PAGINATED_EVIDENCE:
            AgenticSearch._record_file_snippet(context, file_path, text)

    @staticmethod
    def _record_file_snippet(
        context: "SearchContext", file_path: str, text: str
    ) -> None:
        """Accumulate a bounded raw snippet per file in telemetry.

        Mirrors extracted evidence into ``evidence_snippets_by_file`` keyed by
        file path so the unified fallback cluster can surface real document
        excerpts instead of the synthesized answer. Dedupes identical texts
        within a file and enforces a per-file cap on top of the same global
        budget as ``evidence_snippets``, so telemetry stays bounded regardless
        of page count.
        """
        content = (text or "").strip()
        if not content or not file_path:
            return
        telemetry = getattr(context, "telemetry", None)
        if not isinstance(telemetry, dict):
            telemetry = {}
            setattr(context, "telemetry", telemetry)
        by_file = telemetry.setdefault("evidence_snippets_by_file", {})
        entries = by_file.setdefault(str(file_path), [])
        if any(existing == content for existing in entries):
            return
        if len(entries) >= AgenticSearch._EVIDENCE_SNIPPET_MAX_PER_FILE:
            return
        if sum(len(items) for items in by_file.values()) >= (
            AgenticSearch._EVIDENCE_SNIPPET_MAX_COUNT
        ):
            return
        entries.append(content[: AgenticSearch._EVIDENCE_SNIPPET_MAX_CHARS])

    @staticmethod
    def _record_paginated_evidence(
        context: "SearchContext",
        file_path: str,
        page_contents: List[Any],
        *,
        source: str,
    ) -> None:
        """Record per-page evidence for one paginated extraction batch.

        Emits one snippet per non-empty page (``[<name> p.<n>]\n<text>``) so
        every recorded excerpt traces back to the page it came from, instead
        of concatenating pages and truncating to the first page's head. Marks
        the file read once and logs one ``deep_file_extract`` entry carrying
        the recorded page numbers; ``tokens`` is diagnostic only and does not
        consume the evidence budget. Callers must not invoke this when
        extraction failed or yielded no non-empty page — empty evidence is
        never recorded.
        """
        recorded = [
            (int(pc.page_number), (pc.content or "").strip())
            for pc in page_contents
            if getattr(pc, "content", None) and pc.content.strip()
        ]
        if not recorded:
            return
        fname = Path(file_path).name
        context.mark_file_read(file_path)
        context.add_log(
            tool_name="deep_file_extract",
            tokens=max(sum(len(t) for _n, t in recorded) // 4, 1),
            metadata={
                "file_path": file_path,
                "path": file_path,
                "source": source,
                "pages": [n for n, _t in recorded],
            },
        )
        for page_number, content in recorded:
            snippet = f"[{fname} p.{page_number}]\n{content}"
            telemetry = getattr(context, "telemetry", None)
            if not isinstance(telemetry, dict):
                telemetry = {}
                setattr(context, "telemetry", telemetry)
            snippets = telemetry.setdefault("evidence_snippets", [])
            if len(snippets) < AgenticSearch._EVIDENCE_SNIPPET_MAX_COUNT:
                snippets.append(
                    snippet[: AgenticSearch._EVIDENCE_SNIPPET_MAX_CHARS]
                )
            AgenticSearch._record_file_snippet(context, file_path, snippet)

    @staticmethod
    def _order_pages_by_match_overlap(
        file_path: str,
        page_contents: List[Any],
        match_snippets: Optional[Dict[str, List[str]]],
    ) -> List[Any]:
        """Order extracted pages with grep-overlapping pages first.

        Short documents are extracted in full, so recording order decides
        which pages survive the per-file snippet cap. Pages containing any
        grep match line for this file (format-agnostic normalized text
        containment, no page-number parsing) are recorded first in page
        order; remaining pages follow in page order. Without match signal,
        plain page order is kept.
        """
        pages = list(page_contents)
        lines = [
            str(line)
            for line in ((match_snippets or {}).get(str(file_path)) or [])
        ]
        normalized = [
            " ".join(line.split()).casefold()
            for line in lines
        ]
        normalized = [
            n for n in normalized
            if len(n) >= AgenticSearch._MATCH_OVERLAP_MIN_CHARS
        ]
        if not normalized:
            return pages

        def _overlaps(content: Optional[str]) -> bool:
            text = " ".join((content or "").split()).casefold()
            return any(n in text or text in n for n in normalized)

        priority = [pc for pc in pages if _overlaps(pc.content)]
        rest = [pc for pc in pages if pc not in priority]
        return priority + rest

    async def _digest_evidence(
        self,
        query: str,
        data_reqs: DataRequirements,
        evidence: str,
        context: Optional["SearchContext"] = None,
    ) -> Tuple[bool, List[str], List[str], List[Dict[str, Any]]]:
        """One long-context digestion pass over the gathered evidence.

        Progressive digestion moves understanding into the retrieval loop:
        instead of checking only what is missing (and discarding what was
        found), a single call over the full evidence text resolves each data
        requirement early — value, verbatim support quote, and source — while
        also naming what is still missing and which search terms would locate
        it. Downstream synthesis then assembles the answer along this fact
        ledger rather than rebuilding all reasoning from the raw pile, and the
        probe terms drive corpus re-exploration without a separate mining
        call.

        Returns ``(is_complete, missing, probe_terms, ledger)``.
        """
        if not (evidence or "").strip():
            return False, [str(dp) for dp in data_reqs.data_points[:5]], [], []
        prompt = (
            "Digest the evidence below against the information requirements.\n"
            f"Question: {query}\n"
            "Required information:\n"
            + "\n".join(f"- {dp}" for dp in data_reqs.data_points[:8])
            + f"\n\nEvidence (each block starts with [filename]):\n{evidence[: self._AGENTIC_EVIDENCE_MAX_CHARS]}\n\n"
            "For every requirement that the evidence resolves, record the exact "
            "value, a short verbatim quote from the evidence that supports it, "
            "and the source filename. Lines prefixed with [matched] are the "
            "lines where the search terms literally hit — prefer them as the "
            "support quote when they carry the value, and copy the quote "
            "verbatim from the evidence text. List requirements the evidence "
            "does not resolve as missing. For probe_terms, give ONLY short "
            "entity names "
            "(1-6 words each: a person, work, organization, or place named in "
            "the evidence but not described in detail) whose own documents "
            "would contain the missing facts — never full questions, never "
            "descriptive phrases.\n"
            "Reply ONLY with JSON:\n"
            '{"resolved": [{"requirement": "...", "value": "...", '
            '"support": "verbatim quote", "source": "filename"}], '
            '"missing": ["..."], "probe_terms": ["..."], "complete": true/false}'
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}], stream=False,
            )
            self.llm_usages.append(resp.usage)
            data = self._extract_json_object((resp.content or "").strip()) or {}
        except Exception as exc:
            await self._logger.warning(f"[Phase 4:Digest] digestion failed: {exc}")
            return True, [], [], []
        ledger = [
            {
                "requirement": str(item.get("requirement") or ""),
                "value": str(item.get("value") or ""),
                "support": str(item.get("support") or ""),
                "source": str(item.get("source") or ""),
            }
            for item in (data.get("resolved") or [])
            if isinstance(item, dict) and (item.get("value") or "").strip()
        ]
        missing = [str(m) for m in (data.get("missing") or []) if str(m).strip()][:5]
        # Mechanical guard: keyword search needs short entity names; question-
        # style phrases mined by the model rarely match raw text and would
        # blind the probe, so overlong terms are dropped regardless of prompt
        # compliance. Phase 2 relaxes the limit from 4 to 6 words to allow
        # multi-word proper nouns like "University of California, Berkeley".
        _max_probe_term_words = 6 if _SEARCH_DEPTH_ENHANCEMENT else 4
        probe_terms = [
            str(t).strip() for t in (data.get("probe_terms") or [])
            if str(t).strip() and len(str(t).strip().split()) <= _max_probe_term_words
        ][: self._BRIDGE_PROBE_MAX_TERMS]
        is_complete = bool(data.get("complete", not missing)) and not missing
        await self._logger.info(
            f"[Phase 4:Digest] resolved={len(ledger)} missing={len(missing)} "
            f"probe_terms={probe_terms}"
        )
        return is_complete, missing, probe_terms, ledger

    @staticmethod
    def _format_fact_ledger(ledger: Optional[List[Dict[str, Any]]]) -> str:
        """Render digested facts as a synthesis-ready block, empty when none."""
        if not ledger:
            return ""
        lines = ["[Confirmed Facts — digested from the evidence below]"]
        for item in ledger[:12]:
            req = item.get("requirement") or ""
            val = item.get("value") or ""
            sup = (item.get("support") or "")[:220]
            src = item.get("source") or ""
            lines.append(f'- {req}: {val} — "{sup}" ({src})')
        lines.append(
            "Use these confirmed facts as the primary reasoning chain; verify "
            "against the full evidence and trust the evidence text if a fact "
            "conflicts with it. Keep SUMMARY brief."
        )
        return "\n".join(lines)

    _BRIDGE_PROBE_MAX_ROUNDS: int = 2
    """Maximum corpus-level re-probe rounds driven by unresolved requirements."""
    _BRIDGE_PROBE_MAX_TERMS: int = 3
    """Maximum probe terms mined per round from gathered evidence."""
    _BRIDGE_PROBE_MAX_FILES: int = 3
    """Maximum newly discovered files admitted per re-probe round."""

    async def _belief_probe_new_files(
        self,
        query: str,
        missing: List[str],
        evidence: str,
        known_files: Set[str],
        paths: List[str],
        context: Optional["SearchContext"] = None,
        terms: Optional[List[str]] = None,
        match_snippets: Optional[Dict[str, List[str]]] = None,
    ) -> List[str]:
        """Mine probe terms for unresolved requirements and re-search the corpus.

        Multi-hop requirements fail in a specific way: the evidence gathered so
        far names the entity a remaining requirement depends on, but that
        entity was absent from the initial keyword prior, so its own document
        was never a retrieval candidate. This step asks which terms would
        locate the missing facts — letting the model draw on entities the
        evidence just revealed — then searches the raw corpus for them and
        returns files not already read. Selection stays posterior-driven: the
        extra probe is spent only while requirements remain unresolved.
        """
        if not missing or not paths:
            return []
        terms = [str(t).strip() for t in (terms or []) if str(t).strip()][: self._BRIDGE_PROBE_MAX_TERMS]
        if not terms:
            # No digested probe terms supplied — fall back to a dedicated
            # mining call over the current evidence.
            prompt = (
                "Some information needed to answer the question is still missing.\n"
                f"Question: {query}\n"
                "Still missing:\n"
                + "\n".join(f"- {m}" for m in missing[:5])
                + f"\n\nEvidence gathered so far:\n{evidence[:6000]}\n\n"
                "Name the search terms most likely to locate the missing information "
                "in a document collection. Prefer specific names of entities that the "
                "evidence above mentions but does not describe in detail, since their "
                "own documents are probably where the missing facts live.\n"
                f"Return ONLY a JSON array of at most {self._BRIDGE_PROBE_MAX_TERMS} "
                'short search strings, e.g. ["Some Entity"]. Return [] if none apply.'
            )
            try:
                resp = await self.llm.achat(
                    messages=[{"role": "user", "content": prompt}], stream=False,
                )
                self.llm_usages.append(resp.usage)
                mined = self._extract_json_array((resp.content or "").strip()) or []
            except Exception as exc:
                await self._logger.warning(f"[Phase 4:BeliefProbe] term mining failed: {exc}")
                return []
            terms = [str(t).strip() for t in mined if str(t).strip()][: self._BRIDGE_PROBE_MAX_TERMS]
        if not terms:
            return []
        try:
            found, probe_matches = await self._probe_keyword_matches(terms, paths)
            if match_snippets is not None and probe_matches:
                # Keep bridge hits anchored too, so second-hop evidence arrives
                # with its match locations rather than as plain full text.
                match_snippets.update(probe_matches)
            # Phase 1A: populate article map for bridge-probed JSON-lines shards
            if _FORMAT_AGNOSTIC_RETRIEVAL and probe_matches:
                for fp, lines in probe_matches.items():
                    if self._is_jsonlines_corpus(fp) and fp not in self._snippet_article_map:
                        aids = []
                        for ln in lines:
                            aid = self._extract_article_id_from_snippet(str(ln))
                            if aid and aid not in aids:
                                aids.append(aid)
                        if aids:
                            self._snippet_article_map[fp] = aids
        except Exception as exc:
            await self._logger.warning(f"[Phase 4:BeliefProbe] corpus re-probe failed: {exc}")
            return []
        new_files = [fp for fp in found if str(fp) not in known_files][: self._BRIDGE_PROBE_MAX_FILES]
        await self._logger.info(
            f"[Phase 4:BeliefProbe] terms={terms} -> {len(new_files)} new files"
        )
        self._record_context_telemetry(
            context,
            belief_probe_used=True,
            belief_probe_terms=terms,
            belief_probe_new_files=new_files,
        )
        return new_files

    def _check_evidence_sufficiency(
        self,
        data_reqs: DataRequirements,
        ledger: List[Dict[str, Any]],
        is_complete: bool,
    ) -> str:
        """Assess evidence coverage against data requirements.

        Returns one of:
        - ``'sufficient'``: all requirements resolved or flagged complete.
        - ``'probe_missing'``: partial coverage (≥ 50%), trigger targeted probes.
        - ``'continue_search'``: low coverage (< 50%), keep exploring.
        """
        if not _SEARCH_DEPTH_ENHANCEMENT:
            return "sufficient" if is_complete else "probe_missing"
        total = len(data_reqs.data_points) if data_reqs.data_points else 1
        resolved = len(ledger) if ledger else 0
        coverage_ratio = resolved / max(total, 1)
        if is_complete or coverage_ratio >= 1.0:
            return "sufficient"
        if coverage_ratio >= 0.5:
            return "probe_missing"
        return "continue_search"

    async def _force_bridge_second_hop(
        self,
        query: str,
        data_reqs: DataRequirements,
        first_hop_evidence: str,
        known_files: Set[str],
        paths: List[str],
        context: Optional["SearchContext"] = None,
        match_snippets: Optional[Dict[str, List[str]]] = None,
    ) -> List[str]:
        """Force a second-hop entity search for bridge questions.

        Extracts named entities from the first-hop evidence that are NOT
        already in the query (likely bridge entities), then searches the
        corpus for those entities to discover their documents.

        Only triggered when ``hop_type == 'bridge'`` and evidence is partial.
        """
        if not _SEARCH_DEPTH_ENHANCEMENT:
            return []
        if not first_hop_evidence or not paths:
            return []
        import re as _re
        # Extract capitalized multi-word sequences as candidate entities
        # Match sequences of 2+ capitalized words (proper nouns)
        entity_pattern = _re.compile(
            r'\b([A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|of|the|de|van|von|del|la|el|al))*'
            r'(?:\s+[A-Z][a-z]+)+)\b'
        )
        candidates = entity_pattern.findall(first_hop_evidence)
        # Also match single capitalized words that appear multiple times
        single_cap = _re.compile(r'\b([A-Z][a-z]{2,})\b')
        single_entities = single_cap.findall(first_hop_evidence)
        # Count frequency for single-word entities
        from collections import Counter
        single_counts = Counter(single_entities)
        # Filter: keep entities NOT already in the query
        query_lower = query.lower()
        novel_multi = [
            e for e in candidates
            if e.lower() not in query_lower and len(e) > 3
        ]
        novel_single = [
            e for e, count in single_counts.most_common(10)
            if e.lower() not in query_lower and count >= 2 and len(e) > 3
        ]
        # Deduplicate and rank by frequency in evidence
        seen: Set[str] = set()
        ranked: List[str] = []
        for entity in novel_multi:
            key = entity.lower()
            if key not in seen:
                seen.add(key)
                ranked.append(entity)
        for entity in novel_single:
            key = entity.lower()
            if key not in seen:
                seen.add(key)
                ranked.append(entity)
        # Take top-3 bridge entity candidates
        bridge_terms = ranked[:3]
        if not bridge_terms:
            return []
        await self._logger.info(
            f"[Phase 2:BridgeHop] Forcing second-hop search with entities: {bridge_terms}"
        )
        try:
            found, probe_matches = await self._probe_keyword_matches(
                bridge_terms, paths,
            )
            if match_snippets is not None and probe_matches:
                match_snippets.update(probe_matches)
            # Phase 1A: populate article map for bridge-probed JSON-lines shards
            if _FORMAT_AGNOSTIC_RETRIEVAL and probe_matches:
                for fp, lines in probe_matches.items():
                    if self._is_jsonlines_corpus(fp) and fp not in self._snippet_article_map:
                        aids = []
                        for ln in lines:
                            aid = self._extract_article_id_from_snippet(str(ln))
                            if aid and aid not in aids:
                                aids.append(aid)
                        if aids:
                            self._snippet_article_map[fp] = aids
        except Exception as exc:
            await self._logger.warning(
                f"[Phase 2:BridgeHop] second-hop corpus search failed: {exc}"
            )
            return []
        new_files = [fp for fp in found if str(fp) not in known_files][: self._BRIDGE_PROBE_MAX_FILES]
        await self._logger.info(
            f"[Phase 2:BridgeHop] bridge_terms={bridge_terms} -> {len(new_files)} new files"
        )
        self._record_context_telemetry(
            context,
            bridge_second_hop_used=True,
            bridge_second_hop_terms=bridge_terms,
            bridge_second_hop_new_files=new_files,
        )
        return new_files

    @staticmethod
    def _annotate_matched_lines(
        file_path: str,
        content: str,
        match_snippets: Optional[Dict[str, List[str]]],
    ) -> str:
        """Surface the keyword-matched lines of a file above its full text.

        The keyword probe already determined which lines of each file the query
        terms hit. Passing only the file list downstream discards that pointer
        and forces every later stage to relocate the evidence inside the whole
        document. Prefixing the matched lines keeps the full text available for
        context while telling extraction and synthesis exactly where the query
        actually matched, so answer spans can be anchored on source lines.
        Returns *content* unchanged when no match lines are known.
        """
        if not match_snippets or not content:
            return content
        lines = match_snippets.get(str(file_path))
        if not lines:
            return content
        block = "\n".join(
            f"[matched] {str(line).strip()}" for line in lines[:5] if str(line).strip()
        )
        if not block:
            return content
        return f"{block}\n{content}"

    # LENS answer contract: the single output register shared with every
    # evaluated system so EM / judge compare answers at the same granularity.
    _LOOP_ANSWER_CONTRACT_DEFAULT: str = (
        "Your final answer inside <ANSWER></ANSWER> must be the minimal concise "
        "answer span only (a name, date, phrase, or yes/no) \u2014 no explanations, "
        "no full sentences, no multiple candidates. If evidence is partial, give "
        "the best supported concise answer instead of refusing."
    )
    _LOOP_MAX_PRELOAD_CHARS: int = 60_000
    """Cap on the prior-warmed evidence block handed to the agent loop."""

    def _build_loop_answer_contract(self, data_reqs: Optional["DataRequirements"] = None) -> str:
        """Build the loop's answer contract: always answer, and rate the evidence.

        Abstaining is not an output the agent may choose. Whether an answer is
        worth showing depends on what the consumer does with a refusal, which
        the agent cannot know, so it reports its best candidate plus an honest
        assessment of the evidence behind it and lets the answer policy decide
        how to render that. Letting the agent refuse instead destroyed the
        candidate at the source, leaving nothing downstream could recover.
        """
        parts = [
            "Your final answer inside <ANSWER></ANSWER> must be the minimal concise "
            "answer span only (a name, date, phrase, or yes/no) \u2014 no explanations, "
            "no full sentences, no multiple candidates.",
            "",
            "NEVER REFUSE. <ANSWER> must always contain a concrete candidate span. "
            "Do not write 'no relevant data', 'not found', 'unknown', 'none', or any "
            "other statement about the evidence in place of an answer. When the "
            "evidence is incomplete, commit to the single most likely candidate it "
            "supports, and record the shortfall in <EVIDENCE_SUFFICIENCY> instead.",
            "",
            "After <ANSWER>, always emit exactly one of:",
            "<EVIDENCE_SUFFICIENCY>sufficient</EVIDENCE_SUFFICIENCY> \u2014 the evidence "
            "states the answer outright.",
            "<EVIDENCE_SUFFICIENCY>partial</EVIDENCE_SUFFICIENCY> \u2014 the evidence "
            "supports the answer only by inference, or covers some required facts.",
            "<EVIDENCE_SUFFICIENCY>absent</EVIDENCE_SUFFICIENCY> \u2014 the evidence is "
            "unrelated and the answer is a guess.",
            "This rating never changes what goes in <ANSWER>; it only describes the "
            "support behind it, so rate honestly.",
            "",
            "CRITICAL: Your answer MUST be copied verbatim from the evidence/tool results \u2014 "
            "use the exact spelling, capitalization, and full form as it appears in the source text. "
            "Do NOT paraphrase, abbreviate, or reformat entity names. "
            "Prefer the SHORTEST correct form that appears in evidence.",
            "",
            "PRECISION RULES:",
            "- If asked about a person, answer with their name only (not title + name + credentials)",
            "- If asked about a place, answer with the most specific relevant level only "
            "(city name, not street + city + country)",
            "- If asked about a work (book/film/song), give just the title",
            "- If multiple items could answer, give ONLY the single most relevant one",
            "- Never include parenthetical clarifications like '(also known as...)'",
            "- Match the granularity of the question: if it asks 'which city', answer "
            "with a city name only",
        ]
        if data_reqs and data_reqs.expected_answer_type:
            at = data_reqs.expected_answer_type
            parts.append("")
            if at == "yes_no":
                parts.append(
                    "HARD CONSTRAINT: This is a yes/no question. "
                    "Your answer MUST be exactly 'yes' or 'no'."
                )
            else:
                parts.append(
                    f"HARD CONSTRAINT: Expected answer type is '{at}'. "
                    f"Your answer must be a {at}."
                )
        if data_reqs and getattr(data_reqs, "target_slot", None):
            parts.append(f"Target relation to fill: {data_reqs.target_slot}")
        if data_reqs:
            for constraint in data_reqs.answer_constraints or []:
                if constraint:
                    parts.append(f"Answer constraint: {constraint}")
            if self._number_answer_requires_unit("", data_reqs):
                parts.append(
                    "For a monetary or measured quantity, include its magnitude "
                    "and unit as one answer span."
                )
        if _COMPUTATION_TRACE and self._answer_may_require_arithmetic(data_reqs):
            parts.extend([
                "",
                "If — and only if — the answer is obtained by arithmetic over several "
                "numbers from the evidence (e.g. a sum, average, count, min/max, or "
                "difference), then AFTER <EVIDENCE_SUFFICIENCY> emit one line:",
                "<COMPUTATION_TRACE>{\"operation\": \"sum|mean|count|min|max|product|"
                "difference\", \"operands\": [<each exact number you took from the "
                "evidence>], \"result\": <your computed value>}</COMPUTATION_TRACE>",
                "List every operand exactly as it appears in the evidence. This block "
                "is for verification only and never changes what goes in <ANSWER>. "
                "Omit it entirely when the answer is looked up directly rather than "
                "computed.",
            ])
        return "\n".join(parts)

    @staticmethod
    def _answer_may_require_arithmetic(
        data_reqs: Optional["DataRequirements"],
    ) -> bool:
        """Heuristic gate for requesting a computation trace.

        Kept intentionally permissive: a false positive only adds an optional,
        ignored block, while the trace itself carries the corpus-agnostic
        verification signal.
        """
        if not data_reqs:
            return False
        if getattr(data_reqs, "formula", None):
            return True
        answer_type = str(getattr(data_reqs, "expected_answer_type", "") or "").lower()
        return answer_type in {
            "number", "integer", "float", "percentage", "percent",
            "currency", "amount", "quantity",
        }

    _TRIAGE_TOP_K: int = 2
    _TRIAGE_MAX_CHARS: int = 30_000
    _TRIAGE_MIN_CHARS: int = 20_000
    _TRIAGE_MIN_CHUNKS: int = 5

    def _triage_evidence_for_loop(
        self,
        query: str,
        data_reqs: Optional["DataRequirements"],
        evidence_text: str,
    ) -> str:
        """P0-1: Trim warm-start evidence to the most query-relevant chunks.

        A deterministic BM25-like heuristic that scores paragraph-level chunks
        by term overlap with the query and data_reqs.data_points, keeping only
        the top-K per data_point to reduce choice-overload for the agent.

        Gated by LENS_EVIDENCE_TRIAGE env var (default true).

        Phase 1B adaptation: also bypasses when evidence is scarce (< 20K chars
        or fewer than 5 paragraph chunks) to prevent over-trimming in fullwiki
        scenarios where evidence is already limited.
        """
        if not _EVIDENCE_TRIAGE:
            return evidence_text
        if not evidence_text or len(evidence_text) < self._TRIAGE_MIN_CHARS:
            return evidence_text
        if not data_reqs or not data_reqs.data_points:
            return evidence_text

        # Tokenize query + data_points into a term set.
        import re as _re
        all_terms: set = set()
        for text in [query] + [str(dp) for dp in data_reqs.data_points]:
            tokens = _re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower())
            all_terms.update(t for t in tokens if t not in _STOP_WORDS and len(t) > 1)
        if not all_terms:
            return evidence_text

        # Split into paragraph-level chunks.
        chunks = _re.split(r"\n{2,}|(?=^#{1,3} )", evidence_text, flags=_re.MULTILINE)
        # Phase 1B: bypass if fewer than _TRIAGE_MIN_CHUNKS paragraphs
        # (not enough to triage meaningfully; preserves scarce evidence).
        if len(chunks) < self._TRIAGE_MIN_CHUNKS:
            return evidence_text

        # Score each chunk by normalized term overlap.
        scored: list = []
        for idx, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            chunk_len = max(len(chunk_lower.split()), 1)
            hits = sum(1 for t in all_terms if t in chunk_lower)
            score = hits / (chunk_len ** 0.5) if hits else 0.0
            scored.append((idx, score, chunk))

        # Per data_point top-K selection.
        kept_indices: set = set()
        for dp in data_reqs.data_points:
            dp_terms = set(
                t for t in _re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", str(dp).lower())
                if t not in _STOP_WORDS and len(t) > 1
            )
            if not dp_terms:
                continue
            dp_scores = []
            for idx, _, chunk in scored:
                chunk_lower = chunk.lower()
                dp_hits = sum(1 for t in dp_terms if t in chunk_lower)
                if dp_hits:
                    dp_scores.append((dp_hits, idx))
            dp_scores.sort(reverse=True)
            for _, idx in dp_scores[: self._TRIAGE_TOP_K]:
                kept_indices.add(idx)

        # Also keep any chunk above a threshold (top 30% by global score).
        if scored:
            scores_only = sorted((s for _, s, _ in scored), reverse=True)
            threshold = scores_only[max(0, len(scores_only) // 3)] if scores_only else 0.0
            for idx, score, _ in scored:
                if score > threshold and score > 0:
                    kept_indices.add(idx)

        if not kept_indices:
            return evidence_text

        # Reassemble in original order, cap at max chars.
        kept_indices_sorted = sorted(kept_indices)
        result_parts: list = []
        total_len = 0
        for idx in kept_indices_sorted:
            chunk = scored[idx][2]
            if total_len + len(chunk) > self._TRIAGE_MAX_CHARS:
                remaining = self._TRIAGE_MAX_CHARS - total_len
                if remaining > 200:
                    result_parts.append(chunk[:remaining])
                break
            result_parts.append(chunk)
            total_len += len(chunk)

        return "\n\n".join(result_parts) if result_parts else evidence_text

    async def _build_prior_observations(
        self,
        query: str,
        target_files: List[str],
        match_snippets: Optional[Dict[str, List[str]]],
        context: "SearchContext",
        data_reqs: Optional[DataRequirements] = None,
        structure_anchors: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        exact_snippets_only: bool = False,
    ) -> str:
        """Extract the prior-selected files into one warm-start evidence block.

        Delegates to the extraction machinery of ``_agentic_retrieve`` with
        ``paths=None``, which performs text reads, page selection for paginated
        documents, sibling expansion and evidence telemetry, while skipping the
        requirement digest and corpus re-probe (those are the agent loop's job
        now, and the digest only runs when ``paths`` is supplied). Reusing that
        path keeps large documents on page-level selection with page-level
        provenance instead of dumping whole files, which a text-only warm start
        would lose.

        A dominant exact-match route starts from the matched source lines alone.
        This avoids spending the reduced-attempt budget on speculative page
        selection before the agent sees the strongest evidence. If those lines
        are insufficient, the normal dominant-route fallback still restores the
        complete candidate and reasoning budget.
        """
        matched_sources: List[Tuple[str, str]] = []
        for file_path in target_files:
            lines = (match_snippets or {}).get(str(file_path), [])
            if lines:
                matched_sources.append((
                    file_path,
                    f"[{Path(file_path).name} exact matches]\n"
                    + "\n".join(str(line) for line in lines[:8]),
                ))
        matched_blocks = [block for _file_path, block in matched_sources]
        if exact_snippets_only and matched_blocks:
            for file_path, block in matched_sources:
                context.add_log(
                    tool_name="exact_match_snippet",
                    tokens=max(len(block) // 4, 1),
                    metadata={"file_path": file_path, "path": file_path},
                )
                if _DEEP_PAGINATED_EVIDENCE:
                    # The exact route answers from these lines directly and
                    # never calls _agentic_retrieve, so without this the
                    # matched files stay invisible to read_file_ids/sources.
                    context.mark_file_read(file_path)
                self._record_evidence_snippet(
                    context, block,
                    file_path=file_path if _DEEP_PAGINATED_EVIDENCE else None,
                )
            self._record_context_telemetry(
                context,
                warm_start_exact_snippets=True,
                warm_start_exact_snippet_files=len(matched_blocks),
                warm_start_exact_only=True,
            )
            return "\n\n".join(matched_blocks)[: self._LOOP_MAX_PRELOAD_CHARS]

        reqs = data_reqs or DataRequirements(
            data_points=[], likely_sources=[], formula=None, time_period=None,
            intent="lookup", expected_answer_type="", target_slot="",
        )
        retrieval = await self._agentic_retrieve(
            query, reqs, target_files, context,
            paths=None,
            match_snippets=match_snippets,
            structure_anchors=structure_anchors,
        )
        # Grep snippets are direct source evidence and often locate an exact
        # entity inside a large PDF/Office file more precisely than page
        # selection.  Preserve them explicitly in the warm start.
        evidence = retrieval.evidence or ""
        if matched_blocks:
            evidence = "\n\n".join(matched_blocks + ([evidence] if evidence else []))
            self._record_context_telemetry(
                context,
                warm_start_exact_snippets=True,
                warm_start_exact_snippet_files=len(matched_blocks),
            )
        if retrieval.pages_extracted:
            self._record_context_telemetry(
                context,
                warm_start_pages_extracted={
                    Path(str(fp)).name: pages
                    for fp, pages in retrieval.pages_extracted.items()
                    if pages
                },
            )
        return evidence[: self._LOOP_MAX_PRELOAD_CHARS]

    async def _agentic_loop_search(
        self,
        query: str,
        data_reqs: DataRequirements,
        target_files: List[str],
        context: "SearchContext",
        paths: List[str],
        match_snippets: Optional[Dict[str, List[str]]] = None,
        structure_anchors: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        dominant_route: bool = False,
        max_loops: int = 6,
        max_token_budget: int = 128_000,
    ) -> Tuple[str, bool]:
        """Prior-warmed agentic loop that both retrieves and answers.

        Replaces the split extract-then-synthesize path: a single stateful
        agent thread starts from the parallel prior's evidence (warm start) and
        the per-fact requirements (subgoals), then owns every further action —
        re-searching the corpus with its own reformulated terms, reading more
        files, and deciding when to answer. Because the agent that answers is
        the same agent that retrieved, the reasoning that links each piece of
        evidence to the question survives to the answer, which the split
        pipeline lost at every stateless call boundary.

        Returns ``(answer, should_save)``.
        """
        from sirchmunk.agentic.react_agent import ReActSearchAgent
        from sirchmunk.agentic.tools import (
            FileReadTool,
            KeywordSearchTool,
            ToolRegistry,
        )

        # --- Phase 2: Dynamic loop parameters based on hop_type ---
        hop_type = data_reqs.hop_type if _SEARCH_DEPTH_ENHANCEMENT else "single"
        if hop_type == "bridge":
            effective_max_loops = 8
            effective_max_files = 5
        elif hop_type == "comparison":
            effective_max_loops = 7
            effective_max_files = 4
        else:
            effective_max_loops = max_loops
            effective_max_files = self._AGENTIC_MAX_FILES
        # Override max_loops only if hop-aware expansion applies
        effective_max_loops = max(max_loops, effective_max_loops)

        registry = ToolRegistry()
        registry.register(KeywordSearchTool(
            retriever=self.grep_retriever,
            paths=paths,
            max_results=20,
        ))
        registry.register(FileReadTool(max_chars_per_file=30_000))

        preloaded = await self._build_prior_observations(
            query,
            target_files[:effective_max_files],
            match_snippets,
            context,
            data_reqs=data_reqs,
            structure_anchors=structure_anchors,
            exact_snippets_only=dominant_route,
        )
        # P0-1: Evidence triage — reduce noise for better synthesis
        preloaded = self._triage_evidence_for_loop(query, data_reqs, preloaded)
        subgoals = [str(dp) for dp in (data_reqs.data_points or []) if str(dp).strip()][:8]

        answer_contract = self._build_loop_answer_contract(data_reqs)
        if dominant_route:
            answer_contract += (
                "\nThe preloaded evidence comes from a high-confidence unique file route. "
                "If it already contains every required fact or row, answer directly without "
                "calling keyword_search or file_read merely to reconfirm the same source."
            )
        agent = ReActSearchAgent(
            llm=self.llm,
            tool_registry=registry,
            max_loops=effective_max_loops,
            max_token_budget=max_token_budget,
            log_callback=self._log_callback,
            answer_style_instruction=answer_contract,
        )
        answer, loop_ctx = await agent.run(
            query=query,
            preloaded_observations=preloaded,
            subgoals=subgoals,
            trust_preloaded=dominant_route,
        )
        answer = self._collapse_repeated_span(answer)
        self._merge_loop_telemetry(context, loop_ctx)
        # Harvest evidence text for files the loop read itself (beyond the
        # warm-start set) so sentence-level evidence metrics see everything the
        # answering agent actually saw, not just the prior-selected files.
        # Zero extra LLM cost — a bounded re-extraction of already-read files.
        warm = {str(fp) for fp in target_files}
        delta = [
            fp for fp in (getattr(loop_ctx, "read_file_ids", set()) or set())
            if str(fp) not in warm
        ][: self._AGENTIC_MAX_FILES * 5]
        for fp in delta:
            try:
                content = await self._extract_non_paginated_content(fp, query)
            except Exception:
                content = None
            if content:
                # Snippet only: the loop already logged the file_read, so
                # avoid a second retrieval-log entry for the same read. Only
                # non-paginated files carry per-file provenance here — the
                # paginated fallback re-extracts the whole document, which is
                # not page-level evidence.
                is_paginated = (
                    Path(fp).suffix.lower() in AgenticSearch._PAGINATED_EXTENSIONS
                )
                self._record_evidence_snippet(
                    context, content,
                    file_path=None if is_paginated else fp,
                )
        should_save = bool(answer) and answer != _NO_RESULTS_MESSAGE
        return answer, should_save

    @staticmethod
    def _collapse_repeated_span(answer: str) -> str:
        """Collapse a degenerate answer that is one token/phrase repeated.

        Agent decoding occasionally emits spans like ``egremont egremont
        egremont``; exact match scores these as wrong even though the intended
        answer is the single unit. When the whole span is an exact repetition
        of the same word (or the same short phrase), it is reduced to one copy.
        Any span that is not a clean full repetition is returned unchanged, so
        legitimate multi-word answers are never truncated.
        """
        text = (answer or "").strip()
        if not text:
            return answer
        words = text.split()
        if len(words) < 2:
            return answer
        # Repetition must occur at least 3 times before collapsing: doubled
        # forms are legitimate names ("Duran Duran", "Sirhan Sirhan", "New
        # York New York"), while decode stutter repeats further.
        # All identical words -> one copy (case-insensitive comparison).
        if len(words) >= 3 and len({w.lower() for w in words}) == 1:
            return words[0]
        # Whole span is an exact k-fold (k >= 3) repetition of a base phrase.
        n = len(words)
        for unit in range(1, n // 3 + 1):
            if n % unit:
                continue
            base = [w.lower() for w in words[:unit]]
            if all(
                [w.lower() for w in words[i:i + unit]] == base
                for i in range(0, n, unit)
            ):
                return " ".join(words[:unit])
        # Leading stutter: the same word emitted 3+ times consecutively before
        # the rest of the span ("egremont egremont egremont north ...").
        stutter = 1
        while stutter < n and words[stutter].lower() == words[0].lower():
            stutter += 1
        if stutter >= 3:
            return " ".join(words[:1] + words[stutter:])
        return answer

    @staticmethod
    def _record_evidence_snippet(
        context: "SearchContext",
        content: str,
        file_path: Optional[str] = None,
    ) -> None:
        """Append a bounded evidence snippet to telemetry without re-logging.

        Used when the retrieval op was already logged elsewhere (e.g. the agent
        loop's own file_read) but the extracted text still needs to reach
        sentence-level evidence metrics. When *file_path* is provided, the
        text additionally joins the per-file aggregation so the unified
        fallback cluster can surface raw excerpts for that file; callers pass
        a path only when the text has real per-file provenance (e.g. exact
        grep blocks or non-paginated full-text reads).
        """
        text = (content or "").strip()
        if not text:
            return
        telemetry = getattr(context, "telemetry", None)
        if not isinstance(telemetry, dict):
            telemetry = {}
            setattr(context, "telemetry", telemetry)
        if file_path and _DEEP_PAGINATED_EVIDENCE:
            AgenticSearch._record_file_snippet(context, file_path, text)
        snippets = telemetry.setdefault("evidence_snippets", [])
        if len(snippets) < AgenticSearch._EVIDENCE_SNIPPET_MAX_COUNT:
            snippets.append(text[: AgenticSearch._EVIDENCE_SNIPPET_MAX_CHARS])

    def _merge_loop_telemetry(
        self,
        context: "SearchContext",
        loop_ctx: "SearchContext",
    ) -> None:
        """Fold the agent loop's context into the DEEP context for telemetry.

        The loop runs on its own SearchContext; its read files, retrieval
        logs, token usage, and loop count are copied back so downstream
        evidence / cost / provenance metrics read identically to the previous
        pipeline. Scalar diagnostic fields the loop attached to its own
        ``telemetry`` bag come across too, since only the DEEP context is
        exported and a key left behind would read downstream as "mechanism
        never fired". Collection-valued keys are left alone: both contexts
        accumulate ``evidence_snippets``, and copying the loop's over the outer
        one would drop the warm-start evidence the metrics depend on.
        """
        try:
            for fp in getattr(loop_ctx, "read_file_ids", set()) or set():
                context.read_file_ids.add(str(fp))
            for log in getattr(loop_ctx, "retrieval_logs", []) or []:
                context.retrieval_logs.append(log)
            for q in getattr(loop_ctx, "search_history", []) or []:
                context.search_history.append(q)
            loop_tokens = int(getattr(loop_ctx, "total_llm_tokens", 0) or 0)
            if loop_tokens:
                context.add_llm_tokens(loop_tokens)
            for usage in getattr(loop_ctx, "llm_usages", []) or []:
                context.llm_usages.append(usage)
            loop_telemetry = getattr(loop_ctx, "telemetry", None)
            if isinstance(loop_telemetry, dict):
                self._record_context_telemetry(context, **{
                    key: value for key, value in loop_telemetry.items()
                    if not isinstance(value, (list, dict, set, tuple))
                })
            self._record_context_telemetry(
                context,
                loop_iterations=getattr(loop_ctx, "loop_count", 0),
            )
        except Exception as exc:
            # Telemetry merge must never break the answer path.
            import logging
            logging.getLogger(__name__).debug("loop telemetry merge failed: %s", exc)

    async def _agentic_retrieve(
        self,
        query: str,
        data_reqs: DataRequirements,
        target_files: List[str],
        context: "SearchContext",
        paths: Optional[List[str]] = None,
        match_snippets: Optional[Dict[str, List[str]]] = None,
        structure_anchors: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    ) -> RetrievalResult:
        """Core agentic retrieval loop: select pages → extract → check → repeat.

        When *paths* is provided, the non-paginated fast path becomes a
        belief-driven loop instead of an unconditional early return: evidence
        is checked against the per-fact data requirements, and unresolved
        requirements trigger corpus-level re-probes seeded with bridge terms
        mined from the evidence gathered so far. This keeps the action space
        open after initial file selection — the posterior over unresolved
        facts decides whether to keep extracting or to probe the corpus again.
        """
        indexer = self._get_tree_indexer()
        evidence_parts: List[str] = []
        pages_extracted: Dict[str, set] = {}
        total_pages = 0

        outlines: Dict[str, str] = {}
        outlines_meta: Dict[str, List[Dict[str, Any]]] = {}
        file_total_pages: Dict[str, int] = {}
        outline_target_files: List[str] = []

        non_paginated_files: List[str] = []

        for fp in target_files:
            anchor_ranges = (structure_anchors or {}).get(fp, [])
            if anchor_ranges:
                remaining = self._AGENTIC_EVIDENCE_MAX_CHARS - sum(
                    len(part) for part in evidence_parts
                )
                anchored = await self._extract_structured_anchor_content(
                    fp, anchor_ranges, max_chars=max(0, remaining),
                )
                if anchored:
                    evidence_parts.append(anchored)
                    pages_extracted[fp] = set()
                    self._record_deep_evidence_read(
                        context, fp, anchored, source="structure_anchor",
                    )
                    self._record_context_telemetry(
                        context, structure_anchor_extraction_used=True,
                    )
                    continue
                self._record_context_telemetry(
                    context, structure_anchor_fallback=True,
                )
            ext = Path(fp).suffix.lower()
            is_paginated = ext in self._PAGINATED_EXTENSIONS

            tree = indexer.load_tree(fp) if indexer else None
            if tree and tree.total_pages:
                file_total_pages[fp] = tree.total_pages
                is_paginated = True
            elif is_paginated and fp not in file_total_pages:
                try:
                    from pypdf import PdfReader
                    file_total_pages[fp] = len(PdfReader(require_source(fp)).pages)
                except Exception:
                    pass

            if not is_paginated and fp not in file_total_pages:
                non_paginated_files.append(fp)
                continue

            tp = file_total_pages.get(fp)
            if tp and tp <= self._SHORT_DOC_THRESHOLD:
                fname = Path(fp).name
                try:
                    all_pages = list(range(1, tp + 1))
                    contents = DocumentExtractor.extract_pages(fp, all_pages)
                    for pc in contents:
                        if pc.content and pc.content.strip():
                            evidence_parts.append(
                                f"[{fname} p.{pc.page_number}]\n{pc.content}"
                            )
                    pages_extracted[fp] = set(all_pages)
                    total_pages += tp
                    if _DEEP_PAGINATED_EVIDENCE:
                        self._record_paginated_evidence(
                            context, fp,
                            self._order_pages_by_match_overlap(
                                fp, contents, match_snippets,
                            ),
                            source="paginated_short",
                        )
                except Exception as exc:
                    await self._logger.warning(
                        f"[Phase 4] Full extraction of short doc {fname} failed: {exc}"
                    )
                    outline_target_files.append(fp)
                continue
            outline_target_files.append(fp)

        # Direct extraction for non-paginated files (txt, md, docx, etc.)
        for fp in non_paginated_files:
            remaining = self._AGENTIC_EVIDENCE_MAX_CHARS - sum(
                len(p) for p in evidence_parts
            )
            if remaining <= 0:
                break
            content = await self._extract_non_paginated_content(
                fp, query, max_chars=remaining,
            )
            if content:
                content = self._annotate_matched_lines(fp, content, match_snippets)
                evidence_parts.append(content)
                pages_extracted[fp] = set()
                self._record_deep_evidence_read(context, fp, content, source="non_paginated")

        if evidence_parts and non_paginated_files:
            await self._expand_sibling_text_evidence(
                non_paginated_files,
                evidence_parts,
                pages_extracted,
                query,
                context,
            )

        for fp in outline_target_files:
            tp = file_total_pages.get(fp)

            # Strategy 1: LLM-analyzed TOC pages (highest quality)
            toc_outline, toc_meta = await self._build_outline_from_toc_pages(fp, tp)
            if toc_outline.strip():
                outlines[fp] = toc_outline
                outlines_meta[fp] = toc_meta
                continue

            # Strategy 2: Tree-index section map (fallback)
            tree = indexer.load_tree(fp) if indexer else None
            if tree and tree.root:
                outline, sec_meta = self._build_section_map(
                    tree.root, max_depth=self._AGENTIC_SECTION_MAP_DEPTH,
                )
                if outline.strip():
                    outlines[fp] = outline
                    outlines_meta[fp] = sec_meta
                    continue

            # Strategy 3: Sampled content outline for docs with known page count
            if tp:
                sampled_outline, sampled_meta = self._build_sampled_outline(
                    fp, tp,
                )
                outlines[fp] = sampled_outline
                outlines_meta[fp] = sampled_meta

        current_reqs = data_reqs

        if not outline_target_files and evidence_parts:
            combined = "\n\n".join(evidence_parts)
            is_complete = True
            probe_rounds = 0
            ledger: List[Dict[str, Any]] = []
            if paths and data_reqs.data_points:
                # Progressive digestion: one long-context pass resolves facts
                # early (value + verbatim support + source), names what is
                # missing, and yields the probe terms — replacing the
                # check-only requirements call plus the separate term-mining
                # call of the previous loop.
                is_complete, missing, probe_terms, ledger = await self._digest_evidence(
                    query, data_reqs, combined, context,
                )
                known_files = {str(fp) for fp in target_files}

                # --- Phase 2: Evidence sufficiency check ---
                sufficiency = self._check_evidence_sufficiency(
                    data_reqs, ledger, is_complete,
                )
                # Dynamically adjust probe rounds based on hop_type
                hop_type = data_reqs.hop_type if _SEARCH_DEPTH_ENHANCEMENT else "single"
                if hop_type == "bridge":
                    effective_probe_rounds = 3
                    effective_probe_terms = 5
                else:
                    effective_probe_rounds = self._BRIDGE_PROBE_MAX_ROUNDS
                    effective_probe_terms = self._BRIDGE_PROBE_MAX_TERMS
                # Sufficiency-based expansion: if coverage is very low, allow
                # one extra probe round beyond the hop-type default.
                if sufficiency == "continue_search":
                    effective_probe_rounds += 1

                # Phase 2: Forced bridge second-hop for bridge questions with
                # partial evidence. Triggers BEFORE the standard probe loop
                # to inject second-hop entity files into the evidence pool.
                if (
                    _SEARCH_DEPTH_ENHANCEMENT
                    and hop_type == "bridge"
                    and sufficiency != "sufficient"
                ):
                    bridge_files = await self._force_bridge_second_hop(
                        query, data_reqs, combined, known_files, paths,
                        context, match_snippets=match_snippets,
                    )
                    for fp in bridge_files:
                        known_files.add(str(fp))
                        remaining = self._AGENTIC_EVIDENCE_MAX_CHARS - len(combined)
                        if remaining <= 0:
                            break
                        content = await self._extract_non_paginated_content(
                            fp, query, max_chars=remaining,
                        )
                        if content:
                            content = self._annotate_matched_lines(
                                fp, content, match_snippets,
                            )
                            evidence_parts.append(content)
                            pages_extracted[fp] = set()
                            self._record_deep_evidence_read(
                                context, fp, content, source="bridge_second_hop",
                            )
                    if bridge_files:
                        combined = "\n\n".join(evidence_parts)
                        # Re-digest after bridge second-hop injection
                        is_complete, missing, probe_terms, ledger = await self._digest_evidence(
                            query, data_reqs, combined, context,
                        )
                        sufficiency = self._check_evidence_sufficiency(
                            data_reqs, ledger, is_complete,
                        )

                # Standard belief-probe loop with dynamic limits
                while (
                    not is_complete
                    and missing
                    and probe_rounds < effective_probe_rounds
                ):
                    new_files = await self._belief_probe_new_files(
                        query, missing, combined, known_files, paths, context,
                        terms=probe_terms[:effective_probe_terms],
                        match_snippets=match_snippets,
                    )
                    if not new_files:
                        break
                    probe_rounds += 1
                    for fp in new_files:
                        known_files.add(str(fp))
                        remaining = self._AGENTIC_EVIDENCE_MAX_CHARS - len(combined)
                        if remaining <= 0:
                            break
                        content = await self._extract_non_paginated_content(
                            fp, query, max_chars=remaining,
                        )
                        if content:
                            content = self._annotate_matched_lines(
                                fp, content, match_snippets,
                            )
                            evidence_parts.append(content)
                            pages_extracted[fp] = set()
                            self._record_deep_evidence_read(
                                context, fp, content, source="bridge_probe",
                            )
                    combined = "\n\n".join(evidence_parts)
                    # Re-digest over the full evidence so the ledger always
                    # reflects everything gathered, including bridge files.
                    is_complete, missing, probe_terms, ledger = await self._digest_evidence(
                        query, data_reqs, combined, context,
                    )
                # Phase 2: If sufficiency says "probe_missing" but is_complete
                # was True (LLM thought it was done), force one more probe.
                if (
                    _SEARCH_DEPTH_ENHANCEMENT
                    and sufficiency == "probe_missing"
                    and is_complete
                    and probe_rounds < effective_probe_rounds
                    and missing
                ):
                    extra_files = await self._belief_probe_new_files(
                        query, missing, combined, known_files, paths, context,
                        terms=probe_terms[:effective_probe_terms],
                        match_snippets=match_snippets,
                    )
                    if extra_files:
                        probe_rounds += 1
                        for fp in extra_files:
                            known_files.add(str(fp))
                            remaining = self._AGENTIC_EVIDENCE_MAX_CHARS - len(combined)
                            if remaining <= 0:
                                break
                            content = await self._extract_non_paginated_content(
                                fp, query, max_chars=remaining,
                            )
                            if content:
                                content = self._annotate_matched_lines(
                                    fp, content, match_snippets,
                                )
                                evidence_parts.append(content)
                                pages_extracted[fp] = set()
                                self._record_deep_evidence_read(
                                    context, fp, content, source="bridge_probe",
                                )
                        combined = "\n\n".join(evidence_parts)
                        is_complete, missing, probe_terms, ledger = await self._digest_evidence(
                            query, data_reqs, combined, context,
                        )
                self._record_context_telemetry(
                    context,
                    bridge_probe_rounds=probe_rounds,
                    fact_ledger_size=len(ledger),
                    fact_ledger=ledger[:12],
                )
            return RetrievalResult(
                evidence=combined[:self._AGENTIC_EVIDENCE_MAX_CHARS],
                pages_extracted={
                    fp: sorted(ps) for fp, ps in pages_extracted.items()
                },
                is_complete=is_complete,
                rounds_used=probe_rounds,
                ledger=ledger or None,
            )

        for round_idx in range(self._AGENTIC_MAX_ROUNDS):
            round_fetched_any = False

            for fp in outline_target_files:
                if total_pages >= self._AGENTIC_MAX_TOTAL_PAGES:
                    break

                fname = Path(fp).name
                fetched = pages_extracted.get(fp, set())
                outline = outlines.get(fp, "")
                sec_meta = outlines_meta.get(fp)
                tp = file_total_pages.get(fp)

                if not outline and not tp:
                    continue

                new_pages = await self._select_pages_for_data(
                    query, current_reqs, outline or "(no outline available)",
                    "\n\n".join(evidence_parts)[:8000],
                    fetched,
                    sections_meta=sec_meta,
                    total_pages=tp,
                )
                new_pages -= fetched
                if not new_pages:
                    continue

                budget = self._AGENTIC_MAX_PAGES_PER_ROUND
                capped = sorted(new_pages)[:budget]
                try:
                    contents = DocumentExtractor.extract_pages(fp, capped)
                    for pc in contents:
                        if pc.content and pc.content.strip():
                            evidence_parts.append(
                                f"[{fname} p.{pc.page_number}]\n{pc.content}"
                            )
                    pages_extracted.setdefault(fp, set()).update(capped)
                    total_pages += len(capped)
                    round_fetched_any = True
                    if _DEEP_PAGINATED_EVIDENCE:
                        self._record_paginated_evidence(
                            context, fp, contents, source="paginated_outline",
                        )
                except Exception as exc:
                    await self._logger.warning(
                        f"[Phase 4] Page extraction failed for {fname}: {exc}"
                    )

                # Append table digests for newly fetched pages only
                try:
                    from sirchmunk.utils.file_utils import get_fast_hash
                    fhash = get_fast_hash(fp)
                    if fhash:
                        tables = self._load_table_digest(self.work_path, fhash)
                        if tables:
                            new_page_set = set(capped)
                            page_tables = [
                                t for t in tables
                                if t.get("page_number") in new_page_set
                            ]
                            if page_tables:
                                table_ev = self._format_table_evidence(
                                    page_tables,
                                    max_chars=self._TABLE_EVIDENCE_DEFAULT_CHARS,
                                    query=query,
                                )
                                if table_ev:
                                    evidence_parts.append(
                                        f"[{fname} tables]\n{table_ev}"
                                    )
                except Exception:
                    pass

            context.increment_loop()

            if not round_fetched_any:
                break

            combined = "\n\n".join(evidence_parts)
            is_complete, missing = await self._check_data_requirements(
                query, current_reqs, combined,
            )
            context.increment_loop()

            await self._logger.info(
                f"[Phase 4] Round {round_idx + 1}: "
                f"{total_pages} pages, complete={is_complete}, "
                f"missing={len(missing)}"
            )

            if is_complete or not missing:
                return RetrievalResult(
                    evidence=combined[:self._AGENTIC_EVIDENCE_MAX_CHARS],
                    pages_extracted={
                        fp: sorted(ps) for fp, ps in pages_extracted.items()
                    },
                    is_complete=True,
                    rounds_used=round_idx + 1,
                )

            current_reqs = DataRequirements(
                data_points=missing,
                likely_sources=data_reqs.likely_sources,
                formula=data_reqs.formula,
                time_period=data_reqs.time_period,
                intent=data_reqs.intent,
                expected_answer_type=data_reqs.expected_answer_type,
                target_slot=data_reqs.target_slot,
                answer_constraints=list(data_reqs.answer_constraints or []),
            )

        # Fallback: if zero evidence after loop, try broad page extraction
        # for paginated files and direct content read for non-paginated ones.
        if not evidence_parts:
            await self._logger.warning(
                "[Phase 4] Zero evidence after retrieval loop, "
                "activating broad fallback"
            )
            _fallback_map = self._broad_fallback_pages(
                outline_target_files,
                file_total_pages=file_total_pages,
                pages_extracted=pages_extracted,
            )
            for fp, pages in _fallback_map.items():
                try:
                    contents = DocumentExtractor.extract_pages(fp, pages)
                    for pc in contents:
                        if pc.content and pc.content.strip():
                            evidence_parts.append(
                                f"[{Path(fp).name} p.{pc.page_number}]\n"
                                f"{pc.content}"
                            )
                    pages_extracted.setdefault(fp, set()).update(pages)
                    if _DEEP_PAGINATED_EVIDENCE:
                        self._record_paginated_evidence(
                            context, fp, contents, source="paginated_fallback",
                        )
                except Exception:
                    continue

            # Non-paginated fallback for files not yet extracted
            if not evidence_parts:
                for fp in target_files:
                    if fp in pages_extracted:
                        continue
                    content = await self._extract_non_paginated_content(
                        fp, query,
                    )
                    if content:
                        evidence_parts.append(content)
                        pages_extracted[fp] = set()
                        self._record_deep_evidence_read(context, fp, content, source="broad_fallback")
                        break

        combined = "\n\n".join(evidence_parts)
        return RetrievalResult(
            evidence=combined[:self._AGENTIC_EVIDENCE_MAX_CHARS],
            pages_extracted={
                fp: sorted(ps) for fp, ps in pages_extracted.items()
            },
            is_complete=False,
            rounds_used=self._AGENTIC_MAX_ROUNDS,
        )

    def _broad_fallback_pages(
        self,
        target_files: List[str],
        file_total_pages: Dict[str, int],
        pages_extracted: Dict[str, Set[int]],
    ) -> Dict[str, List[int]]:
        """Broad fallback: select pages from first target file.

        Activated when normal page selection yields zero evidence.
        Uses a simple heuristic: financial data typically appears in
        the first third of the document (after TOC but before appendices).

        Args:
            target_files: Candidate files in priority order.
            file_total_pages: Map of file path to total page count.
            pages_extracted: Map of file path to already-extracted pages.

        Returns:
            Map of file path to a small list of fallback page numbers.
        """
        result: Dict[str, List[int]] = {}
        for fp in target_files[:1]:  # Only first file
            total = file_total_pages.get(fp)
            if not total:
                try:
                    from pypdf import PdfReader
                    total = len(PdfReader(require_source(fp)).pages)
                except Exception:
                    total = 0
            if not total:
                continue
            fetched = pages_extracted.get(fp, set())
            # Target pages: first 4 + middle 4
            start_pages = list(range(1, min(5, total + 1)))
            mid = total // 3
            mid_pages = list(range(mid, min(mid + 4, total + 1)))
            pages = sorted(set(start_pages + mid_pages) - fetched)
            if pages:
                result[fp] = pages[:8]
        return result

    async def _focus_evidence(
        self,
        query: str,
        evidence: str,
    ) -> Optional[str]:
        """Stage 1: Focus evidence by selecting relevant verbatim passages.

        Performs a focused LLM call to identify and quote the most relevant
        passages from the evidence. The output contains exact quotes (no
        transformation) that direct the synthesis LLM's attention to the
        right data, reducing noise without precision loss.

        Returns the focused evidence block, or None if the call fails —
        in which case the caller falls back to single-stage synthesis.
        """
        from sirchmunk.llm.prompts import EVIDENCE_FOCUS

        prompt = EVIDENCE_FOCUS.format(
            user_input=query,
            text_content=evidence,
        )
        try:
            resp = await self.llm.achat(
                messages=[{"role": "user", "content": prompt}],
                stream=False,
            )
            self.llm_usages.append(resp.usage)
            content = resp.content or ""
            if "<FOCUSED_EVIDENCE>" not in content:
                return None
            match = re.search(
                r"<FOCUSED_EVIDENCE>(.*?)</FOCUSED_EVIDENCE>",
                content,
                re.DOTALL,
            )
            return match.group(1).strip() if match else None
        except Exception:
            return None

    async def _synthesize_from_retrieval(
        self,
        query: str,
        intent: str,
        retrieval: RetrievalResult,
        file_paths: List[str],
        formula: Optional[str] = None,
        background_context: str = "",
        data_reqs: Optional[DataRequirements] = None,
        context: Optional["SearchContext"] = None,
    ) -> Tuple[str, bool, Optional["KnowledgeCluster"]]:
        """Synthesize final answer from agentic retrieval evidence."""
        if not retrieval.evidence.strip():
            return _NO_RESULTS_MESSAGE, False, None

        evidence = retrieval.evidence
        # D4: prepend the digested fact ledger so synthesis assembles the
        # answer along a pre-verified reasoning chain instead of rebuilding it
        # from the raw pile; the full evidence stays in context as the
        # source-grounded fallback.
        ledger_block = self._format_fact_ledger(retrieval.ledger)
        if ledger_block:
            evidence = f"{ledger_block}\n\n{evidence}"
        if formula and intent == "computation":
            evidence = f"[Required Formula: {formula}]\n\n{evidence}"

        if background_context:
            evidence = (
                f"[Background Context]\n"
                f"{background_context[:2000]}\n\n{evidence}"
            )

        if intent in self._TWO_STAGE_INTENTS:
            focused = await self._focus_evidence(query, evidence)
            if focused:
                evidence = (
                    f"[Key Evidence Passages]\n{focused}\n\n"
                    f"[Full Evidence]\n{evidence}"
                )

        synth_prompt = self._select_synthesis_prompt(
            query,
            evidence,
            intent,
            answer_contract=self._format_answer_contract(data_reqs),
        )
        resp = await self.llm.achat(
            messages=[{"role": "user", "content": synth_prompt}],
            stream=True,
        )
        self.llm_usages.append(resp.usage)

        raw = resp.content or ""
        answer, should_save, should_answer = self._parse_summary_response(raw)
        answer = self._finalize_answer(query, answer, data_reqs)
        target_slot_check = self._verify_target_slot_answer(query, answer, evidence, data_reqs)
        self._record_context_telemetry(context, **target_slot_check)
        if not should_answer and self._is_refusal_answer(answer):
            fallback = self._refusal_fallback_answer(answer, retrieval.evidence, context)
            if fallback is not None:
                return fallback, False, None
            return _NO_RESULTS_MESSAGE, False, None

        accepted, reason = self._evaluate_evidence_acceptance(
            query, retrieval.evidence, should_answer,
            retrieval_complete=retrieval.is_complete,
        )
        await self._logger.info(
            f"[Phase 4.5] Synthesis: accepted={accepted} ({reason})"
        )

        if not accepted:
            fallback = self._refusal_fallback_answer(answer, retrieval.evidence, context)
            if fallback is not None:
                return fallback, False, None
            return _NO_RESULTS_MESSAGE, False, None

        cluster = self._make_answer_cluster(
            query, retrieval.evidence[:5000], "AGT",
            file_paths=list(retrieval.pages_extracted.keys())[:3],
        )
        cluster.content = retrieval.evidence
        return answer, should_save, cluster

    # ------------------------------------------------------------------
    # LLM-powered document outline from TOC pages
    # ------------------------------------------------------------------

    _TOC_ANALYSIS_PAGES: List[int] = [1, 2, 3, 4, 5]

    async def _build_outline_from_toc_pages(
        self,
        file_path: str,
        total_pages: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Build a section map by extracting and LLM-analyzing TOC pages.

        Extracts the first few pages of a PDF (where the Table of Contents
        typically resides), sends the text to the LLM for structural parsing,
        and returns an outline string plus section metadata in the same format
        as ``_build_section_map()`` for seamless integration.

        Results are cached per file hash to avoid repeated LLM calls.
        """
        from sirchmunk.utils.file_utils import get_fast_hash

        fhash = get_fast_hash(file_path)
        if not fhash:
            return "", []

        cache_dir = self.work_path / ".cache" / "compile" / "toc_outlines"
        cache_path = cache_dir / f"{fhash}.json"

        sections_raw: Optional[list] = None
        if cache_path.exists():
            try:
                sections_raw = json.loads(cache_path.read_text())
            except Exception:
                pass

        if sections_raw is None:
            try:
                contents = DocumentExtractor.extract_pages(
                    file_path, self._TOC_ANALYSIS_PAGES,
                )
                toc_text = "\n\n".join(
                    f"--- Page {pc.page_number} ---\n{pc.content}"
                    for pc in contents if pc.content and pc.content.strip()
                )
                if len(toc_text.strip()) < 200:
                    return "", []

                tp = total_pages or len(contents)
                prompt = DEEP_TOC_ANALYSIS.format(
                    toc_page_text=toc_text[:12000],
                    total_pages=tp,
                )
                resp = await self.llm.achat(
                    [{"role": "user", "content": prompt}], stream=False,
                )
                self.llm_usages.append(resp.usage)

                raw = (resp.content or "").strip()
                sections_raw = self._extract_json_array(raw)
                if sections_raw is None:
                    sections_raw = []

                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(sections_raw, ensure_ascii=False))
            except Exception as exc:
                await self._logger.warning(
                    f"[Phase 4] TOC outline extraction failed: {exc}"
                )
                return "", []

        if not sections_raw:
            return "", []

        return self._toc_sections_to_outline(sections_raw, total_pages)

    @staticmethod
    def _toc_sections_to_outline(
        sections_raw: list,
        total_pages: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Convert raw TOC section list to outline string and metadata."""
        sections_meta: List[Dict[str, Any]] = []

        for i, sec in enumerate(sections_raw):
            if not isinstance(sec, dict):
                continue
            title = str(sec.get("title", "")).strip()
            if not title:
                continue

            ps = sec.get("page_start")
            pe = sec.get("page_end")
            level = int(sec.get("level", 1)) - 1

            page_range = None
            if ps is not None:
                ps = int(ps)
                pe = int(pe) if pe is not None else (total_pages or ps)
                page_range = [ps, pe]

            idx = len(sections_meta)
            sections_meta.append({
                "idx": idx,
                "title": title,
                "page_range": page_range,
                "char_range": None,
                "depth": level,
                "node_id": f"toc_{idx}",
                "summary": "",
            })

        # Post-process: fix page_range errors from LLM inference
        for i, sec in enumerate(sections_meta):
            pr = sec.get("page_range")
            if not pr:
                continue
            needs_fix = pr[1] < pr[0]
            if not needs_fix and pr[1] == pr[0] and i + 1 < len(sections_meta):
                next_pr = sections_meta[i + 1].get("page_range")
                needs_fix = next_pr and next_pr[0] == pr[0]
            if needs_fix:
                for j in range(i + 1, len(sections_meta)):
                    next_pr = sections_meta[j].get("page_range")
                    if next_pr and next_pr[0] > pr[0]:
                        pr[1] = next_pr[0] - 1
                        break
                else:
                    pr[1] = total_pages or pr[0]

        lines: List[str] = []
        for sec in sections_meta:
            pr = sec.get("page_range")
            indent = "  " * sec["depth"]
            page_str = f"(p{pr[0]}-{pr[1]})" if pr else ""
            lines.append(f"[{sec['idx']}] {indent}{sec['title']} {page_str}")

        return "\n".join(lines), sections_meta

    @staticmethod
    def _build_sampled_outline(
        file_path: str,
        total_pages: int,
        interval: int = 10,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Build an outline by sampling page content at regular intervals.

        Used as a fallback when TOC parsing and tree indices are unavailable.
        Gives the LLM enough context to make informed page selections.
        """
        sample_pages = list(range(1, total_pages + 1, interval))
        if total_pages not in sample_pages:
            sample_pages.append(total_pages)

        sections_meta: List[Dict[str, Any]] = []
        lines: List[str] = []

        try:
            contents = DocumentExtractor.extract_pages(file_path, sample_pages)
            page_snippets = {
                pc.page_number: (pc.content or "").strip()[:200]
                for pc in contents if pc.content
            }
        except Exception:
            page_snippets = {}

        for i, pg in enumerate(sample_pages):
            snippet = page_snippets.get(pg, "")
            snippet_clean = " ".join(snippet.split())[:150]
            next_pg = sample_pages[i + 1] if i + 1 < len(sample_pages) else total_pages
            page_range = [pg, next_pg]

            title = f'p{pg}: "{snippet_clean}..."' if snippet_clean else f"p{pg}"
            sections_meta.append({
                "idx": i, "title": title,
                "page_range": page_range, "char_range": None,
                "depth": 0, "node_id": f"sample_{i}", "summary": "",
            })
            lines.append(f"[{i}] {title} (p{page_range[0]}-{page_range[1]})")

        return "\n".join(lines), sections_meta

    # ------------------------------------------------------------------
    # Deep Structured Reasoning pipeline (legacy, used by older code paths)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_section_map(
        root: Any,
        max_depth: int = 2,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Build a lightweight section map from the top layers of a tree index.

        Args:
            root: A ``TreeNode`` root from a ``DocumentTree``.

        Returns a human-readable map string (with numbered indices so the LLM
        can reference specific sections) and a parallel list of section
        metadata dicts for programmatic use.
        """
        sections: List[Dict[str, Any]] = []

        def _walk(node: Any, depth: int) -> None:
            if depth > max_depth:
                return
            pr = node.page_range
            idx = len(sections)
            sections.append({
                "idx": idx,
                "title": node.title,
                "page_range": list(pr) if pr else None,
                "char_range": list(node.char_range) if getattr(node, "char_range", None) else None,
                "depth": depth,
                "node_id": node.node_id,
                "summary": (node.summary or "")[:120],
            })
            for child in node.children:
                _walk(child, depth + 1)

        children = root.children if root.children else [root]
        while len(children) == 1 and children[0].children and not children[0].leaf:
            children = children[0].children

        for child in children:
            _walk(child, 0)

        map_lines: List[str] = []
        for sec in sections:
            indent = "  " * sec["depth"]
            pr = sec.get("page_range")
            page_str = f"(p{pr[0]}-{pr[1]})" if pr and pr[0] else ""
            map_lines.append(f"[{sec['idx']}] {indent}{sec['title']} {page_str}")

        return "\n".join(map_lines), sections

    # ------------------------------------------------------------------
    # Spec-path caching  (Task 4)
    # ------------------------------------------------------------------

    @staticmethod
    def _spec_hash(path_str: str) -> str:
        """Deterministic hash of a search path string for cache filename."""
        return hashlib.sha256(cache_partition(path_str).encode("utf-8")).hexdigest()[:16]

    def _spec_file(self, path_str: str) -> Path:
        """Return the spec-cache file path for a given search path."""
        return self.spec_path / f"{self._spec_hash(path_str)}.json"

    async def _load_spec_context(
        self,
        paths: List[str],
        *,
        stale_hours: float = 72.0,
    ) -> str:
        """Load cached spec context for each search path and merge.

        Returns a condensed text block summarising previously-cached
        directory metadata that the ReAct agent can use as a hint.
        Stale files (older than ``stale_hours``) are silently ignored.

        Args:
            paths: Normalised list of path strings.
            stale_hours: Maximum age of the cache in hours before it is
                considered stale and skipped (default: 72).

        Returns:
            Merged context string, or empty string if nothing cached.
        """
        parts: List[str] = []
        now = datetime.now(timezone.utc)
        stale_seconds = stale_hours * 3600

        for sp in paths:
            spec_file = self._spec_file(sp)
            if not spec_file.exists():
                continue
            try:
                raw = spec_file.read_text(encoding="utf-8")
                data = json.loads(raw)
                if current_policy() is not None:
                    sources = data.get("files_read", [])
                    metadata = data.get("file_metadata", [])
                    if (not sources or not all(source_allowed(p) for p in sources)
                            or any(not source_allowed(fm.get("path")) for fm in metadata)):
                        continue

                # Skip if stale (handle both naive and aware timestamps)
                cached_at = datetime.fromisoformat(data.get("cached_at", "2000-01-01"))
                if cached_at.tzinfo is None:
                    cached_at = cached_at.replace(tzinfo=timezone.utc)
                if (now - cached_at).total_seconds() > stale_seconds:
                    await self._logger.debug(f"[SpecCache] Stale cache for {sp} (>{stale_hours}h), skipping")
                    continue

                summary = data.get("summary", "")
                # Append file metadata (title + preview) for richer context
                file_meta = data.get("file_metadata", [])
                meta_lines: List[str] = []
                for fm in file_meta:
                    title = fm.get("title", "")
                    preview = fm.get("preview", "")
                    kw = fm.get("keywords", [])
                    line = f"  - {fm.get('filename', '?')}"
                    if title:
                        line += f"  [title: {title}]"
                    if kw:
                        line += f"  [keywords: {', '.join(kw[:5])}]"
                    if preview:
                        line += f"\n    preview: {preview[:200]}"
                    meta_lines.append(line)

                combined = summary or ""
                if meta_lines:
                    combined += "\nKnown files:\n" + "\n".join(meta_lines)
                if combined:
                    parts.append(f"[{sp}]\n{combined}")
            except Exception as exc:
                await self._logger.debug(f"[SpecCache] Failed to load {spec_file}: {exc}")

        return "\n\n".join(parts)

    async def _save_spec_context(
        self,
        paths: List[str],
        context: SearchContext,
        scan_result=None,
    ) -> None:
        """Persist spec-path context for each search path.

        Saves a JSON file per search-path containing: directory stats,
        files discovered, dir_scan file metadata (title, preview, keywords),
        searches performed, and a short summary.
        Uses ``self._spec_lock`` to prevent concurrent-write corruption.

        Args:
            paths: Normalised list of path strings.
            context: Completed SearchContext from a ReAct session.
            scan_result: Optional ScanResult from DirectoryScanner.scan().
        """
        # Build a path→FileCandidate lookup from scan_result
        scan_candidates: Dict[str, Any] = {}
        if scan_result is not None:
            for c in getattr(scan_result, "candidates", []):
                scan_candidates[c.path] = c

        async with self._spec_lock:
            for sp in paths:
                spec_file = self._spec_file(sp)
                try:
                    # Collect relevant info for this specific path
                    files_in_path = [
                        f for f in context.read_file_ids if f.startswith(sp) and source_allowed(f)
                    ]
                    searches = context.search_history

                    # Build a brief summary
                    summary_lines = [
                        f"Total files read: {len(files_in_path)}",
                        f"Searches: {', '.join(searches[:10])}",
                    ]
                    if files_in_path:
                        summary_lines.append("Files read:")
                        for fp in files_in_path[:20]:
                            summary_lines.append(f"  - {fp}")

                    # Collect dir_scan metadata for files under this search path
                    file_metadata: List[Dict[str, Any]] = []
                    for cpath, cand in scan_candidates.items():
                        if cpath.startswith(sp) and source_allowed(cpath):
                            entry: Dict[str, Any] = {
                                "path": cand.path,
                                "filename": cand.filename,
                                "extension": cand.extension,
                                "size_bytes": cand.size_bytes,
                                "mime_type": cand.mime_type,
                            }
                            if cand.title:
                                entry["title"] = cand.title
                            if cand.author:
                                entry["author"] = cand.author
                            if cand.page_count:
                                entry["page_count"] = cand.page_count
                            if cand.keywords:
                                entry["keywords"] = cand.keywords
                            if cand.preview:
                                entry["preview"] = cand.preview[:500]
                            if cand.encoding:
                                entry["encoding"] = cand.encoding
                            if cand.line_count:
                                entry["line_count"] = cand.line_count
                            if cand.relevance:
                                entry["relevance"] = cand.relevance
                            if cand.reason:
                                entry["reason"] = cand.reason
                            file_metadata.append(entry)

                    data = {
                        "search_path": sp,
                        "cached_at": datetime.now(timezone.utc).isoformat(),
                        "total_llm_tokens": context.total_llm_tokens,
                        "loop_count": context.loop_count,
                        "files_read": files_in_path,
                        "search_history": searches,
                        "summary": "\n".join(summary_lines),
                        "file_metadata": file_metadata,
                        "retrieval_logs": [
                            log.to_dict() for log in context.retrieval_logs
                        ],
                    }

                    # Atomic write: write to temp, then rename
                    tmp_path = spec_file.with_suffix(".tmp")
                    tmp_path.write_text(
                        json.dumps(data, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    tmp_path.replace(spec_file)

                    await self._logger.debug(
                        f"[SpecCache] Saved spec for {sp} -> {spec_file.name} "
                        f"({len(file_metadata)} file entries)"
                    )

                except Exception as exc:
                    await self._logger.warning(f"[SpecCache] Failed to save spec for {sp}: {exc}")

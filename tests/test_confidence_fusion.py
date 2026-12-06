"""Regression tests for ConfidenceFusionPolicy edge cases.

Covers the empty-RRF fallback of ``ConfidenceFusionPolicy.fuse``: the
fallback must construct ``ConfidenceDecision`` with all five positional
fields (``supporting_routes`` included). Missing the fifth positional
argument raises ``TypeError`` at request time on the DEEP low-confidence
path (observed as an HTTP 500 from ``POST /api/v1/search`` when every
route ranking is empty).
"""

from __future__ import annotations

from sirchmunk.retrieve.confidence import (
    ConfidenceDecision,
    ConfidenceFusionPolicy,
)


def test_fuse_empty_rankings_returns_empty_decision() -> None:
    decision = ConfidenceFusionPolicy().fuse({})

    assert isinstance(decision, ConfidenceDecision)
    assert decision.ranked_files == []
    assert decision.fusion_scores == {}
    assert decision.global_confidence == {}
    assert decision.route_confidence == {}
    assert decision.supporting_routes == {}
    assert decision.reason == "no_candidates"


def test_fuse_rankings_without_matches_returns_empty_decision() -> None:
    # Route rankings present but containing no usable file paths must hit
    # the same empty-RRF fallback.
    decision = ConfidenceFusionPolicy().fuse({"semantic": [], "lexical": ["", ""]})

    assert isinstance(decision, ConfidenceDecision)
    assert decision.ranked_files == []
    assert decision.reason == "no_candidates"

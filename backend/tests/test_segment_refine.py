"""Tests for segment-level timestamp refinement."""

import json

from services.segment_refine import match_best_segment


def test_match_best_segment_picks_highest_overlap() -> None:
    payload = [
        {"start": 0, "end": 5, "text": "hello world intro"},
        {"start": 12, "end": 16, "text": "Audio provided by SampleFiles"},
    ]
    r = match_best_segment("When is SampleFiles mentioned?", json.dumps(payload))
    assert r is not None
    assert r[0] == 12.0
    assert r[1] == 16.0
    assert "SampleFiles" in r[2]


def test_match_best_segment_tie_prefers_later() -> None:
    payload = [
        {"start": 1, "end": 2, "text": "word audio here"},
        {"start": 10, "end": 12, "text": "word audio there"},
    ]
    r = match_best_segment("audio", json.dumps(payload))
    assert r is not None
    assert r[0] == 10.0


def test_match_best_segment_no_keywords_returns_none() -> None:
    assert match_best_segment("   ", "[]") is None


def test_match_best_segment_invalid_json() -> None:
    assert match_best_segment("hello", "not-json") is None

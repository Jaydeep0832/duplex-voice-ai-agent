"""Unit tests for the SessionMetrics config block (latency-fixes FR-2.2).

Summary JSON gains a top-level "config" block when a config dict is
provided; with no config the summary is unchanged (default behavior).
"""

import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.telemetry import metrics as metrics_mod


@pytest.fixture(autouse=True)
def logs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield tmp_path


def read_summary(tmp_path):
    logs_dir = tmp_path / "logs"
    files = list(logs_dir.glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


def _complete_turn(sm):
    t = sm.start_turn("voice")
    t._monotonic = {
        "endpoint_detected": 0.0,
        "final_transcript": 0.05,
        "llm_request_sent": 0.05,
        "llm_first_token": 0.05,
        "llm_last_token": 0.10,
        "first_tts_chunk": 0.8,
        "last_tts_chunk": 1.0,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    sm.finish_turn(t, "hi", "hello", "completed")


def test_summary_contains_config_block(tmp_path):
    config = {
        "endpointing_ms": 600,
        "tts_provider": "deepgram",
        "tts_voice": "aura-2-thalia-en",
        "llm_model": "qwen/qwen3.8-27b",
    }
    sm = metrics_mod.SessionMetrics(config=config)
    _complete_turn(sm)
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert summary["config"] == config


def test_config_set_after_construction(tmp_path):
    sm = metrics_mod.SessionMetrics()
    sm.set_config({
        "endpointing_ms": 700,
        "tts_provider": "edge",
        "tts_voice": "en-US-AriaNeural",
        "llm_model": "qwen/qwen3.8-27b",
    })
    _complete_turn(sm)
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert summary["config"]["endpointing_ms"] == 700
    assert summary["config"]["tts_provider"] == "edge"


def test_no_config_summary_unchanged(tmp_path):
    sm = metrics_mod.SessionMetrics()  # no config given
    _complete_turn(sm)
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert "config" not in summary
    # default behavior intact
    assert summary["turn_count_completed"] == 1
    assert "end_to_end" in summary["intervals"]


def test_set_config_with_none_clears(tmp_path):
    sm = metrics_mod.SessionMetrics(config={"endpointing_ms": 600})
    sm.set_config(None)
    _complete_turn(sm)
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert "config" not in summary

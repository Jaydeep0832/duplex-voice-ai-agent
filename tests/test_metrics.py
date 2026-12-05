"""Unit tests for metrics.py (latency instrumentation).

No network, no live APIs. The logs directory is redirected to tmp_path by
changing the process working directory (metrics.py resolves `logs/`
relative to cwd).
"""

import asyncio
import importlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.telemetry import metrics as metrics_mod


@pytest.fixture(autouse=True)
def logs_in_tmp(tmp_path, monkeypatch):
    """Redirect the relative `logs/` dir into tmp_path for every test."""
    monkeypatch.chdir(tmp_path)
    yield tmp_path


def read_jsonl(tmp_path):
    logs_dir = tmp_path / "logs"
    files = list(logs_dir.glob("*.jsonl"))
    assert len(files) == 1, f"expected exactly one jsonl file, got {files}"
    lines = files[0].read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_summary(tmp_path):
    logs_dir = tmp_path / "logs"
    files = list(logs_dir.glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


# ── TurnTimer ────────────────────────────────────────────────────────────────

def make_full_voice_timer():
    t = metrics_mod.TurnTimer("sess-1", 7, "voice")
    t._monotonic = {
        "endpoint_detected": 0.000,
        "final_transcript": 0.300,
        "llm_request_sent": 0.350,
        "llm_first_token": 0.550,
        "llm_last_token": 0.900,
        "first_tts_chunk": 1.100,
        "last_tts_chunk": 1.600,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    return t


def test_mark_records_keys_in_timestamps():
    t = metrics_mod.TurnTimer("s", 1, "voice")
    t.mark("endpoint_detected")
    t.mark("llm_request_sent")
    d = t.to_dict()
    assert "endpoint_detected" in d["timestamps_server"]
    assert "llm_request_sent" in d["timestamps_server"]
    assert "endpoint_detected" in d["timestamps_server_utc"]


def test_to_dict_schema_and_fields():
    t = make_full_voice_timer()
    d = t.to_dict()
    assert d["schema_version"] == 2
    for field in (
        "schema_version", "session_id", "turn_id", "trigger", "status",
        "timestamps_server", "timestamps_server_utc", "timestamps_client",
        "intervals_server_ms", "intervals_client_ms", "user_text", "agent_text",
        "eot_decision", "eot_latency_ms", "backchannel_played", "barge_in",
    ):
        assert field in d, f"missing top-level field {field}"
    assert d["session_id"] == "sess-1"
    assert d["turn_id"] == 7
    assert d["trigger"] == "voice"
    # interval math: (end - start) in ms
    assert d["intervals_server_ms"]["stt_delay"] == 300
    assert d["intervals_server_ms"]["llm_time_to_first_token"] == 200
    assert d["intervals_server_ms"]["llm_total"] == 550
    assert d["intervals_server_ms"]["tts_first_audio"] == 550
    assert d["intervals_server_ms"]["tts_total"] == 1050
    assert d["intervals_server_ms"]["end_to_end"] == 1100


def test_missing_marks_produce_none_intervals():
    t = metrics_mod.TurnTimer("s", 2, "voice")
    t._monotonic = {"endpoint_detected": 0.0, "llm_request_sent": 0.1}
    d = t.to_dict()
    # no llm_first_token -> tts_first_audio / tts_total are None
    assert d["intervals_server_ms"]["tts_first_audio"] is None
    assert d["intervals_server_ms"]["tts_total"] is None
    # no final_transcript -> stt_delay None
    assert d["intervals_server_ms"]["stt_delay"] is None
    # no first_tts_chunk -> end_to_end None
    assert d["intervals_server_ms"]["end_to_end"] is None


def test_text_triggered_turn():
    t = metrics_mod.TurnTimer("s", 3, "text")
    t._monotonic = {
        "user_text_received": 0.000,
        "llm_request_sent": 0.050,
        "llm_first_token": 0.250,
        "llm_last_token": 0.500,
        "first_tts_chunk": 0.700,
        "last_tts_chunk": 1.000,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    d = t.to_dict()
    assert d["intervals_server_ms"]["stt_delay"] == 0
    # end_to_end measured from user_text_received
    assert d["intervals_server_ms"]["end_to_end"] == 700


# ── SessionMetrics ────────────────────────────────────────────────────────────

def test_start_turn_increments_turn_id():
    sm = metrics_mod.SessionMetrics()
    t1 = sm.start_turn("voice")
    t2 = sm.start_turn("voice")
    t3 = sm.start_turn("text")
    assert isinstance(t1, metrics_mod.TurnTimer)
    assert t2.turn_id == t1.turn_id + 1
    assert t3.turn_id == t2.turn_id + 1
    assert t3.trigger == "text"
    assert t1.session_id == sm.session_id


def test_finish_turn_writes_jsonl_line(tmp_path):
    sm = metrics_mod.SessionMetrics()
    t = sm.start_turn("voice")
    t._monotonic = {
        "endpoint_detected": 0.0,
        "final_transcript": 0.2,
        "llm_request_sent": 0.3,
        "llm_first_token": 0.5,
        "llm_last_token": 0.8,
        "first_tts_chunk": 1.0,
        "last_tts_chunk": 1.4,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    sm.finish_turn(t, "hello", "hi there", "completed")
    records = read_jsonl(tmp_path)
    assert len(records) == 1
    rec = records[0]
    assert rec["status"] == "completed"
    assert rec["user_text"] == "hello"
    assert rec["agent_text"] == "hi there"
    assert rec["turn_id"] == 1
    assert rec["intervals_server_ms"]["stt_delay"] == 200
    assert rec["intervals_server_ms"]["end_to_end"] == 1000


def test_interrupted_turn_has_null_intervals(tmp_path):
    sm = metrics_mod.SessionMetrics()
    t = sm.start_turn("voice")
    t.mark("endpoint_detected")
    sm.finish_turn(t, "partial", "", "interrupted")
    records = read_jsonl(tmp_path)
    rec = records[0]
    assert rec["status"] == "interrupted"
    iv = rec["intervals_server_ms"]
    assert iv["llm_time_to_first_token"] is None
    assert iv["end_to_end"] is None
    # summary must not include interrupted turns
    assert len(sm._completed) == 0


def test_merge_client_metrics_appends_update_line(tmp_path):
    sm = metrics_mod.SessionMetrics()
    t = sm.start_turn("voice")
    t._monotonic = {
        "endpoint_detected": 0.0,
        "final_transcript": 0.1,
        "llm_request_sent": 0.2,
        "llm_first_token": 0.4,
        "llm_last_token": 0.6,
        "first_tts_chunk": 0.8,
        "last_tts_chunk": 1.0,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    sm.finish_turn(t, "hi", "hello", "completed")
    sm.merge_client_metrics(
        1, {"user_final": 123.0}, {"perceived_response_ms": 900}
    )
    records = read_jsonl(tmp_path)
    assert len(records) == 2
    update = records[1]
    assert update["type"] == "update"
    assert update["turn_id"] == 1
    assert update["intervals_client_ms"] == {"perceived_response_ms": 900}
    # in-memory completed record also merged
    assert sm._completed[0]["intervals_client_ms"]["perceived_response_ms"] == 900


def _complete_turn(sm, e2e_ms, turn_no):
    t = sm.start_turn("voice")
    t._monotonic = {
        "endpoint_detected": 0.0,
        "final_transcript": 0.05,
        "llm_request_sent": 0.05,
        "llm_first_token": 0.05,
        "llm_last_token": 0.10,
        "first_tts_chunk": e2e_ms / 1000.0,
        "last_tts_chunk": (e2e_ms + 150) / 1000.0,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    sm.finish_turn(t, f"q{turn_no}", f"a{turn_no}", "completed")


def test_write_summary_stats_over_completed_turns(tmp_path):
    sm = metrics_mod.SessionMetrics()
    # one interrupted turn (must be excluded) + three completed turns
    ti = sm.start_turn("voice")
    ti.mark("endpoint_detected")
    sm.finish_turn(ti, "x", "", "interrupted")
    _complete_turn(sm, 1000, 1)
    _complete_turn(sm, 2000, 2)
    _complete_turn(sm, 1500, 3)

    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert summary["turn_count_total"] == 4
    assert summary["turn_count_completed"] == 3

    e2e = summary["intervals"]["end_to_end"]
    assert e2e["count"] == 3
    assert e2e["min"] == 1000
    assert e2e["max"] == 2000
    assert e2e["mean"] == 1500
    assert e2e["median"] == 1500
    # statistics.quantiles(n=20)[18] over [1000, 1500, 2000] -> 1950
    assert e2e["p95"] == 1950

    tts = summary["intervals"]["tts_total"]
    assert tts["count"] == 3
    # tts_total = last_tts_chunk - llm_first_token = (e2e + 150) - 50
    assert tts["min"] == 1100
    assert tts["max"] == 2100


def test_summary_uses_only_completed_turns(tmp_path):
    sm = metrics_mod.SessionMetrics()
    ti = sm.start_turn("voice")
    sm.finish_turn(ti, "x", "", "interrupted")  # no marks, no intervals
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert summary["turn_count_completed"] == 0
    assert summary["intervals"] == {}


# ── INSTRUMENTATION_ENABLED=false ────────────────────────────────────────────

@pytest.fixture
def disabled_metrics(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INSTRUMENTATION_ENABLED", "false")
    mod = importlib.reload(metrics_mod)
    yield mod
    monkeypatch.delenv("INSTRUMENTATION_ENABLED", raising=False)
    importlib.reload(metrics_mod)


def test_disabled_no_logs_and_noops(disabled_metrics, tmp_path):
    sm = disabled_metrics.SessionMetrics()
    assert sm._jsonl is None
    t = sm.start_turn("voice")
    assert t.to_dict() == {}
    t.mark("endpoint_detected")
    assert t.to_dict() == {}
    sm.finish_turn(t, "u", "a", "completed")
    sm.merge_client_metrics(1, {}, {})
    asyncio.run(sm.write_summary())
    # nothing written to tmp_path
    assert list(tmp_path.rglob("*.jsonl")) == []
    assert list(tmp_path.rglob("*.json")) == []

    timer = disabled_metrics.TurnTimer("s", 1, "text")
    timer.mark("k")
    assert timer.to_dict() is None
    assert timer._monotonic == {}


# ── Exception swallowing ───────────────────────────────────────────────────────

def test_io_error_does_not_propagate(tmp_path, monkeypatch):
    # `logs` exists as a FILE, so os.makedirs("logs") fails inside init
    (tmp_path / "logs").write_text("not a dir", encoding="utf-8")
    sm = metrics_mod.SessionMetrics()  # must not raise
    assert sm._jsonl is None

    t = sm.start_turn("voice")
    t._monotonic = {"endpoint_detected": 0.0, "first_tts_chunk": 0.5}
    t._utc = {"endpoint_detected": "2026-01-01T00:00:00.000Z",
              "first_tts_chunk": "2026-01-01T00:00:00.500Z"}
    # finish/merge/summary must all swallow the underlying I/O failure
    sm.finish_turn(t, "u", "a", "completed")
    sm.merge_client_metrics(1, {}, {})
    asyncio.run(sm.write_summary())
    assert (tmp_path / "logs").is_file()  # never turned into a directory


def test_append_line_failure_is_swallowed(tmp_path, monkeypatch):
    sm = metrics_mod.SessionMetrics()
    # make the open jsonl handle invalid: close it so writes raise
    sm._jsonl.close()
    sm._jsonl = None  # would no-op; instead force a raising handle
    class Boom:
        def write(self, *_):
            raise OSError("disk on fire")
        def flush(self):
            raise OSError("disk on fire")
    sm._jsonl = Boom()
    t = sm.start_turn("voice")
    t._monotonic = {"endpoint_detected": 0.0, "first_tts_chunk": 0.5}
    sm.finish_turn(t, "u", "a", "completed")  # must not raise


# ── stt_delay via last_audio_packet_sent (latency-fixes FR-3) ──────────────────

def make_stt_timer(last_audio=None, endpoint=None, final=0.300):
    t = metrics_mod.TurnTimer("s", 10, "voice")
    t._monotonic = {"final_transcript": final}
    if endpoint is not None:
        t._monotonic["endpoint_detected"] = endpoint
    if last_audio is not None:
        t._monotonic["last_audio_packet_sent"] = last_audio
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    return t


def test_stt_delay_uses_last_audio_packet_sent_when_set():
    # last audio forwarded at 0.050, final transcript at 0.300 -> 250 ms
    t = make_stt_timer(last_audio=0.050, endpoint=0.000)
    d = t.to_dict()
    assert d["intervals_server_ms"]["stt_delay"] == 250


def test_stt_delay_prefers_last_audio_over_endpoint_fallback():
    # if both exist, last_audio_packet_sent wins (endpoint fallback would be 300)
    t = make_stt_timer(last_audio=0.250, endpoint=0.000)
    d = t.to_dict()
    assert d["intervals_server_ms"]["stt_delay"] == 50


def test_stt_delay_falls_back_to_endpoint_when_last_audio_missing():
    t = make_stt_timer(last_audio=None, endpoint=0.100)
    d = t.to_dict()
    assert d["intervals_server_ms"]["stt_delay"] == 200


def test_stt_delay_null_when_both_missing():
    t = make_stt_timer(last_audio=None, endpoint=None)
    d = t.to_dict()
    assert d["intervals_server_ms"]["stt_delay"] is None


def test_stt_delay_zero_for_text_turn_even_with_last_audio():
    t = metrics_mod.TurnTimer("s", 11, "text")
    t._monotonic = {
        "user_text_received": 0.000,
        "last_audio_packet_sent": 0.100,  # stray stamp must not matter
        "final_transcript": 0.300,
    }
    t._utc = {k: "2026-01-01T00:00:00.000Z" for k in t._monotonic}
    d = t.to_dict()
    assert d["intervals_server_ms"]["stt_delay"] == 0


def test_set_stamp_records_monotonic_and_utc():
    t = metrics_mod.TurnTimer("s", 12, "voice")
    ts = metrics_mod.time.monotonic()
    t.set_stamp("last_audio_packet_sent", ts)
    assert t._monotonic["last_audio_packet_sent"] == ts
    assert "last_audio_packet_sent" in t._utc
    d = t.to_dict()
    assert "last_audio_packet_sent" in d["timestamps_server"]


def test_set_stamp_survives_into_computed_interval():
    # simulates the voice_agent flow: float captured before the turn existed,
    # injected via set_stamp once speech_final creates the timer.
    t = metrics_mod.TurnTimer("s", 13, "voice")
    captured = metrics_mod.time.monotonic() - 0.200  # 200 ms of finalization
    t.mark("endpoint_detected")
    t.set_stamp("last_audio_packet_sent", captured)
    t.mark("final_transcript")
    d = t.to_dict()
    stt = d["intervals_server_ms"]["stt_delay"]
    assert stt is not None and 150 <= stt <= 400


# ── Schema v2 fields (production-upgrade Task 1) ─────────────────────────────

def test_v2_defaults_when_unset():
    t = metrics_mod.TurnTimer("s", 20, "voice")
    d = t.to_dict()
    assert d["eot_decision"] is None
    assert d["eot_latency_ms"] is None
    assert d["backchannel_played"] is False
    assert d["barge_in"] is False


def test_v2_fields_settable_and_serialized():
    t = make_full_voice_timer()
    t.eot_decision = "incomplete"
    t.eot_latency_ms = 87
    t.backchannel_played = True
    t.barge_in = True
    d = t.to_dict()
    assert d["eot_decision"] == "incomplete"
    assert d["eot_latency_ms"] == 87
    assert d["backchannel_played"] is True
    assert d["barge_in"] is True


def test_v2_v1_shaped_timer_getattr_defaults():
    # a timer created before the pipeline set v2 attrs still serializes
    t = metrics_mod.TurnTimer("s", 21, "voice")
    del t.eot_decision  # simulate v1 shape
    del t.barge_in
    d = t.to_dict()
    assert d["eot_decision"] is None
    assert d["barge_in"] is False


def test_v2_finish_turn_sets_timer_flags_in_record(tmp_path):
    sm = metrics_mod.SessionMetrics()
    t = sm.start_turn("voice")
    t._monotonic = {
        "endpoint_detected": 0.0,
        "final_transcript": 0.1,
        "llm_request_sent": 0.15,
        "llm_first_token": 0.3,
        "llm_last_token": 0.5,
        "first_tts_chunk": 0.7,
        "last_tts_chunk": 0.9,
    }
    t.eot_decision = "complete"
    t.eot_latency_ms = 42
    t.backchannel_played = True
    sm.finish_turn(t, "hey", "hello!", "completed")
    records = read_jsonl(tmp_path)
    rec = records[0]
    assert rec["eot_decision"] == "complete"
    assert rec["eot_latency_ms"] == 42
    assert rec["backchannel_played"] is True
    assert rec["barge_in"] is False


def test_v2_counters_increment_on_finish_turn(tmp_path):
    sm = metrics_mod.SessionMetrics()
    # turn 1: completed with backchannel
    t1 = sm.start_turn("voice")
    t1._monotonic = {"endpoint_detected": 0.0, "first_tts_chunk": 0.5}
    t1.backchannel_played = True
    sm.finish_turn(t1, "a", "b", "completed")
    # turn 2: interrupted via barge-in
    t2 = sm.start_turn("voice")
    t2.barge_in = True
    sm.finish_turn(t2, "c", "", "interrupted")
    # turn 3: plain completed
    t3 = sm.start_turn("voice")
    t3._monotonic = {"endpoint_detected": 0.0, "first_tts_chunk": 0.4}
    sm.finish_turn(t3, "d", "e", "completed")

    assert sm.backchannel_count == 1
    assert sm.barge_in_count == 1

    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert summary["backchannel_count"] == 1
    assert summary["barge_in_count"] == 1
    assert summary["turn_count_completed"] == 2
    assert summary["turn_count_total"] == 3


def test_v2_summary_counters_default_zero(tmp_path):
    sm = metrics_mod.SessionMetrics()
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    assert summary["backchannel_count"] == 0
    assert summary["barge_in_count"] == 0
    assert summary["schema_version"] == 2


def test_v2_config_keys_flow_through(tmp_path):
    sm = metrics_mod.SessionMetrics(
        config={
            "endpointing_ms": 500,
            "EOT_ENABLED": True,
            "BACKCHANNEL_ENABLED": False,
        }
    )
    t = sm.start_turn("voice")
    sm.finish_turn(t, "x", "y", "completed")
    asyncio.run(sm.write_summary())
    summary = read_summary(tmp_path)
    cfg = summary["config"]
    assert cfg["EOT_ENABLED"] is True
    assert cfg["BACKCHANNEL_ENABLED"] is False
    assert cfg["endpointing_ms"] == 500


def test_v2_merge_tolerates_v1_shaped_record():
    # a v1 record missing the client-metrics keys must not break a merge
    sm = metrics_mod.SessionMetrics()
    sm._completed.append({
        "schema_version": 1,
        "session_id": sm.session_id,
        "turn_id": 1,
        "trigger": "voice",
        "intervals_server_ms": {},
    })
    sm.merge_client_metrics(1, {"user_final": 1.0}, {"perceived": 5})
    merged = sm._completed[0]
    assert merged["timestamps_client"] == {"user_final": 1.0}
    assert merged["intervals_client_ms"] == {"perceived": 5}

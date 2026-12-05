"""Unit tests for turn_control.py (production-upgrade FR-3 / FR-4).

All Groq and Aura-2 websocket interactions are faked; no network.

Validates: Requirements 3.1, 3.4, 3.5, 4.1, 4.2 (production-upgrade)
"""

import asyncio
import asyncio
import io
import json
import wave
from types import SimpleNamespace

import pytest

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.audio import turn_control


# ── fakes ───────────────────────────────────────────────────────────────────


class FakeGroq:
    """Stands in for the Groq SDK client; records calls."""

    def __init__(self, content="complete", exc=None):
        self.calls = []
        self._content = content
        self._exc = exc

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc:
            raise self._exc
        msg = SimpleNamespace(content=self._content)
        choice = SimpleNamespace(message=msg)
        return SimpleNamespace(choices=[choice])


class FakeGroqClient:
    def __init__(self, inner):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=inner.create))


class FakeTTSWebSocket:
    """Yields PCM bytes frames then a Flushed control message."""

    def __init__(self, pcm_frames, error=None):
        self._frames = list(pcm_frames)
        self.sent = []
        self._error = error
        self.closed = False

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        if self._error is not None and not self._frames:
            # only raise after audio, simulating a mid-stream failure
            raise self._error
        if not self._frames:
            return json.dumps({"type": "Flushed"})
        frame = self._frames.pop(0)
        if isinstance(frame, Exception):
            raise frame
        return frame

    async def close(self):
        self.closed = True


def _make_fake_connect(ws_factory):
    async def fake_connect(url, extra_headers=None, **kwargs):
        return ws_factory()
    return fake_connect


@pytest.fixture(autouse=True)
def _reset_module_state(monkeypatch):
    turn_control._CUE_CACHE.clear()
    turn_control._PREWARMED.clear()
    turn_control._eot_error_logged = False
    turn_control._bc_error_logged = False
    monkeypatch.delenv("EOT_ENABLED", raising=False)
    monkeypatch.delenv("BACKCHANNEL_ENABLED", raising=False)
    monkeypatch.delenv("BACKCHANNEL_MIN_GAP_MS", raising=False)
    monkeypatch.delenv("BACKCHANNEL_MIN_SILENCE_MS", raising=False)
    yield


# ── FR-3: classify_end_of_turn ─────────────────────────────────────────────


def run(coro):
    return asyncio.run(coro)


def test_parse_eot_decision_strict():
    assert turn_control._parse_eot_decision("complete") == "complete"
    assert turn_control._parse_eot_decision("  Complete. ") == "complete"
    assert turn_control._parse_eot_decision("INCOMPLETE,") == "incomplete"
    assert turn_control._parse_eot_decision(" incomplete! ") == "incomplete"
    assert turn_control._parse_eot_decision("") is None
    assert turn_control._parse_eot_decision("banana") is None
    assert turn_control._parse_eot_decision("the utterance is complete") is None


def test_classify_complete(monkeypatch):
    monkeypatch.setenv("EOT_ENABLED", "true")
    groq = FakeGroq("Complete.")
    decision, latency = run(
        turn_control.classify_end_of_turn(
            "What's the weather?", [], FakeGroqClient(groq)
        )
    )
    assert decision == "complete"
    assert latency >= 0
    assert len(groq.calls) == 1
    call = groq.calls[0]
    assert call["max_tokens"] == 5
    assert call["temperature"] == 0
    assert call["model"] == "qwen/qwen3.8-27b"
    # system prompt + context of the last agent reply
    assert call["messages"][0]["role"] == "system"
    assert "COMPLETE" in call["messages"][0]["content"]


def test_classify_incomplete_uses_last_agent_reply(monkeypatch):
    monkeypatch.setenv("EOT_ENABLED", "true")
    groq = FakeGroq("incomplete")
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
    ]
    decision, _ = run(
        turn_control.classify_end_of_turn(
            "so I was thinking about", history, FakeGroqClient(groq)
        )
    )
    assert decision == "incomplete"
    user_msg = groq.calls[0]["messages"][1]["content"]
    assert "Hello! How can I help?" in user_msg
    assert "so I was thinking about" in user_msg


def test_classify_garbage_reply_means_complete(monkeypatch):
    monkeypatch.setenv("EOT_ENABLED", "true")
    groq = FakeGroq("I think it might be complete maybe")
    decision, _ = run(
        turn_control.classify_end_of_turn("hello", [], FakeGroqClient(groq))
    )
    assert decision == "complete"


def test_classify_disabled_skips_groq(monkeypatch):
    monkeypatch.setenv("EOT_ENABLED", "false")
    groq = FakeGroq("incomplete")  # would say incomplete if called
    decision, latency = run(
        turn_control.classify_end_of_turn(
            "so anyway I was saying", [], FakeGroqClient(groq)
        )
    )
    assert decision == "complete"
    assert latency == 0
    assert groq.calls == []


def test_classify_exception_means_complete(monkeypatch):
    monkeypatch.setenv("EOT_ENABLED", "true")
    groq = FakeGroq(exc=RuntimeError("groq down"))
    decision, latency = run(
        turn_control.classify_end_of_turn("hi", [], FakeGroqClient(groq))
    )
    assert decision == "complete"
    assert latency == 0


# ── FR-4: BackchannelEngine ────────────────────────────────────────────────


def make_engine(**kwargs):
    return turn_control.BackchannelEngine(
        "dg-test-key",
        min_gap_ms=kwargs.pop("min_gap_ms", 8000),
        min_silence_ms=kwargs.pop("min_silence_ms", 800),
        **kwargs,
    )


def test_gating_truth_table():
    eng = make_engine()
    eng.enabled = True
    # prime the shared cache so "cues cached" holds
    turn_control._CUE_CACHE[eng._cache_key()] = [b"wav1", b"wav2", b"wav3"]
    now = 1000.0

    # incomplete + silence ok + never cued => True
    assert eng.should_cue(True, 900, now=now) is True
    # complete => False even with silence
    assert eng.should_cue(False, 900, now=now) is False
    # incomplete but silence below min => False
    assert eng.should_cue(True, 799, now=now) is False
    assert eng.should_cue(True, 800, now=now) is True

    # gap: last cue 7999ms ago => False; 8000ms ago => True
    eng._last_cue_monotonic = now - (7999 / 1000.0)
    assert eng.should_cue(True, 900, now=now) is False
    eng._last_cue_monotonic = now - (8000 / 1000.0)
    assert eng.should_cue(True, 900, now=now) is True

    # no cues cached => False
    turn_control._CUE_CACHE.clear()
    assert eng.should_cue(True, 900, now=now) is False
    turn_control._CUE_CACHE[eng._cache_key()] = [b"wav1"]


def test_gating_disabled_engine():
    eng = make_engine()
    eng.enabled = False
    turn_control._CUE_CACHE[eng._cache_key()] = [b"wav1"]
    assert eng.should_cue(True, 10_000, now=1000.0) is False
    assert eng.next_cue() is not None  # cue delivery itself still returns cached bytes


def test_gating_env_disabled(monkeypatch):
    monkeypatch.setenv("BACKCHANNEL_ENABLED", "false")
    eng = turn_control.BackchannelEngine("dg-test-key")
    assert eng.enabled is False
    assert eng.should_cue(True, 10_000, now=1000.0) is False


def test_env_overrides_gap_and_silence(monkeypatch):
    monkeypatch.setenv("BACKCHANNEL_MIN_GAP_MS", "1234")
    monkeypatch.setenv("BACKCHANNEL_MIN_SILENCE_MS", "56")
    eng = turn_control.BackchannelEngine("dg-test-key")
    assert eng.min_gap_ms == 1234
    assert eng.min_silence_ms == 56


def test_next_cue_rotates():
    eng = make_engine()
    turn_control._CUE_CACHE[eng._cache_key()] = [b"wav-a", b"wav-b", b"wav-c"]
    got = [eng.next_cue() for _ in range(5)]
    assert got == [b"wav-a", b"wav-b", b"wav-c", b"wav-a", b"wav-b"]


def test_next_cue_none_when_empty():
    eng = make_engine()
    assert eng.next_cue() is None


def test_record_updates_gap(monkeypatch):
    eng = make_engine()
    turn_control._CUE_CACHE[eng._cache_key()] = [b"wav1"]

    clock = {"t": 5000.0}
    monkeypatch.setattr(turn_control.time, "monotonic", lambda: clock["t"])

    eng.record()
    clock["t"] = 5000.0 + 12.0  # 12 s later
    assert eng.should_cue(True, 900) is True

    eng.record()
    clock["t"] = eng._last_cue_monotonic + 4.0  # only 4 s after the last cue
    assert eng.should_cue(True, 900) is False


def _wav_bytes_ok(wav: bytes, sample_rate: int) -> bool:
    with wave.open(io.BytesIO(wav)) as w:
        return (
            w.getnchannels() == 1
            and w.getsampwidth() == 2
            and w.getframerate() == sample_rate
        )


def test_prewarm_caches_wavs(monkeypatch):
    made = {"count": 0}

    def ws_factory():
        made["count"] += 1
        return FakeTTSWebSocket([b"\x01\x02" * 100, b"\x03\x04" * 50])

    monkeypatch.setattr(
        turn_control.websockets, "connect", _make_fake_connect(ws_factory)
    )
    eng = make_engine()
    run(eng.prewarm())

    key = eng._cache_key()
    assert key in turn_control._CUE_CACHE
    wavs = turn_control._CUE_CACHE[key]
    assert len(wavs) == len(turn_control.BACKCHANNEL_CUES)
    for wav in wavs:
        assert _wav_bytes_ok(wav, 24000)
    assert made["count"] == len(turn_control.BACKCHANNEL_CUES)

    # second prewarm on a fresh engine reuses the process-level cache
    made["count"] = 0
    eng2 = make_engine()
    run(eng2.prewarm())
    assert made["count"] == 0
    assert eng2.next_cue() is not None


def test_prewarm_sends_speak_then_flush(monkeypatch):
    sent_all = []

    def ws_factory():
        ws = FakeTTSWebSocket([b"\x00\x01"])
        sent_all.append(ws)
        return ws

    monkeypatch.setattr(
        turn_control.websockets, "connect", _make_fake_connect(ws_factory)
    )
    eng = make_engine()
    run(eng.prewarm())
    assert len(sent_all) == len(turn_control.BACKCHANNEL_CUES)
    for ws in sent_all:
        sends = [json.loads(s) for s in ws.sent]
        types_ = [s["type"] for s in sends]
        assert types_ == ["Speak", "Flush"]
        assert sends[0]["text"] in turn_control.BACKCHANNEL_CUES


def test_prewarm_failure_disables(monkeypatch):
    def ws_factory():
        return FakeTTSWebSocket([], error=RuntimeError("deepgram 503"))

    monkeypatch.setattr(
        turn_control.websockets, "connect", _make_fake_connect(ws_factory)
    )
    eng = make_engine()
    run(eng.prewarm())
    assert eng.enabled is False
    assert eng._cache_key() not in turn_control._CUE_CACHE
    assert eng.next_cue() is None
    assert eng.should_cue(True, 10_000, now=1000.0) is False


def test_wav_wrap_helpers():
    pcm = b"\x00\x00" * 10
    wav = turn_control.wrap_pcm_as_wav(pcm, 24000)
    assert wav[:4] == b"RIFF"
    assert len(wav) == 44 + len(pcm)
    assert _wav_bytes_ok(wav, 24000)

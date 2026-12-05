"""Integration tests for the voice agent server.

Connects to the live server (started in a subprocess if not running)
using real API keys.  Tests three turn-control behaviours:

  a) Normal turn   – sends synthesized speech, waits for agent_done.
  b) Barge-in turn – starts a question, waits for agent_start, then
                     sends an interrupt; expects turn_aborted.
  c) Incomplete+grace turn – sends a short fragment + silence, waits
                     for an agent response within EOT_GRACE_MS+1 s.

Each sub-test opens its own WebSocket connection and reads the LATEST
JSONL in logs/ to validate the persisted record.

Run:
    .venv\\Scripts\\python.exe -m pytest tests/test_integration.py \\
        -v -s --timeout=60
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import pytest
import websockets
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment & constants
# ---------------------------------------------------------------------------
load_dotenv()
DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "")
SERVER_HOST = "localhost"
SERVER_PORT = 7860
SERVER_URL  = f"ws://{SERVER_HOST}:{SERVER_PORT}/ws/voice"
LOGS_DIR    = Path(__file__).parent.parent / "logs"

# TTS synthesis uses Aura-2 for the "real mic PCM" simulation
DG_SPEAK_URL = "wss://api.deepgram.com/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=16000"

SAMPLE_RATE   = 16000           # 16 kHz PCM as expected by the server
SILENCE_BYTES = b"\x00\x00" * SAMPLE_RATE  # 1 s of silence (16-bit mono)
CHUNK_BYTES   = 3200            # 100 ms chunks (matches browser's 4096-sample chunks downsampled)

EOT_GRACE_MS  = int(os.environ.get("EOT_GRACE_MS", "4000"))
NORMAL_TIMEOUT  = 30   # seconds to wait for agent_done on a normal turn
BARGE_TIMEOUT   = 15   # seconds to wait for turn_aborted after interrupt
GRACE_TIMEOUT   = EOT_GRACE_MS / 1000 + 6  # grace window + 6 s buffer

_server_proc: Optional[subprocess.Popen] = None


# ---------------------------------------------------------------------------
# Server lifecycle helpers
# ---------------------------------------------------------------------------

def _port_listening(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            s.connect((host, port))
            return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            return False


def _wait_for_server(host: str, port: int, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _port_listening(host, port):
            return True
        time.sleep(0.3)
    return False


def _start_server() -> Optional[subprocess.Popen]:
    """Start voice_agent.py in a subprocess; return the Popen object."""
    root = Path(__file__).parent.parent
    python = root / ".venv" / "Scripts" / "python.exe"
    # Use DEVNULL / separate log file to avoid pipe-blocking on startup.
    log_out = open(root / "server.out.log", "a", encoding="utf-8")
    log_err = open(root / "server.err.log", "a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(python), str(root / "voice_agent.py")],
        cwd=str(root),
        stdout=log_out,
        stderr=log_err,
    )
    if not _wait_for_server(SERVER_HOST, SERVER_PORT, timeout=30):
        proc.terminate()
        raise RuntimeError("Server did not start in time")
    print(f"\n[integration] Started server (pid={proc.pid})", flush=True)
    return proc


# ---------------------------------------------------------------------------
# Session-scoped fixture: start server if needed; stop at end
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def server():
    global _server_proc
    already_running = _port_listening(SERVER_HOST, SERVER_PORT)
    if not already_running:
        _server_proc = _start_server()
    else:
        print(f"\n[integration] Reusing running server on port {SERVER_PORT}", flush=True)
    yield
    if _server_proc is not None:
        _server_proc.terminate()
        try:
            _server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _server_proc.kill()
        _server_proc = None
        print("[integration] Server stopped", flush=True)


# ---------------------------------------------------------------------------
# Audio synthesis helpers
# ---------------------------------------------------------------------------

async def _synthesize_to_pcm(text: str) -> bytes:
    """Call Deepgram Aura-2 TTS and return raw 16 kHz linear16 PCM.

    The server expects 16 kHz PCM from the browser mic.  Aura-2 natively
    supports `sample_rate=16000`, so no resampling is needed.
    """
    headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    async with websockets.connect(DG_SPEAK_URL, extra_headers=headers) as ws:
        await ws.send(json.dumps({"type": "Speak", "text": text}))
        await ws.send(json.dumps({"type": "Flush"}))
        pcm = bytearray()
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=15.0)
            if isinstance(msg, bytes):
                pcm.extend(msg)
            else:
                ctrl = json.loads(msg)
                if ctrl.get("type") == "Flushed":
                    break
                if ctrl.get("type") in ("Error", "Close", "Closed"):
                    raise RuntimeError(f"TTS error: {ctrl}")
    return bytes(pcm)


def _pcm_chunks(pcm: bytes, chunk_size: int = CHUNK_BYTES):
    """Yield fixed-size chunks of PCM bytes."""
    for i in range(0, len(pcm), chunk_size):
        yield pcm[i : i + chunk_size]


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------

def _latest_jsonl_records() -> list[dict]:
    """Read all JSON lines from the most recently modified JSONL in logs/."""
    files = sorted(LOGS_DIR.glob("*.jsonl"), key=lambda f: f.stat().st_mtime)
    if not files:
        return []
    lines = files[-1].read_text(encoding="utf-8").strip().splitlines()
    records = []
    for line in lines:
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def _last_primary_record(records: list[dict]) -> Optional[dict]:
    """Return the most recent primary (non-update) turn record."""
    for rec in reversed(records):
        if rec.get("type") != "update" and "turn_id" in rec and "trigger" in rec:
            return rec
    return None


# ---------------------------------------------------------------------------
# Sub-test a: Normal turn
# ---------------------------------------------------------------------------

@pytest.mark.timeout(45)
def test_normal_turn(server):
    """
    Connect, stream synthesized speech for "What is the capital of France?",
    append 1 s silence, wait for agent_done.
    Assert: agent_start, agent_tokens, audio chunks, agent_done received.
    Assert JSONL has a completed turn with non-null e2e_ms.
    """
    asyncio.run(_async_normal_turn())


async def _async_normal_turn():
    print("\n[test_normal_turn] synthesizing speech...", flush=True)
    pcm = await _synthesize_to_pcm("What is the capital of France?")
    print(f"[test_normal_turn] PCM synthesized: {len(pcm)} bytes", flush=True)

    received: dict[str, list] = {
        "agent_start": [],
        "agent_token": [],
        "audio": [],
        "agent_done": [],
        "other": [],
    }

    async with websockets.connect(SERVER_URL) as ws:
        # Stream PCM chunks (100 ms each) with 20 ms inter-chunk delay
        for chunk in _pcm_chunks(pcm):
            await ws.send(chunk)
            await asyncio.sleep(0.02)

        # Append 1 s of silence to trigger endpointing
        for chunk in _pcm_chunks(SILENCE_BYTES):
            await ws.send(chunk)
            await asyncio.sleep(0.02)

        print("[test_normal_turn] Audio streamed; waiting for agent_done...", flush=True)

        deadline = time.monotonic() + NORMAL_TIMEOUT
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(remaining, 2.0))
            except asyncio.TimeoutError:
                if received["agent_done"]:
                    break
                continue

            try:
                msg = json.loads(raw)
            except Exception:
                continue

            msg_type = msg.get("type", "")
            if msg_type in received:
                received[msg_type].append(msg)
            else:
                received["other"].append(msg)
            print(f"[test_normal_turn] <- {msg_type}", flush=True)

            if msg_type == "agent_done":
                break

    print(f"[test_normal_turn] Summary: {', '.join(f'{k}={len(v)}' for k,v in received.items())}", flush=True)

    # Give the server a moment to flush JSONL
    await asyncio.sleep(1.0)

    # Assertions
    assert received["agent_start"], "Expected at least one agent_start message"
    assert received["agent_token"], "Expected at least one agent_token (LLM streaming)"
    assert received["audio"],       "Expected at least one audio chunk"
    assert received["agent_done"], "Expected agent_done to signal turn completion"

    # JSONL check
    records = _latest_jsonl_records()
    rec = _last_primary_record(records)
    assert rec is not None, "No primary turn record found in JSONL"
    assert rec.get("status") == "completed", f"Expected completed, got {rec.get('status')}"
    e2e = rec.get("intervals_server_ms", {}).get("end_to_end")
    assert e2e is not None, "Expected non-null end_to_end interval in JSONL"
    print(f"[test_normal_turn] PASS — e2e={e2e}ms", flush=True)


# ---------------------------------------------------------------------------
# Sub-test b: Barge-in turn
# ---------------------------------------------------------------------------

@pytest.mark.timeout(30)
def test_barge_in_turn(server):
    """
    Stream a long question, wait for agent_start, immediately send interrupt.
    Assert: turn_aborted received.
    Assert JSONL has an interrupted turn with barge_in=True.
    """
    asyncio.run(_async_barge_in_turn())


async def _async_barge_in_turn():
    LONG_QUESTION = (
        "Can you tell me everything about the history of the Roman Empire?"
    )
    print("\n[test_barge_in] synthesizing long question...", flush=True)
    pcm = await _synthesize_to_pcm(LONG_QUESTION)
    print(f"[test_barge_in] PCM bytes: {len(pcm)}", flush=True)

    received_agent_start = False
    received_turn_aborted = False
    turn_aborted_msg = None

    async with websockets.connect(SERVER_URL) as ws:
        # Stream about 1 s of audio to trigger interim transcripts
        chunks = list(_pcm_chunks(pcm))
        # Send enough for endpointing – at least 2 s worth
        for chunk in chunks:
            await ws.send(chunk)
            await asyncio.sleep(0.02)

        # Append silence to trigger speech_final
        for chunk in _pcm_chunks(SILENCE_BYTES):
            await ws.send(chunk)
            await asyncio.sleep(0.02)

        print("[test_barge_in] Audio + silence streamed; waiting for agent_start...", flush=True)

        deadline = time.monotonic() + BARGE_TIMEOUT
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(remaining, 2.0))
            except asyncio.TimeoutError:
                break

            try:
                msg = json.loads(raw)
            except Exception:
                continue

            msg_type = msg.get("type", "")
            print(f"[test_barge_in] <- {msg_type}", flush=True)

            if msg_type == "agent_start":
                received_agent_start = True
                # Immediately send interrupt
                print("[test_barge_in] Got agent_start — sending interrupt", flush=True)
                await ws.send(json.dumps({"type": "interrupt"}))

            if msg_type == "turn_aborted":
                received_turn_aborted = True
                turn_aborted_msg = msg
                break

    # Give server time to flush JSONL
    await asyncio.sleep(1.0)

    print(f"[test_barge_in] agent_start={received_agent_start}, turn_aborted={received_turn_aborted}", flush=True)

    assert received_agent_start, (
        "Expected agent_start before interrupt — the server may not have processed "
        "the speech in time. Try increasing BARGE_TIMEOUT."
    )
    assert received_turn_aborted, (
        "Expected turn_aborted after sending interrupt message"
    )
    assert turn_aborted_msg.get("reason") == "barge_in", (
        f"Expected reason=barge_in, got {turn_aborted_msg.get('reason')!r}"
    )

    # JSONL check
    records = _latest_jsonl_records()
    rec = _last_primary_record(records)
    assert rec is not None, "No primary turn record found in JSONL"
    assert rec.get("status") == "interrupted", (
        f"Expected interrupted, got {rec.get('status')}"
    )
    assert rec.get("barge_in") is True, (
        f"Expected barge_in=True in JSONL record, got {rec.get('barge_in')!r}"
    )
    print("[test_barge_in] PASS", flush=True)


# ---------------------------------------------------------------------------
# Sub-test c: Incomplete + grace turn
# ---------------------------------------------------------------------------

@pytest.mark.timeout(60)
def test_incomplete_grace_turn(server):
    """
    Send a short utterance ("So the thing is...") + 1 s silence.
    This may be classified incomplete (EOT).  Wait up to
    EOT_GRACE_MS + 6 s for any agent response.
    Assert: an agent response (agent_start or agent_done or agent_token) arrived,
    or the EoT classified it as complete.
    Assert JSONL has a turn with eot_decision set.
    """
    asyncio.run(_async_incomplete_grace_turn())


async def _async_incomplete_grace_turn():
    FRAGMENT = "So the thing is..."
    print("\n[test_grace] synthesizing fragment...", flush=True)
    pcm = await _synthesize_to_pcm(FRAGMENT)
    print(f"[test_grace] PCM bytes: {len(pcm)}", flush=True)

    received: dict[str, list] = {
        "agent_start": [],
        "agent_token": [],
        "audio": [],
        "agent_done": [],
        "turn_aborted": [],
        "other": [],
    }

    # Build silence buffer for EOT_GRACE_MS + 2 s to keep the connection alive
    # during the full grace window so the grace timer can dispatch the held turn.
    grace_silence_secs = EOT_GRACE_MS / 1000 + 2
    grace_silence_bytes = b"\x00\x00" * int(SAMPLE_RATE * grace_silence_secs)

    async with websockets.connect(SERVER_URL) as ws:

        async def _send_audio():
            """Send fragment + initial silence + extended grace silence."""
            # Send the fragment
            for chunk in _pcm_chunks(pcm):
                await ws.send(chunk)
                await asyncio.sleep(0.02)
            # 1 s initial silence (triggers speech_final / endpointing)
            for chunk in _pcm_chunks(SILENCE_BYTES):
                await ws.send(chunk)
                await asyncio.sleep(0.02)
            # Keep streaming silence so the connection stays open during grace window
            for chunk in _pcm_chunks(grace_silence_bytes):
                await ws.send(chunk)
                await asyncio.sleep(0.02)

        # Run audio streaming and message receiving concurrently
        send_task = asyncio.create_task(_send_audio())

        print(f"[test_grace] Fragment + silence streaming; waiting {GRACE_TIMEOUT:.1f}s for response...", flush=True)

        deadline = time.monotonic() + GRACE_TIMEOUT
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(remaining, 2.0))
            except asyncio.TimeoutError:
                if received["agent_done"] or received["agent_start"]:
                    break
                continue

            try:
                msg = json.loads(raw)
            except Exception:
                continue

            msg_type = msg.get("type", "")
            if msg_type in received:
                received[msg_type].append(msg)
            else:
                received["other"].append(msg)
            print(f"[test_grace] <- {msg_type}", flush=True)

            if msg_type == "agent_done":
                break

        # Clean up the send task
        if not send_task.done():
            send_task.cancel()
            try:
                await send_task
            except asyncio.CancelledError:
                pass

    print(f"[test_grace] Summary: {', '.join(f'{k}={len(v)}' for k,v in received.items())}", flush=True)

    # Give server time to flush JSONL
    await asyncio.sleep(1.5)

    # Assert that an agent response eventually arrived
    got_response = received["agent_start"] or received["agent_done"] or received["agent_token"]
    assert got_response, (
        "Expected the agent to eventually respond (agent_start/agent_token/agent_done) "
        "either directly (complete classification) or after the grace window "
        f"(EOT_GRACE_MS={EOT_GRACE_MS}ms). "
        f"Messages received: {list(received.keys())}"
    )

    # JSONL check: a turn with eot_decision set
    records = _latest_jsonl_records()
    rec = _last_primary_record(records)
    assert rec is not None, "No primary turn record found in JSONL"
    eot_decision = rec.get("eot_decision")
    assert eot_decision is not None, (
        f"Expected eot_decision to be set in JSONL record, got None. Record: {rec}"
    )
    print(f"[test_grace] PASS — eot_decision={eot_decision!r}", flush=True)

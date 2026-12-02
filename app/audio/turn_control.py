"""Turn-control differentiators for the voice agent (production-upgrade).

FR-3: semantic end-of-turn classifier (fast Groq call).
FR-4: backchannel engine (prewarmed Aura-2 WAV cues).

Kept decoupled from voice_agent.py: small WAV-wrap helpers are copied
here rather than imported (see design.md Components / task brief).
Stdlib + websockets only. All public paths are exception-safe: a
classifier failure is treated as "complete" (never block conversation)
and a synthesis failure disables backchannel for the process.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import time
from typing import Optional

import websockets

# ── env knobs (FR-6.2) ──────────────────────────────────────────────────────


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


EOT_DEFAULT_ENABLED = True
BACKCHANNEL_MIN_GAP_MS_DEFAULT = 8000
BACKCHANNEL_MIN_SILENCE_MS_DEFAULT = 800

BACKCHANNEL_CUES = ("Mm-hm.", "Right.", "Yeah.")
DG_SPEAK_BASE = "wss://api.deepgram.com/v1/speak"

_eot_error_logged = False
_bc_error_logged = False


def _log_once(bucket: str, where: str, exc: BaseException) -> None:
    """Log an exception to stderr once per failure bucket."""
    global _eot_error_logged, _bc_error_logged
    key = "_eot_error_logged" if bucket == "eot" else "_bc_error_logged"
    seen = globals()[key]
    if not seen:
        sys.stderr.write(f"[turn_control] {where}: {exc!r}\n")
        sys.stderr.flush()
        globals()[key] = True


# ── WAV wrap (copied from voice_agent.py to keep modules decoupled) ─────────


def _wav_header(pcm_len: int, sample_rate: int) -> bytes:
    """Minimal RIFF/WAV header (PCM16, mono) for raw PCM of pcm_len bytes."""
    byte_rate = sample_rate * 2  # 16-bit mono
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + pcm_len, b"WAVE",
        b"fmt ", 16, 1, 1, sample_rate, byte_rate, 2, 16,
        b"data", pcm_len,
    )


def wrap_pcm_as_wav(pcm: bytes, sample_rate: int) -> bytes:
    return _wav_header(len(pcm), sample_rate) + pcm


# ── FR-3: semantic end-of-turn classifier ────────────────────────────────────

EOT_SYSTEM_PROMPT = (
    "You judge whether a spoken utterance is complete or incomplete. "
    "COMPLETE means the user finished a full question or statement, ready to be "
    "answered. INCOMPLETE means the user is trailing off, hesitating, or "
    "clearly has more to say. The assistant's last reply is given for context. "
    "Reply with exactly one word: complete or incomplete."
)


def _parse_eot_decision(raw: str) -> Optional[str]:
    """Strict parse: strip/lowercase, strip trailing punctuation.

    Returns "complete" or "incomplete", or None when unparsable.
    """
    if not raw:
        return None
    token = raw.strip().lower().rstrip(".,!?;: \n\t")
    if token == "complete":
        return "complete"
    if token == "incomplete":
        return "incomplete"
    return None


def eot_enabled() -> bool:
    return _env_flag("EOT_ENABLED", EOT_DEFAULT_ENABLED)


async def classify_end_of_turn(
    text: str,
    history: list,
    groq_client,
    model: str = "qwen/qwen3.8-27b",
) -> tuple[str, int]:
    """Classify the user's utterance as complete / incomplete.

    Returns (decision, latency_ms). Never raises: any failure or an
    unparsable answer yields ("complete", 0) so the conversation is
    never blocked (Req 3.1, Error handling). EOT_ENABLED=false bypasses
    the LLM entirely (Req 3.5).
    """
    if not eot_enabled():
        return ("complete", 0)
    start = time.monotonic()
    try:
        last_agent_reply = ""
        for msg in reversed(history or []):
            if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content"):
                last_agent_reply = msg["content"]
                break
        messages = [
            {"role": "system", "content": EOT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Assistant's last reply: {last_agent_reply or '(none)'}\n"
                    f"User's spoken utterance: {text}"
                ),
            },
        ]
        completion = await asyncio.to_thread(
            groq_client.chat.completions.create,
            model=model,
            messages=messages,
            max_tokens=5,
            temperature=0,
        )
        raw = completion.choices[0].message.content or ""
        latency_ms = int(round((time.monotonic() - start) * 1000.0))
        decision = _parse_eot_decision(raw)
        if decision is None:
            sys.stderr.write(
                f"[turn_control] unparsable EoT reply {raw!r}; treating as complete\n"
            )
            sys.stderr.flush()
            return ("complete", latency_ms)
        return (decision, latency_ms)
    except Exception as exc:  # noqa: BLE001 - never block the conversation
        _log_once("eot", "classify_end_of_turn", exc)
        return ("complete", 0)


# ── FR-4: backchannel engine ────────────────────────────────────────────────

# Module-level shared cache: prewarm once per process, keyed by
# (voice, sample_rate) -> list of WAV bytes (one per cue, in order).
_CUE_CACHE: dict[tuple[str, int], list[bytes]] = {}

# Voices (keys) already prewarmed in this process.
_PREWARMED: set[tuple[str, int]] = set()


async def _synthesize_cue(
    deepgram_api_key: str,
    cue: str,
    voice: str,
    sample_rate: int,
    recv_timeout: float = 15.0,
) -> bytes:
    """Synthesize one cue over the Aura-2 speak websocket, return raw PCM.

    Protocol: connect, send {"type":"Speak","text":cue} then
    {"type":"Flush"}, collect binary PCM frames until the Flushed
    control message (see voice_agent.py's _speak_sentence_deepgram).
    """
    url = (
        f"{DG_SPEAK_BASE}?model={voice}"
        f"&encoding=linear16&sample_rate={sample_rate}"
    )
    ws = await websockets.connect(
        url,
        extra_headers={"Authorization": f"Token {deepgram_api_key}"},
    )
    try:
        await ws.send(json.dumps({"type": "Speak", "text": cue}))
        await ws.send(json.dumps({"type": "Flush"}))
        pcm = bytearray()
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
            if isinstance(msg, bytes):
                pcm.extend(msg)
            else:
                ctrl = json.loads(msg)
                ctrl_type = ctrl.get("type")
                if ctrl_type == "Flushed":
                    break
                if ctrl_type in ("Error", "Close", "Closed"):
                    raise RuntimeError(f"Deepgram TTS control message: {ctrl}")
        if not pcm:
            raise RuntimeError(f"no PCM received for cue {cue!r}")
        return bytes(pcm)
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001 - best-effort close
            pass


class BackchannelEngine:
    """Pre-warmed backchannel cues with silence/gap gating (FR-4)."""

    def __init__(
        self,
        deepgram_api_key: str,
        voice: str = "aura-2-thalia-en",
        sample_rate: int = 24000,
        min_gap_ms: int | None = None,
        min_silence_ms: int | None = None,
    ):
        self.deepgram_api_key = deepgram_api_key
        self.voice = voice
        self.sample_rate = int(sample_rate)
        self.enabled = _env_flag("BACKCHANNEL_ENABLED", True)
        self.min_gap_ms = (
            _env_int("BACKCHANNEL_MIN_GAP_MS", BACKCHANNEL_MIN_GAP_MS_DEFAULT)
            if min_gap_ms is None
            else int(min_gap_ms)
        )
        self.min_silence_ms = (
            _env_int("BACKCHANNEL_MIN_SILENCE_MS", BACKCHANNEL_MIN_SILENCE_MS_DEFAULT)
            if min_silence_ms is None
            else int(min_silence_ms)
        )
        self._cue_index = 0
        self._last_cue_monotonic: float | None = None  # None = never played
        self._prewarm_failed = False

    # -- prewarm (FR-4.1) ----------------------------------------------------

    @property
    def cues(self) -> list[bytes]:
        return _CUE_CACHE.get((self.voice, self.sample_rate), [])

    def _cache_key(self) -> tuple[str, int]:
        return (self.voice, self.sample_rate)

    async def prewarm(self) -> None:
        """Synthesize and cache all cues once per process.

        Failure disables this engine (logged), never raises (Error
        handling: backchannel synthesis failure => disable).
        """
        key = self._cache_key()
        if key in _PREWARMED:
            return
        if not self.enabled:
            return
        try:
            wavs = []
            for cue in BACKCHANNEL_CUES:
                pcm = await _synthesize_cue(
                    self.deepgram_api_key, cue, self.voice, self.sample_rate
                )
                wavs.append(wrap_pcm_as_wav(pcm, self.sample_rate))
            _CUE_CACHE[key] = wavs
            _PREWARMED.add(key)
        except Exception as exc:  # noqa: BLE001
            self._prewarm_failed = True
            self.enabled = False
            _log_once("bc", "prewarm", exc)

    # -- gating (FR-4.2) -----------------------------------------------------

    def should_cue(self, incomplete: bool, silence_ms: int, now: float | None = None) -> bool:
        """Gate: incomplete AND silence >= min_silence_ms AND last cue
        >= min_gap_ms ago AND enabled AND cues cached. Exception-safe.
        """
        try:
            if not (incomplete and self.enabled and self.cues):
                return False
            if silence_ms < self.min_silence_ms:
                return False
            if self._last_cue_monotonic is not None:
                current = time.monotonic() if now is None else now
                if (current - self._last_cue_monotonic) * 1000.0 < self.min_gap_ms:
                    return False
            return True
        except Exception as exc:  # noqa: BLE001
            _log_once("bc", "should_cue", exc)
            return False

    # -- cue delivery --------------------------------------------------------

    def next_cue(self) -> bytes | None:
        """Return the next cue's WAV bytes (rotating), or None."""
        try:
            cues = self.cues
            if not cues:
                return None
            wav = cues[self._cue_index % len(cues)]
            self._cue_index += 1
            return wav
        except Exception as exc:  # noqa: BLE001
            _log_once("bc", "next_cue", exc)
            return None

    def record(self) -> None:
        """Update the last-cue timestamp when a cue is actually played."""
        try:
            self._last_cue_monotonic = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            _log_once("bc", "record", exc)

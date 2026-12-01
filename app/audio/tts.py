"""WAV framing helpers and per-session streaming TTS orchestration."""

import asyncio
import base64
import json
import struct
from typing import Awaitable, Callable, Optional

import edge_tts
import websockets

from app.config import DEEPGRAM_API_KEY, TTS_PROVIDER, TTS_SAMPLE_RATE, TTS_VOICE, TTS_VOICE_DEEPGRAM


def wav_header(pcm_len: int, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    """Build a minimal 44-byte RIFF/WAVE PCM16 mono header for raw linear16 bytes."""
    byte_rate = sample_rate * 2
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + pcm_len, b"WAVE",
        b"fmt ", 16, 1, 1, sample_rate, byte_rate, 2, 16,
        b"data", pcm_len,
    )


def wrap_pcm_as_wav(pcm: bytes, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    """Prepend a RIFF/WAVE header to raw 16-bit mono PCM data."""
    return wav_header(len(pcm), sample_rate) + pcm


def mark_first_tts_chunk(timer) -> None:
    """Mark `first_tts_chunk` at most once per turn."""
    if timer is not None and not getattr(timer, "_tts_first_marked", False):
        try:
            timer.mark("first_tts_chunk")
            timer._tts_first_marked = True
        except Exception:
            pass


class TTSStreamer:
    """Manages Deepgram Aura-2 WebSocket streaming with automatic Edge-TTS fallback."""

    def __init__(
        self,
        send_json: Callable[[dict], Awaitable[None]],
        emit_stage: Callable[[str, str, str], Awaitable[None]],
    ) -> None:
        self._send_json = send_json
        self._emit_stage = emit_stage
        self._ws = None
        self._ws_lock = asyncio.Lock()
        self._fallback_logged = False
        self._dg_url = (
            f"wss://api.deepgram.com/v1/speak?model={TTS_VOICE_DEEPGRAM}"
            f"&encoding=linear16&sample_rate={TTS_SAMPLE_RATE}"
        )

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    async def _get_ws(self):
        async with self._ws_lock:
            if self._ws is None or self._ws.closed:
                self._ws = await websockets.connect(
                    self._dg_url,
                    extra_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
                    open_timeout=5.0,
                )
                print(f"🗣️ Connected to Deepgram TTS ({TTS_VOICE_DEEPGRAM})", flush=True)
            return self._ws

    async def drop(self) -> None:
        """Close and clear the cached Deepgram TTS socket."""
        try:
            if self._ws is not None and not self._ws.closed:
                await self._ws.close()
        except Exception:
            pass
        self._ws = None

    async def prewarm(self) -> None:
        """Pre-open the Aura-2 WebSocket in the background."""
        if TTS_PROVIDER != "deepgram" or not DEEPGRAM_API_KEY:
            return
        try:
            await self._get_ws()
        except Exception as e:
            print(f"[TTS] prewarm failed ({e!r}); will connect on first speak", flush=True)

    async def send_pcm_chunk(
        self,
        pcm: bytes,
        turn_id: Optional[int] = None,
        kind: str = "speech",
        timer=None,
    ) -> None:
        """Wrap raw PCM16 bytes as WAV and forward to the WebSocket client."""
        if timer is not None and kind == "speech":
            try:
                timer._tts_pcm_bytes = getattr(timer, "_tts_pcm_bytes", 0) + len(pcm)
            except Exception:
                pass
        wav = wrap_pcm_as_wav(pcm)
        await self._send_json({
            "type": "audio",
            "data": base64.b64encode(wav).decode("utf-8"),
            "turn_id": turn_id,
            "kind": kind,
        })

    async def _speak_deepgram_inner(self, ws_tts, sentence: str, timer=None) -> None:
        turn_id = getattr(timer, "turn_id", None)
        await ws_tts.send(json.dumps({"type": "Speak", "text": sentence}))
        await ws_tts.send(json.dumps({"type": "Flush"}))

        pcm_buf = bytearray()
        first_chunk_bytes = (TTS_SAMPLE_RATE * 2 * 15 // 100) & ~1
        chunk_bytes = (TTS_SAMPLE_RATE * 2 * 35 // 100) & ~1
        first_chunk_sent = False

        async def flush_buffer():
            nonlocal pcm_buf
            if pcm_buf:
                if len(pcm_buf) % 2 == 1:
                    pcm_buf.append(0)
                await self.send_pcm_chunk(bytes(pcm_buf), turn_id=turn_id, kind="speech", timer=timer)
                pcm_buf = bytearray()

        while True:
            msg = await asyncio.wait_for(ws_tts.recv(), timeout=15.0)
            if isinstance(msg, bytes):
                mark_first_tts_chunk(timer)
                pcm_buf.extend(msg)
                target_bytes = first_chunk_bytes if not first_chunk_sent else chunk_bytes
                while len(pcm_buf) >= target_bytes:
                    await self.send_pcm_chunk(
                        bytes(pcm_buf[:target_bytes]),
                        turn_id=turn_id,
                        kind="speech",
                        timer=timer,
                    )
                    del pcm_buf[:target_bytes]
                    first_chunk_sent = True
                    target_bytes = chunk_bytes
            else:
                ctrl = json.loads(msg)
                ctrl_type = ctrl.get("type")
                if ctrl_type == "Flushed":
                    break
                if ctrl_type in ("Error", "Close", "Closed"):
                    raise RuntimeError(f"Deepgram TTS control message: {ctrl}")

        for _ in range(20):
            try:
                msg = await asyncio.wait_for(ws_tts.recv(), timeout=0.1)
            except asyncio.TimeoutError:
                break
            if isinstance(msg, bytes):
                mark_first_tts_chunk(timer)
                pcm_buf.extend(msg)

        if pcm_buf:
            mark_first_tts_chunk(timer)
            await flush_buffer()
        if timer is not None:
            timer.mark("last_tts_chunk")

    async def _speak_deepgram(self, sentence: str, timer=None) -> None:
        ws_tts = await self._get_ws()
        try:
            await self._speak_deepgram_inner(ws_tts, sentence, timer)
        except asyncio.CancelledError:
            try:
                await ws_tts.close()
            except Exception:
                pass
            self._ws = None
            raise

    async def _speak_edge(self, sentence: str, timer=None) -> None:
        try:
            communicate = edge_tts.Communicate(sentence, TTS_VOICE)
            audio_data = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mark_first_tts_chunk(timer)
                    audio_data.extend(chunk["data"])

            if audio_data:
                b64 = base64.b64encode(audio_data).decode("utf-8")
                await self._send_json({
                    "type": "audio",
                    "data": b64,
                    "turn_id": getattr(timer, "turn_id", None),
                    "kind": "speech",
                })
                if timer is not None:
                    timer.mark("last_tts_chunk")
        except Exception as e:
            print(f"TTS error (edge-tts): {e}", flush=True)

    async def speak_sentence(self, sentence: str, timer=None) -> None:
        """Synthesize a sentence via Deepgram Aura-2 with Edge-TTS fallback."""
        if not sentence.strip():
            return
        await self._emit_stage("tts", "active", "Aura-2 synth" if TTS_PROVIDER == "deepgram" else "Edge-TTS")
        if TTS_PROVIDER == "deepgram" and DEEPGRAM_API_KEY:
            for attempt in (1, 2):
                try:
                    await self._speak_deepgram(sentence, timer)
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    await self.drop()
                    if attempt == 1:
                        print(f"[TTS] Deepgram Aura-2 socket stale/failed ({e!r}); reconnecting", flush=True)
                        continue
                    if not self._fallback_logged:
                        print(f"[TTS] Deepgram Aura-2 failed ({e!r}); falling back to Edge-TTS", flush=True)
                        self._fallback_logged = True
                    else:
                        print(f"[TTS] Deepgram Aura-2 failed ({e!r}); using Edge-TTS", flush=True)
        await self._emit_stage("tts", "active", "Edge-TTS")
        await self._speak_edge(sentence, timer)

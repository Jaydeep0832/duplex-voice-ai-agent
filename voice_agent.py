"""
voice_agent.py
==============
FastAPI server and real-time full-duplex WebSocket pipeline coordinator:
  Browser Mic (16kHz PCM) -> Deepgram Nova-3 STT -> Semantic EoT -> Groq LLM (+ tools) -> Deepgram Aura-2 / Edge-TTS -> Browser Speaker
"""

import asyncio
import base64
import json
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn
import websockets

from app.audio.tts import TTSStreamer, wav_header as _wav_header, wrap_pcm_as_wav
from app.audio.turn_control import classify_end_of_turn
from app.config import (
    DEEPGRAM_API_KEY,
    ENDPOINTING_MS,
    EOT_GRACE_MS,
    GROQ_API_KEY,
    LLM_MODEL,
    PORT,
    SYSTEM_PROMPT,
    TTS_PROVIDER,
    TTS_SAMPLE_RATE,
    TTS_VOICE,
    TTS_VOICE_DEEPGRAM,
    get_backchannel_engine,
    get_groq_client,
    session_metrics_config,
)
from app.llm.service import infer_fallback_tool, sanitized_history, stream_groq_once
from app.llm.tools import execute_tool
from app.telemetry.metrics import SessionMetrics

HTML_UI = Path(__file__).with_name("static").joinpath("index.html").read_text(encoding="utf-8")

app = FastAPI(title="Voice AI Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Hugging Face ZeroGPU requires a @spaces.GPU handler and ZeroGPUMiddleware
# so startup_report() executes during Uvicorn's ASGI lifespan without binding port 7860 twice.
try:
    import spaces  # type: ignore
    from spaces.zero.gradio import setup_middleware as _hf_setup_zero_middleware  # type: ignore

    @spaces.GPU
    def _hf_zerogpu_ready() -> str:
        return "Voice AI Studio Ready"

    _hf_setup_zero_middleware(app)
except ImportError:
    pass


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return HTML_UI


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "llm_model": LLM_MODEL,
        "tts_provider": TTS_PROVIDER,
        "keys_configured": bool(GROQ_API_KEY and DEEPGRAM_API_KEY),
    }


async def _connect_deepgram_stt(client_ws: WebSocket):
    """Connect to Deepgram Nova-3 STT WebSocket with retry and UI error reporting."""
    if not DEEPGRAM_API_KEY:
        err_msg = "DEEPGRAM_API_KEY is not configured. Add it in your environment or HF Space Secrets."
        print(f"❌ {err_msg}", flush=True)
        try:
            await client_ws.send_text(json.dumps({"type": "error", "message": err_msg}))
            await client_ws.close(code=1011)
        except Exception:
            pass
        return None

    dg_url = (
        "wss://api.deepgram.com/v1/listen?"
        "model=nova-3&encoding=linear16&sample_rate=16000&channels=1"
        f"&interim_results=true&smart_format=true&endpointing={ENDPOINTING_MS}"
        "&utterance_end_ms=1000&vad_events=true"
    )
    dg_headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}

    last_err = None
    for attempt in range(2):
        try:
            return await websockets.connect(
                dg_url,
                extra_headers=dg_headers,
                open_timeout=20,
                ping_interval=20,
                ping_timeout=20,
            )
        except Exception as e:
            last_err = e
            print(f"⚠️ Deepgram STT connect attempt {attempt + 1} failed: {e}", flush=True)
            if attempt == 0:
                await asyncio.sleep(0.5)

    err_msg = f"Could not connect to Deepgram STT ({type(last_err).__name__}). Check internet and DEEPGRAM_API_KEY."
    print(f"❌ {err_msg}", flush=True)
    try:
        await client_ws.send_text(json.dumps({"type": "error", "message": err_msg}))
        await client_ws.close(code=1011)
    except Exception:
        pass
    return None


@app.websocket("/ws/voice")
async def voice_websocket(client_ws: WebSocket):
    await client_ws.accept()
    print("🔌 Client connected to Voice WebSocket", flush=True)

    dg_ws = await _connect_deepgram_stt(client_ws)
    if dg_ws is None:
        return
    print("⚡ Connected to Deepgram Nova-3 Streaming STT", flush=True)

    conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]
    current_llm_task: Optional[asyncio.Task] = None
    current_turn_timer = None
    last_audio_sent_ts = 0.0
    vad_speech_started_ts = 0.0
    accumulated_user_text = ""
    packet_count = 0
    mic_stage_emitted = False
    is_final_fallback_task: Optional[asyncio.Task] = None

    holding = False
    grace_task: Optional[asyncio.Task] = None
    last_speech_ts = time.monotonic()
    hold_eot_latency = None
    hold_backchannel = False

    session_metrics = SessionMetrics(config=session_metrics_config())

    async def send_json(payload: dict) -> None:
        await client_ws.send_text(json.dumps(payload))

    async def emit_stage(stage: str, status: str, detail: str = "", ms=None) -> None:
        try:
            await send_json({
                "type": "pipeline_stage",
                "stage": stage,
                "status": status,
                "detail": detail,
                "ms": ms,
            })
        except Exception:
            pass

    tts = TTSStreamer(send_json=send_json, emit_stage=emit_stage)

    def _turn_active() -> bool:
        if current_llm_task is not None and not current_llm_task.done():
            return True
        timer = current_turn_timer
        return timer is not None and getattr(timer, "status", None) == "in_progress"

    def close_interrupted_turn() -> None:
        nonlocal current_turn_timer
        timer = current_turn_timer
        if timer is not None and getattr(timer, "status", None) == "in_progress":
            try:
                session_metrics.finish_turn(timer, getattr(timer, "user_text", "") or "", "", "interrupted")
            except Exception as e:
                print(f"[metrics] interrupt close error: {e}", flush=True)
        current_turn_timer = None

    async def handle_user_utterance(final_text: str, timer=None) -> None:
        if not final_text.strip():
            return

        if timer is not None:
            try:
                timer.user_text = final_text
            except Exception:
                pass

        print(f"\n👤 USER: {final_text}", flush=True)
        turn_id_val = timer.turn_id if timer is not None else None
        await send_json({"type": "agent_start", "turn_id": turn_id_val})

        if TTS_PROVIDER == "deepgram" and not tts.is_connected:
            asyncio.create_task(tts.prewarm())

        groq_client = get_groq_client()
        if groq_client is None:
            await emit_stage("llm", "error", "missing API key")
            await send_json({"type": "error", "message": "GROQ_API_KEY is not configured. Add it to Secrets."})
            await send_json({"type": "agent_done", "turn_id": turn_id_val})
            return

        base_history = sanitized_history(conversation_history)
        turn_messages = base_history + [{"role": "user", "content": final_text}]

        full_reply = ""
        tool_used_name = None
        tool_used_ms = None
        token_count_approx = 0
        try:
            if timer is not None:
                timer.mark("llm_request_sent")

            await emit_stage("llm", "active", "streaming...")
            await emit_stage("tool", "idle", "auto")

            sentence_buffer = ""
            first_token_marked = False
            first_tts_dispatched = False
            tool_calls_acc: dict[int, dict] = {}

            def _should_flush_tts(buf: str) -> bool:
                if any(buf.endswith(p) for p in (". ", "? ", "! ", ".\n", "?\n")):
                    return True
                return (
                    not first_tts_dispatched
                    and len(buf) >= 40
                    and any(buf.endswith(p) for p in (", ", "; ", ": "))
                )

            async def _consume_stream(stream_messages: list, allow_tools: bool) -> None:
                nonlocal full_reply, sentence_buffer, first_token_marked, first_tts_dispatched, token_count_approx
                async for token, tc_deltas, _finish in stream_groq_once(
                    groq_client, stream_messages, use_tools=allow_tools
                ):
                    if tc_deltas:
                        for tc in tc_deltas:
                            idx = getattr(tc, "index", 0)
                            entry = tool_calls_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if getattr(tc, "id", None):
                                entry["id"] = tc.id
                            fn = getattr(tc, "function", None)
                            if fn is not None:
                                if getattr(fn, "name", None):
                                    entry["name"] += fn.name
                                if getattr(fn, "arguments", None):
                                    entry["arguments"] += fn.arguments
                    if token:
                        token_count_approx += 1
                        full_reply += token
                        sentence_buffer += token
                        if timer is not None and not first_token_marked:
                            timer.mark("llm_first_token")
                            first_token_marked = True
                            ttft_now = (
                                int(round((timer._monotonic["llm_first_token"] - timer._monotonic["llm_request_sent"]) * 1000.0))
                                if "llm_request_sent" in timer._monotonic
                                else None
                            )
                            await emit_stage("llm", "active", f"TTFT {ttft_now}ms" if ttft_now is not None else "streaming")
                        await send_json({"type": "agent_token", "text": token, "turn_id": turn_id_val})

                        if _should_flush_tts(sentence_buffer):
                            first_tts_dispatched = True
                            await tts.speak_sentence(sentence_buffer.strip(), timer)
                            sentence_buffer = ""

            try:
                await _consume_stream(turn_messages, allow_tools=True)
            except Exception as tool_err:
                err_str = str(tool_err).lower()
                if any(k in err_str for k in ("tool_use_failed", "tool call validation failed", "failed to call a function")):
                    print(f"⚠️ [tools] Groq tool schema glitch, retrying directly: {tool_err}", flush=True)
                    tool_calls_acc.clear()
                    fallback_name = infer_fallback_tool(final_text)
                    direct_ctx = None
                    if fallback_name:
                        tool_used_name = fallback_name
                        await emit_stage("tool", "active", fallback_name)
                        t_tool_start = time.monotonic()
                        direct_ctx = await asyncio.to_thread(execute_tool, fallback_name, "", final_text)
                        tool_used_ms = round((time.monotonic() - t_tool_start) * 1000.0)
                    if direct_ctx:
                        await emit_stage("tool", "done", f"{tool_used_name} {tool_used_ms}ms")
                        retry_msgs = turn_messages + [{"role": "system", "content": f"Live real-time data: {direct_ctx}"}]
                    else:
                        await emit_stage("tool", "skipped", "direct fallback")
                        retry_msgs = turn_messages
                    await _consume_stream(retry_msgs, allow_tools=False)
                else:
                    raise

            if tool_calls_acc:
                ordered_tcs = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
                tool_names_str = ", ".join(tc["name"] for tc in ordered_tcs)
                tool_used_name = ordered_tcs[0]["name"]
                print(f"🛠️ [tools] calling {[tc['name'] for tc in ordered_tcs]}", flush=True)
                await emit_stage("tool", "active", tool_names_str)
                t_tool_start = time.monotonic()
                assistant_tc_msg = {
                    "role": "assistant",
                    "content": full_reply.strip(),
                    "tool_calls": [
                        {
                            "id": tc["id"] or f"call_{i}",
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"},
                        }
                        for i, tc in enumerate(ordered_tcs)
                    ],
                }
                if full_reply and not full_reply.endswith((" ", "\n")):
                    full_reply += " "
                tool_results = await asyncio.gather(
                    *(asyncio.to_thread(execute_tool, tc["name"], tc["arguments"], final_text) for tc in ordered_tcs)
                )
                tool_used_ms = round((time.monotonic() - t_tool_start) * 1000.0)
                await emit_stage("tool", "done", f"{tool_used_name} ({tool_used_ms}ms)")
                followup_messages = turn_messages + [assistant_tc_msg] + [
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"] or f"call_{i}",
                        "name": tc["name"],
                        "content": res,
                    }
                    for i, (tc, res) in enumerate(zip(ordered_tcs, tool_results))
                ]
                await _consume_stream(followup_messages, allow_tools=False)
            elif tool_used_name is None:
                await emit_stage("tool", "skipped", "direct")

            if not full_reply.strip():
                full_reply = "Sorry, I didn't catch that clearly. Could you say that again?"
                sentence_buffer = full_reply
                if timer is not None and not first_token_marked:
                    timer.mark("llm_first_token")
                    first_token_marked = True
                await send_json({"type": "agent_token", "text": full_reply, "turn_id": turn_id_val})

            if timer is not None:
                timer.mark("llm_last_token")

            llm_tok_s = None
            llm_total_ms = None
            if timer is not None and "llm_request_sent" in timer._monotonic and "llm_last_token" in timer._monotonic:
                llm_total_ms = int(round((timer._monotonic["llm_last_token"] - timer._monotonic["llm_request_sent"]) * 1000.0))
                if llm_total_ms > 0 and token_count_approx > 0:
                    llm_tok_s = round(token_count_approx / (llm_total_ms / 1000.0), 1)
            await emit_stage("llm", "done", f"{llm_total_ms}ms" if llm_total_ms is not None else "done")

            if sentence_buffer.strip():
                await tts.speak_sentence(sentence_buffer.strip(), timer)

            conversation_history[:] = base_history + [
                {"role": "user", "content": final_text},
                {"role": "assistant", "content": full_reply},
            ]
            print(f"🤖 AI: {full_reply}", flush=True)
            await send_json({"type": "agent_done", "turn_id": turn_id_val})

            if timer is not None:
                session_metrics.finish_turn(timer, final_text, full_reply, "completed")
                try:
                    record = timer.to_dict()
                    iv = (record or {}).get("intervals_server_ms", {})
                    tts_total_ms = iv.get("tts_total")
                    tts_pcm_bytes = getattr(timer, "_tts_pcm_bytes", 0)
                    tts_rtf = None
                    if tts_total_ms is not None and tts_pcm_bytes > 0:
                        audio_dur_s = tts_pcm_bytes / (TTS_SAMPLE_RATE * 2)
                        if audio_dur_s > 0.05:
                            tts_rtf = round((tts_total_ms / 1000.0) / audio_dur_s, 2)
                    await emit_stage(
                        "tts",
                        "done",
                        f"RTF {tts_rtf}" if tts_rtf is not None else f"{iv.get('tts_first_audio') or 'done'}ms",
                    )
                    await send_json({
                        "type": "turn_latency",
                        "turn_id": getattr(timer, "turn_id", None),
                        "e2e_ms": iv.get("end_to_end"),
                        "ttfa_ms": iv.get("end_to_end"),
                        "stt_delay_ms": iv.get("stt_delay"),
                        "asr_rtf": getattr(timer, "_asr_rtf", None),
                        "ttfb_ms": iv.get("llm_time_to_first_token"),
                        "llm_total_ms": iv.get("llm_total"),
                        "llm_tok_s": llm_tok_s,
                        "tool_name": tool_used_name,
                        "tool_ms": tool_used_ms,
                        "tts_first_ms": iv.get("tts_first_audio"),
                        "tts_total_ms": tts_total_ms,
                        "tts_rtf": tts_rtf,
                        "eot_decision": getattr(timer, "eot_decision", None),
                        "eot_latency_ms": getattr(timer, "eot_latency_ms", None),
                    })
                except Exception as e:
                    print(f"[metrics] turn_latency send error: {e}", flush=True)

        except asyncio.CancelledError:
            if full_reply.strip():
                conversation_history[:] = base_history + [
                    {"role": "user", "content": final_text},
                    {"role": "assistant", "content": full_reply.strip()},
                ]
            raise
        except Exception as e:
            print(f"Groq inference error: {e}", flush=True)
            await emit_stage("llm", "error", "error")
            if timer is not None:
                session_metrics.finish_turn(timer, final_text, "", "error")
            await send_json({"type": "agent_done", "turn_id": turn_id_val})

    async def abort_turn(reason: str = "barge_in") -> None:
        nonlocal current_llm_task, current_turn_timer, holding, grace_task, hold_backchannel
        holding = False
        if grace_task is not None and not grace_task.done():
            grace_task.cancel()
        grace_task = None
        hold_backchannel = False

        task = current_llm_task
        if task is not None and not task.done():
            task.cancel()
        current_llm_task = None

        await tts.drop()
        if TTS_PROVIDER == "deepgram":
            asyncio.create_task(tts.prewarm())

        timer = current_turn_timer
        turn_id = getattr(timer, "turn_id", None)
        current_turn_timer = None
        if timer is not None:
            if reason == "barge_in":
                try:
                    timer.barge_in = True
                except Exception:
                    pass
            if getattr(timer, "status", None) == "in_progress":
                try:
                    session_metrics.finish_turn(timer, getattr(timer, "user_text", "") or "", "", "interrupted")
                except Exception as e:
                    print(f"[metrics] abort finish error: {e}", flush=True)

        try:
            await send_json({"type": "turn_aborted", "turn_id": turn_id, "reason": reason})
        except Exception as e:
            print(f"[abort] notify error: {e}", flush=True)

    async def _dispatch_voice_turn(final_text: str, eot_decision: str, eot_latency_ms) -> None:
        nonlocal current_llm_task, current_turn_timer, holding, grace_task, hold_backchannel
        holding = False
        if grace_task is not None and not grace_task.done():
            grace_task.cancel()
        grace_task = None

        if _turn_active():
            await abort_turn("barge_in")
        elif current_llm_task is not None and not current_llm_task.done():
            current_llm_task.cancel()

        timer = session_metrics.start_turn("voice")
        timer.mark("endpoint_detected")
        if last_audio_sent_ts > 0.0:
            try:
                timer.set_stamp("last_audio_packet_sent", last_audio_sent_ts)
            except Exception as e:
                print(f"[metrics] set_stamp error: {e}", flush=True)

        timer.mark("final_transcript")
        try:
            stt_ms = timer._interval("final_transcript", "last_audio_packet_sent")
            if stt_ms is None:
                stt_ms = timer._interval("final_transcript", "endpoint_detected")
            speech_dur_ms = (
                (last_audio_sent_ts - vad_speech_started_ts) * 1000.0
                if (vad_speech_started_ts > 0.0 and last_audio_sent_ts > vad_speech_started_ts)
                else 1200.0
            )
            if stt_ms is not None:
                timer._asr_rtf = round(max(stt_ms, 0) / max(speech_dur_ms, 250.0), 2)
                await emit_stage("asr", "done", f"{stt_ms}ms · RTF {timer._asr_rtf}")
            else:
                await emit_stage("asr", "done", "ready")
        except Exception:
            pass

        try:
            timer.eot_decision = eot_decision
            timer.eot_latency_ms = eot_latency_ms
        except Exception:
            pass
        if hold_backchannel:
            try:
                timer.backchannel_played = True
            except Exception:
                pass
        hold_backchannel = False

        await send_json({"type": "user_final", "text": final_text})
        current_turn_timer = timer
        current_llm_task = asyncio.create_task(handle_user_utterance(final_text, timer))

    async def _grace_timer() -> None:
        nonlocal holding, hold_backchannel, accumulated_user_text
        armed_at = time.monotonic()
        cue_sent = False
        try:
            while (time.monotonic() - armed_at) * 1000.0 < EOT_GRACE_MS:
                await asyncio.sleep(0.2)
                if not holding:
                    return
                silence_ms = int((time.monotonic() - last_speech_ts) * 1000.0)
                if not cue_sent:
                    engine = get_backchannel_engine()
                    if engine is not None:
                        try:
                            if engine.should_cue(True, silence_ms):
                                wav = engine.next_cue()
                                if wav:
                                    await send_json({
                                        "type": "audio",
                                        "data": base64.b64encode(wav).decode("utf-8"),
                                        "turn_id": getattr(current_turn_timer, "turn_id", None),
                                        "kind": "backchannel",
                                    })
                                    engine.record()
                                    hold_backchannel = True
                                    cue_sent = True
                                    print("💬 backchannel cue sent", flush=True)
                        except Exception as e:
                            print(f"[backchannel] cue error: {e}", flush=True)

            if holding and accumulated_user_text.strip():
                held_text = accumulated_user_text.strip()
                accumulated_user_text = ""
                print("⏳ EoT grace expired; dispatching held turn", flush=True)
                await _dispatch_voice_turn(held_text, "incomplete_timeout", hold_eot_latency)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[grace] error: {e}", flush=True)

    async def _process_completed_transcript(final_text: str) -> None:
        nonlocal holding, grace_task, hold_eot_latency, hold_backchannel, accumulated_user_text
        if not final_text.strip():
            return
        if grace_task is not None and not grace_task.done():
            grace_task.cancel()
            grace_task = None
        holding = False
        await emit_stage("vad", "done", "turn end")

        decision, eot_latency = await classify_end_of_turn(
            final_text, conversation_history, get_groq_client()
        )
        if decision == "complete":
            await _dispatch_voice_turn(final_text, "complete", eot_latency)
        else:
            accumulated_user_text = final_text
            hold_eot_latency = eot_latency
            hold_backchannel = False
            holding = True
            await emit_stage("llm", "active", f"EoT hold ({eot_latency}ms)")
            grace_task = asyncio.create_task(_grace_timer())
            print(f"⏸️ EoT incomplete; holding (grace {EOT_GRACE_MS} ms)", flush=True)

    async def _arm_is_final_fallback() -> None:
        nonlocal accumulated_user_text, is_final_fallback_task
        try:
            await asyncio.sleep(1.1)
            if accumulated_user_text.strip() and not holding:
                final_text = accumulated_user_text.strip()
                accumulated_user_text = ""
                print("⏱️ [fallback] dispatching is_final segment after 1.1s pause", flush=True)
                await _process_completed_transcript(final_text)
        except asyncio.CancelledError:
            pass
        finally:
            is_final_fallback_task = None

    async def receive_from_deepgram() -> None:
        nonlocal accumulated_user_text, grace_task, last_speech_ts
        nonlocal vad_speech_started_ts, is_final_fallback_task
        try:
            async for raw_msg in dg_ws:
                msg = json.loads(raw_msg)
                msg_type = msg.get("type")

                if msg_type == "SpeechStarted":
                    vad_speech_started_ts = time.monotonic()
                    await emit_stage("vad", "active", "speech")
                    continue

                if msg_type == "UtteranceEnd":
                    if is_final_fallback_task is not None and not is_final_fallback_task.done():
                        is_final_fallback_task.cancel()
                        is_final_fallback_task = None
                    if accumulated_user_text.strip() and not holding:
                        final_text = accumulated_user_text.strip()
                        accumulated_user_text = ""
                        print("🔚 [Deepgram] UtteranceEnd dispatching turn", flush=True)
                        await _process_completed_transcript(final_text)
                    continue

                if msg_type != "Results":
                    continue

                alternatives = msg.get("channel", {}).get("alternatives", [{}])
                transcript = alternatives[0].get("transcript", "")
                is_final = msg.get("is_final", False)
                speech_final = msg.get("speech_final", False)

                if transcript:
                    last_speech_ts = time.monotonic()
                    if vad_speech_started_ts <= 0.0:
                        vad_speech_started_ts = last_speech_ts
                    if is_final_fallback_task is not None and not is_final_fallback_task.done():
                        is_final_fallback_task.cancel()
                        is_final_fallback_task = None
                    await emit_stage("vad", "active", "speech")
                    await emit_stage("asr", "active", "streaming")
                    print(f"🎤 [DEEPGRAM HEARD]: '{transcript}' (is_final={is_final}, speech_final={speech_final})", flush=True)
                    if not is_final:
                        if grace_task is not None and not grace_task.done():
                            grace_task.cancel()
                            grace_task = None
                        if _turn_active():
                            await abort_turn("barge_in")
                        await send_json({"type": "user_interim", "text": (accumulated_user_text + " " + transcript).strip()})
                    else:
                        if grace_task is not None and not grace_task.done():
                            grace_task.cancel()
                            grace_task = None
                        accumulated_user_text = (accumulated_user_text + " " + transcript).strip()
                        await send_json({"type": "user_interim", "text": accumulated_user_text})
                        if not speech_final:
                            is_final_fallback_task = asyncio.create_task(_arm_is_final_fallback())

                if speech_final and accumulated_user_text.strip():
                    if is_final_fallback_task is not None and not is_final_fallback_task.done():
                        is_final_fallback_task.cancel()
                        is_final_fallback_task = None
                    final_text = accumulated_user_text.strip()
                    accumulated_user_text = ""
                    await _process_completed_transcript(final_text)

        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as e:
            print(f"Deepgram receive error: {e}", flush=True)

    async def _dg_keepalive_loop() -> None:
        try:
            while True:
                await asyncio.sleep(4.0)
                if not dg_ws.open:
                    break
                if (time.monotonic() - last_audio_sent_ts) >= 4.0:
                    await dg_ws.send(json.dumps({"type": "KeepAlive"}))
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    dg_receiver_task = asyncio.create_task(receive_from_deepgram())
    dg_keepalive_task = asyncio.create_task(_dg_keepalive_loop())
    asyncio.create_task(tts.prewarm())

    bc_engine = get_backchannel_engine()
    if bc_engine is not None:
        async def _prewarm_backchannel():
            try:
                await bc_engine.prewarm()
            except Exception as e:
                print(f"[backchannel] prewarm failed ({e!r})", flush=True)
        asyncio.create_task(_prewarm_backchannel())

    try:
        while True:
            data = await client_ws.receive()
            if data["type"] == "websocket.disconnect":
                print("🔌 Client sent disconnect", flush=True)
                break

            if "bytes" in data and data["bytes"]:
                packet_count += 1
                if not mic_stage_emitted:
                    mic_stage_emitted = True
                    await emit_stage("mic", "active", "16 kHz PCM")
                if packet_count % 30 == 0:
                    print(f"📦 [Audio In] {packet_count} chunks received ({len(data['bytes'])} bytes)", flush=True)
                if dg_ws.open:
                    await dg_ws.send(data["bytes"])
                last_audio_sent_ts = time.monotonic()

            elif "text" in data and data["text"]:
                msg = json.loads(data["text"])
                msg_type = msg.get("type")

                if msg_type == "greet":
                    raw_name = msg.get("username", "")
                    clean_name = " ".join(str(raw_name).strip().split())[:40] or "there"
                    conversation_history[0] = {
                        "role": "system",
                        "content": SYSTEM_PROMPT + f"\nThe user's name is {clean_name}. Address them naturally when helpful.",
                    }
                    greeting_text = f"Hello {clean_name}, how can I help you?"
                    if _turn_active():
                        await abort_turn("turn_switch")

                    async def _run_greeting(text_to_speak: str, uname: str):
                        print(f"👋 [greet] {text_to_speak}", flush=True)
                        if len(conversation_history) == 1:
                            conversation_history.append({"role": "assistant", "content": text_to_speak})
                        await send_json({"type": "greeting", "text": text_to_speak, "username": uname})
                        await send_json({"type": "agent_start", "turn_id": 0})
                        try:
                            await send_json({"type": "agent_token", "text": text_to_speak, "turn_id": 0})
                            await tts.speak_sentence(text_to_speak, timer=None)
                            await send_json({"type": "agent_done", "turn_id": 0})
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:
                            print(f"[greet] error: {e}", flush=True)
                            await send_json({"type": "agent_done", "turn_id": 0})

                    current_llm_task = asyncio.create_task(_run_greeting(greeting_text, clean_name))

                elif msg_type == "user_text":
                    text = msg.get("text", "")
                    if _turn_active():
                        await abort_turn("turn_switch")
                    timer = session_metrics.start_turn("text")
                    timer.mark("user_text_received")
                    current_turn_timer = timer
                    current_llm_task = asyncio.create_task(handle_user_utterance(text, timer))

                elif msg_type == "interrupt":
                    print("🛑 User interrupted agent", flush=True)
                    await abort_turn("barge_in")

                elif msg_type == "turn_metrics":
                    try:
                        turn_id = msg.get("turn_id")
                        if turn_id is not None:
                            client_ts = {}
                            if msg.get("playback_started") is not None:
                                client_ts["playback_started"] = msg["playback_started"]
                            if msg.get("playback_ended") is not None:
                                client_ts["playback_ended"] = msg["playback_ended"]
                            client_intervals = {}
                            if msg.get("perceived_response_ms") is not None:
                                client_intervals["perceived_response"] = msg["perceived_response_ms"]
                            elif msg.get("perceived_response") is not None:
                                client_intervals["perceived_response"] = msg["perceived_response"]
                            session_metrics.merge_client_metrics(turn_id, client_ts, client_intervals)
                    except Exception as e:
                        print(f"[metrics] turn_metrics parse error: {e}", flush=True)

    except WebSocketDisconnect:
        print("🔌 Client disconnected", flush=True)
    except Exception as e:
        print(f"Client WS error: {e}", flush=True)
    finally:
        holding = False
        if is_final_fallback_task is not None and not is_final_fallback_task.done():
            is_final_fallback_task.cancel()
        if grace_task is not None and not grace_task.done():
            grace_task.cancel()
        close_interrupted_turn()
        dg_keepalive_task.cancel()
        dg_receiver_task.cancel()
        if dg_ws.open:
            await dg_ws.close()
        await tts.drop()
        if current_llm_task and not current_llm_task.done():
            current_llm_task.cancel()
        try:
            await session_metrics.write_summary()
        except Exception as e:
            print(f"[metrics] write_summary error: {e}", flush=True)


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("  🎙️  Live Voice AI Agent Ready!")
    print(f"  Open in your browser:  http://localhost:{PORT}", flush=True)
    print(f"  Model:                 Groq ({LLM_MODEL})", flush=True)
    print(f"  TTS provider:          {TTS_PROVIDER} (voice: "
          f"{TTS_VOICE_DEEPGRAM if TTS_PROVIDER == 'deepgram' else TTS_VOICE})", flush=True)
    print("=" * 60, flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")

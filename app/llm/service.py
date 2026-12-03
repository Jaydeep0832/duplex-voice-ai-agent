"""Groq LLM streaming and tool fallback helpers."""

import asyncio
import threading
from typing import Optional

from app.config import LLM_MODEL
from app.llm.tools import REALTIME_TOOLS


def sanitized_history(history: list) -> list:
    """Ensure conversation history alternates cleanly without adjacent user turns."""
    cleaned = []
    for msg in history:
        if cleaned and msg.get("role") == "user" and cleaned[-1].get("role") == "user":
            cleaned.pop()
        cleaned.append(msg)
    return cleaned


def infer_fallback_tool(query_text: str) -> Optional[str]:
    """Choose a direct real-time tool when LLM tool schema generation glitches."""
    low = query_text.lower()
    if any(k in low for k in ("weather", "temperature", "forecast", "rain", "humidity")):
        return "get_current_weather"
    if any(k in low for k in ("time is it", "current time", "today's date", "what day is")):
        return "get_current_datetime"
    return None


async def stream_groq_once(groq_client, messages_snapshot: list, use_tools: bool = True):
    """Stream Groq completion tokens off the asyncio event loop via a background thread."""
    if groq_client is None:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop_event = threading.Event()

    def _worker():
        try:
            kwargs = {
                "model": LLM_MODEL,
                "messages": messages_snapshot,
                "temperature": 0.7,
                "max_tokens": 180,
                "stream": True,
            }
            if use_tools:
                kwargs["tools"] = REALTIME_TOOLS
                kwargs["tool_choice"] = "auto"
            stream = groq_client.chat.completions.create(**kwargs)
            for chunk in stream:
                if stop_event.is_set():
                    break
                choice = chunk.choices[0]
                delta = choice.delta
                content = getattr(delta, "content", None) or ""
                tc_deltas = getattr(delta, "tool_calls", None)
                finish = getattr(choice, "finish_reason", None)
                loop.call_soon_threadsafe(queue.put_nowait, ("chunk", content, tc_deltas, finish))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None, None, None))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc, None, None))

    loop.run_in_executor(None, _worker)
    try:
        while True:
            kind, a, b, c = await queue.get()
            if kind == "done":
                break
            if kind == "error":
                raise a
            yield a, b, c
    finally:
        stop_event.set()

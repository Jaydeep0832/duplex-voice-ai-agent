"""Centralized runtime configuration and lazy client singletons."""

import os
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

from app.audio.turn_control import BackchannelEngine, eot_enabled

load_dotenv()

def env_flag(name: str, default: bool) -> bool:
    """Parse boolean environment flags consistently."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "")

LLM_MODEL = os.environ.get("LLM_MODEL", "qwen/qwen3.8-27b")
TTS_VOICE = os.environ.get("TTS_VOICE", "en-US-AriaNeural")
TTS_PROVIDER = os.environ.get("TTS_PROVIDER", "deepgram").lower()
TTS_VOICE_DEEPGRAM = os.environ.get("TTS_VOICE_DEEPGRAM", "aura-2-thalia-en")
TTS_SAMPLE_RATE = 24000
ENDPOINTING_MS = int(os.environ.get("ENDPOINTING_MS", "500"))
EOT_GRACE_MS = int(os.environ.get("EOT_GRACE_MS", "4000"))
PORT = int(os.environ.get("PORT", "7860"))
SAMPLE_RATE = 16000
BACKCHANNEL_ENABLED = env_flag("BACKCHANNEL_ENABLED", True)

SYSTEM_PROMPT = """You are a fast, friendly, natural voice AI assistant.
You have real-time tools (get_current_weather, get_current_datetime, web_search). Always use them whenever the user asks about live weather, current temperature, today's date/time, news, or recent facts.
Keep all responses CONCISE and CONVERSATIONAL (1 to 2 sentences maximum).
Never use markdown, lists, bullet points, asterisks, or emojis—speak in plain spoken English only."""

_groq_client: Optional[Groq] = None
_backchannel_engine: Optional[BackchannelEngine] = None


def get_groq_client() -> Optional[Groq]:
    """Return a shared Groq client if GROQ_API_KEY is configured."""
    global _groq_client
    if _groq_client is None and GROQ_API_KEY:
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def get_backchannel_engine() -> Optional[BackchannelEngine]:
    """Return a shared BackchannelEngine singleton when enabled."""
    global _backchannel_engine
    if _backchannel_engine is None and BACKCHANNEL_ENABLED and DEEPGRAM_API_KEY:
        try:
            _backchannel_engine = BackchannelEngine(
                DEEPGRAM_API_KEY,
                voice=TTS_VOICE_DEEPGRAM,
                sample_rate=TTS_SAMPLE_RATE,
            )
        except Exception as e:
            print(f"[backchannel] engine init failed: {e!r}", flush=True)
            _backchannel_engine = None
    return _backchannel_engine


def session_metrics_config() -> dict:
    """Return telemetry config snapshot recorded in session summaries."""
    return {
        "endpointing_ms": ENDPOINTING_MS,
        "tts_provider": TTS_PROVIDER,
        "tts_voice": TTS_VOICE_DEEPGRAM if TTS_PROVIDER == "deepgram" else TTS_VOICE,
        "llm_model": LLM_MODEL,
        "EOT_ENABLED": eot_enabled(),
        "BACKCHANNEL_ENABLED": BACKCHANNEL_ENABLED,
    }

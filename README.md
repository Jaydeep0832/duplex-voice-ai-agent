# 🎙️ Voice AI Studio

> **Real-time, full-duplex conversational Voice AI agent** built with a low-latency cascaded streaming architecture (`STT → Semantic EoT → LLM + Live Tools → TTS`) over WebSockets and WebAudio.

[![Live Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue)](https://jaydeep0832-voice-ai-studio.hf.space)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

### 🌐 Live Access
- **Direct Web App (Full-Screen):** https://jaydeep0832-voice-ai-studio.hf.space
- **Hugging Face Space Page:** https://huggingface.co/spaces/Jaydeep0832/voice-ai-studio

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend & Audio** | HTML5 / CSS3 / JS, WebAudio API (`AudioContext`, `AnalyserNode`, `DynamicsCompressorNode`), `getUserMedia` (AEC / NS / AGC) |
| **Backend & Transport** | Python 3.12, FastAPI, Uvicorn, bidirectional `/ws/voice` WebSockets |
| **VAD & Streaming STT** | Deepgram **Nova-3** (`16 kHz linear16`, `500 ms` endpointing, `UtteranceEnd`) |
| **Turn-Taking & LLM** | Groq **`qwen/qwen3.8-27b`** (semantic End-of-Turn gate + token streaming) |
| **Real-Time Tools** | Open-Meteo (weather), DuckDuckGo / Wikipedia (web search), ZoneInfo (date & time) |
| **Streaming TTS** | Deepgram **Aura-2** (`aura-2-thalia-en`, `24 kHz` WAV) with **Edge-TTS** (`en-US-AriaNeural`) fallback |
| **Observability & Deploy** | Schema-v2 JSONL instrumentation, `pytest`, Docker, Hugging Face Spaces |

---

## 🏗️ Architecture & Pipeline

![Voice Agent Pipeline](assets/voice_agent_pipeline.jpg)

Grounded in real-time voice system design ([Outcome School — Design a Real-Time Voice AI Agent](https://outcomeschool.com/blog/design-a-real-time-voice-ai-agent)), the system minimizes conversational latency by **overlapping streaming stages** over a single stateful WebSocket session:

- **Streaming & Clause Pipelining:** `16 kHz` mic audio streams continuously to Deepgram Nova-3, Groq streams response tokens off the asyncio event loop, and complete clauses flush immediately to Aura-2 (`150 ms` first chunk / `350 ms` stream).
- **Semantic Turn Detection:** `classify_end_of_turn` prevents premature interruptions during pauses (`4000 ms` grace hold + prewarmed `"Mm-hm."` backchannel cues after `800 ms` silence).
- **Echo Control & Full-Duplex Barge-In:** Browser AEC + noise suppression prevent feedback loops, while interim transcripts or sustained user voice (`450 ms` grace) cancel playback cleanly (`abort_turn`).

---

## 🖥️ Web App Preview

![Voice.ai Studio Web App](assets/webapp_preview.jpg)

---

## ✨ Key Capabilities

### 1. Live Tracing with Time & Stage
- **7-Stage Live Flow Bar:** Real-time state tracking across `Mic → VAD → ASR → LLM → Tool → TTS → Output`.
- **Telemetry HUD & JSONL Logs:** Displays per-turn `TTFA (E2E)`, `ASR / RTF`, `EoT Gate`, `LLM TTFT`, `Ext. Tool`, and `TTS / RTF` in the browser and persists structured turn logs under `logs/`.

### 2. Live Transcript & Multimodal Input
- **Real-Time Conversation Feed:** Streams interim user speech, finalized utterances, and token-by-token assistant replies alongside a text message fallback.

### 3. Gapless Audio & Live Tool Execution
- **Click-Free Playback:** Synchronous RIFF PCM16 decoding, continuous hardware-rate resampling, lookahead scheduling, and a `DynamicsCompressorNode` soft limiter.
- **Concurrent Tools:** Executes weather, date/time, and web search lookups concurrently via `asyncio.gather`.

---

## 📁 Modular Repository Structure

```text
├── voice_agent.py           # FastAPI app, /health endpoint, /ws/voice orchestrator
├── app/
│   ├── config.py            # Environment config, system prompt, lazy API clients
│   ├── audio/
│   │   ├── tts.py           # WAV framing & Deepgram Aura-2 / Edge-TTS streamer
│   │   └── turn_control.py  # Semantic EoT classifier & BackchannelEngine
│   ├── llm/
│   │   ├── service.py       # Non-blocking Groq streaming & history sanitization
│   │   └── tools.py         # Real-time weather, web search & datetime tools
│   └── telemetry/
│       └── metrics.py       # TurnTimer & SessionMetrics JSONL instrumentation
├── static/index.html        # Reactive Orb studio UI & WebAudio scheduler
├── scripts/                 # Offline Whisper batch transcription & voice tools
├── tests/                   # Unit & WebSocket integration test suite (pytest)
├── assets/                  # Architecture pipeline & UI preview images
└── Dockerfile               # Container definition (port 7860)
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Jaydeep0832/duplex-voice-ai-agent.git
cd duplex-voice-ai-agent
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY and DEEPGRAM_API_KEY
python voice_agent.py
# Open http://localhost:7860
```

Run tests:
```bash
pytest tests/ -q
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | required | Groq API key |
| `DEEPGRAM_API_KEY` | required | Deepgram API key |
| `LLM_MODEL` | `qwen/qwen3.8-27b` | Groq LLM model ID |
| `TTS_PROVIDER` | `deepgram` | `deepgram` or `edge` |
| `ENDPOINTING_MS` | `500` | Deepgram VAD endpointing threshold (ms) |
| `EOT_ENABLED` | `true` | Enable semantic End-of-Turn gate |
| `EOT_GRACE_MS` | `4000` | Grace hold before forced dispatch |
| `BACKCHANNEL_ENABLED` | `true` | Enable backchannel hold cues |
| `INSTRUMENTATION_ENABLED` | `true` | Write per-turn latency JSONL logs |

---

## 📚 Reference
- [Design a Real-Time Voice AI Agent — Outcome School](https://outcomeschool.com/blog/design-a-real-time-voice-ai-agent)

# Requirements Document

## Introduction

Add a per-stage latency timing layer to the existing voice agent (`voice_agent.py`). The pipeline (Browser Mic → Deepgram Nova-3 STT → Groq LLM → Edge-TTS → Browser Playback) currently has no timing instrumentation. This feature records timestamps at every pipeline boundary for each conversation turn, computes derived latency metrics, and logs them so the data can later support a latency benchmarking study.

## Glossary

- **Turn:** one user utterance plus the agent response it triggers, from endpoint detection to final playback.
- **VAD endpoint:** Deepgram `speech_final` signal indicating the user stopped speaking.
- **TTFB:** time to first byte (first LLM token, or first TTS audio chunk).
- **JSONL:** JSON Lines format, one JSON record per line.

## Introduction — Stakeholders, Goals, Non-Goals

Stakeholders:
- **Researcher / developer (primary):** uses the latency data to analyze pipeline behavior.
- **Future study design:** the logged turn data is the raw material for the planned latency decomposition and provider comparison work.

Goals:
- Measure end-to-end and per-stage latency for every conversation turn without altering pipeline behavior.
- Make timing data inspectable live (server console) and persistent (per-session files).
- Introduce zero or negligible added latency to the audio path.

Non-Goals (out of scope for this increment):
- Session audio recording (mic/TTS WAV capture) and transcript persistence beyond turn logs.
- A scripted automated test harness with synthetic user speech.
- Provider-swap abstraction or multi-provider benchmarking.
- Any UI changes beyond optional latency display in the browser.

## Requirements

### FR-1: Turn lifecycle tracking

**Requirement 1.1:** The system SHALL assign a unique turn ID to each user utterance that triggers an LLM response.

**Requirement 1.2:** The system SHALL track a turn from VAD endpoint detection (Deepgram `speech_final`) through final agent audio playback completion, covering both voice-initiated and text-input-initiated turns.

**Requirement 1.3:** Each turn record SHALL reference its session ID.

### FR-2: Stage timestamp capture

**Requirement 2.1:** The system SHALL capture the following timestamps (UTC, millisecond precision) per voice turn, where available:
- `endpoint_detected` — server receipt of Deepgram `speech_final`
- `final_transcript` — final user text assembled
- `llm_request_sent` — LLM request dispatched
- `llm_first_token` — first streamed token received
- `llm_last_token` — stream completion
- `first_tts_chunk` — first audio byte synthesized/sent
- `last_tts_chunk` — final audio chunk sent

**Requirement 2.2:** For text-initiated turns, the system SHALL capture a `user_text_received` timestamp in place of `endpoint_detected` and `final_transcript`.

**Requirement 2.3:** The browser client SHALL capture client-side timestamps (`playback_started`, `playback_ended`) and send them to the server, which SHALL merge them into the turn record. Client and server clocks SHALL NOT be mixed to compute intervals; each side computes its own intervals and both raw values are stored.

**Requirement 2.4:** Timestamps SHALL be captured even when a turn is interrupted or cancelled; the record SHALL be marked with a `status` field (`completed` / `interrupted` / `error`).

### FR-3: Derived metrics

**Requirement 3.1:** The system SHALL compute derived latency metrics per turn:
- `stt_delay` = `final_transcript` − `endpoint_detected` (0 for text turns)
- `llm_time_to_first_token` = `llm_first_token` − `llm_request_sent`
- `llm_total` = `llm_last_token` − `llm_request_sent`
- `tts_first_audio` = `first_tts_chunk` − `llm_first_token`
- `tts_total` = `last_tts_chunk` − `llm_first_token`
- `end_to_end` = `first_tts_chunk` − `endpoint_detected` (or `user_text_received`)

**Requirement 3.2:** The system SHALL compute per-session summary statistics (count, mean, median, p95, min, max) for each derived metric.

**Requirement 3.3:** Metric computation SHALL tolerate missing timestamps (e.g. interrupted turns) by marking the affected metrics as null rather than failing.

### FR-4: Logging and persistence

**Requirement 4.1:** The server SHALL write one JSONL file per session under `logs/` (e.g. `logs/session_<UTC timestamp>.jsonl`), one line per turn record containing: turn ID, session ID, trigger type, timestamps, derived metrics, status, user text, and agent text.

**Requirement 4.2:** The server SHALL emit a concise per-turn latency line to the console (e.g. `turn 7: e2e 843ms | ttfb 312ms | tts 210ms`).

**Requirement 4.3:** On session end, the server SHALL write a session summary JSON file (per Requirement 3.2) alongside the JSONL.

**Requirement 4.4:** Logging failures SHALL never crash or block the audio/LLM pipeline.

### FR-5: Non-intrusiveness

**Requirement 5.1:** Timestamp capture and logging SHALL be asynchronous (fire-and-forget or background task) so the audio path never awaits disk I/O.

**Requirement 5.2:** The feature SHALL add no more than 2 ms of processing per pipeline stage under normal operation.

**Requirement 5.3:** The instrumentation SHALL be disable-able via an environment variable (e.g. `INSTRUMENTATION_ENABLED=false`) with zero logging side effects when disabled.

### NFR-6: Schema versioning

**Requirement 6.1:** The log schema SHALL include a `schema_version` field so later study tooling can migrate.

**Requirement 6.2:** All new code SHALL follow the existing project layout conventions (a new module such as `metrics.py` is allowed).

# Requirements Document

## Introduction

Three latency follow-ups identified from the first measured session: (1) replace Edge-TTS with a streaming TTS to cut the ~950 ms time-to-first-audio, (2) tune Deepgram endpointing to reduce turn fragmentation, (3) fix the stt_delay instrumentation so the endpointing window is measured.

## Glossary

- **TTFB:** time to first audio byte.
- **Endpointing:** Deepgram silence threshold (ms) that ends an utterance.
- **Aura-2:** Deepgram streaming TTS, uses the existing DEEPGRAM_API_KEY.

## Requirements

### FR-1: Streaming TTS

**Requirement 1.1:** The system SHALL replace Edge-TTS with Deepgram Aura-2 WebSocket streaming TTS as the default TTS, using the existing DEEPGRAM_API_KEY.
**Requirement 1.2:** TTS audio SHALL be sent to the client as it is received (chunked), not after a full sentence buffer completes.
**Requirement 1.3:** The system SHALL keep Edge-TTS as a selectable fallback via a TTS_PROVIDER environment variable (deepgram default, edge fallback).
**Requirement 1.4:** A TTS failure SHALL fall back automatically to the other provider and log the fallback to console.

### FR-2: Endpointing tuning

**Requirement 2.1:** The Deepgram endpointing value SHALL be configurable via an ENDPOINTING_MS environment variable, default 600.
**Requirement 2.2:** The value used SHALL be recorded in the session summary JSON for experiment comparison.

### FR-3: stt_delay measurement fix

**Requirement 3.1:** The server SHALL stamp last_audio_packet_sent when forwarding the final mic audio chunk before speech_final, so stt_delay = final_transcript minus last_audio_packet_sent measures the Deepgram finalization window.
**Requirement 3.2:** The interval SHALL be null-tolerant as before; on text turns it remains 0.
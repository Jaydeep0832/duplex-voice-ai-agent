# Design Document

## Overview

Three surgical changes to the measured voice pipeline: TTS provider swap to streaming, endpointing configurability, and an stt_delay upstream stamp.

## Architecture

TTS: speak_sentence gains provider dispatch; the Deepgram Aura-2 path streams audio chunks to the client as base64 frames as received, with edge-tts retained behind a switch and automatic fallback. Endpointing: ENDPOINTING_MS env var read at startup, injected into the Deepgram STT URL, recorded in the summary. stt_delay: the client audio forwarding loop stamps last_audio_packet_sent on the current voice turn timer.

## Components and Interfaces

speak_sentence(sentence, timer) dispatches on TTS_PROVIDER: deepgram (Aura-2 streaming) or edge (batch, current behavior). SessionMetrics.write_summary gains a config block. TurnTimer gains the last_audio_packet_sent mark key. No schema bump; the new timestamp key is additive.

## Data Models

New timestamp key last_audio_packet_sent in timestamps_server. Summary JSON gains: config: {endpointing_ms, tts_provider, llm_model}.

## Correctness Properties

### Property 1: No regression in audio path

Streaming TTS chunking SHALL NOT reorder or drop audio; playback queue semantics unchanged.

**Validates: Requirements 1.2, 1.4**

### Property 2: Fallback safety

If the primary TTS errors, the sentence SHALL be synthesized by the fallback provider or the error logged; the turn SHALL never crash the pipeline.

**Validates: Requirements 1.4, 1.1**

## Error handling

All TTS network errors caught, logged, fallback attempted; agent_done always sent.

## Testing strategy

Compile and import checks, unit-test provider fallback selection logic where separable, then a user-run live session comparing logs before and after.
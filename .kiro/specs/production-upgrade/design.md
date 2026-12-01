# Design Document

## Overview

The upgrade hardens turn control (barge-in, sequential playback) and adds two differentiators: an LLM-based semantic end-of-turn gate on the Deepgram endpoint, and a backchannel engine driven by the same incompleteness signal. A new module `turn_control.py` hosts the EoT classifier and backchannel state; the UI is redesigned with an animated orb and live latency chips.

## Architecture

```
Browser mic (16k PCM) ──> Deepgram STT ──interim/final──> server
                                                       │
                                          speech_final ─> [EoT classifier (Groq, ~5 tokens)]
                                                       │ complete?                incomplete?
                                                       ▼                            │
                                              dispatch LLM turn            hold + accumulate + backchannel cue
                                                       │                            (grace 4s -> respond)
                                        Groq LLM stream ──> Aura-2 TTS ──tagged chunks──> browser queue (FIFO, turn_id-gated)
                                                       
Barge-in: mic energy during playback OR interim transcript ──interrupt──> flush queue, cancel task, drop TTS socket, mark turn
```

## Components and Interfaces

### turn_control.py (new module)

```python
async def classify_end_of_turn(text, history) -> tuple[str, int]
    # returns ("complete"|"incomplete", latency_ms); EOT_ENABLED=false returns ("complete", 0)
class BackchannelEngine:
    def __init__(...); async def prewarm(voices)      # synthesize and cache cues at session start
    def should_cue(self, silence_ms) -> bool         # gating: incomplete + silence + rate limit
    def next_cue(self) -> bytes                       # rotating cue PCM (WAV-wrapped)
    def record(self)
```

Classifier prompt: system "You judge whether a spoken utterance is complete..." user: transcript + last agent reply. Model: same Groq model, max_tokens 5, temperature 0. Cache last N decisions.

### Server pipeline changes (voice_agent.py)

- On speech_final: run classifier. Complete: existing flow. Incomplete: set `holding=True`, keep accumulating, arm grace timer (asyncio task, 4 s) that dispatches if no more speech; emit backchannel per FR-4.2 rules; a subsequent speech_final re-runs classification with the fuller transcript.
- Every audio message gains `"turn_id"` and `"kind": "speech"|"backchannel"`.
- Interrupt handling: single `abort_turn(reason)` helper: cancel LLM task, close TTS socket (drop, not reuse), mark turn interrupted, increment barge-in counter, notify client `{"type":"turn_aborted","turn_id":...}`.
- Barge-in server-side trigger: any STT interim transcript while a turn is active OR client `interrupt` message.
- After agent_done: send `{"type":"turn_latency","turn_id":...,"e2e":...,"ttfb":...,"tts_first":...,"eot":...,"eot_ms":...}` to the client for the UI chips.
- Backchannel cues prewarmed once at startup (module-level cache shared across sessions; synthesize with Aura-2, cache WAV bytes).

### Client changes (embedded HTML)

- Mic-energy barge-in: in the visualizer loop, if playback active and mic RMS energy exceeds threshold for 200 ms, call `interruptPlayback()` and send `interrupt`.
- Audio queue: per-chunk `{data, turn_id, kind}`; FIFO; on `turn_aborted` or `user_final`, flush chunks whose turn_id is stale; backchannel plays only if no speech playing, flushed on any speech.
- UI redesign: dark glass aesthetic, central animated orb (CSS keyframes: listening pulse, thinking shimmer, speaking waveform ring), latency chips row, turn counter, barge-in flash indicator, chat transcript preserved as a collapsible side panel. Single page, no build tooling, Google Fonts allowed.

## Data Models

Turn record v2 adds: `"eot_decision"`, `"eot_latency_ms"`, `"backchannel_played"` (bool), `"barge_in"` (bool). Session summary v2 adds: `"backchannel_count"`, `"barge_in_count"`, plus config block keys EOT_ENABLED, BACKCHANNEL_ENABLED. metrics.py bumps SCHEMA_VERSION to 2 with backward-tolerant reading (missing keys default null/false).

## Correctness Properties

### Property 1: No stale audio

After a barge-in or turn switch, zero audio chunks from the previous turn may reach the speaker; the client gate drops them and the server drops the TTS socket.

**Validates: Requirements 1.2, 1.3, 2.2**

### Property 2: No false turn while holding

While holding for completeness (incomplete EoT), the agent must not dispatch an LLM turn, and must dispatch within the grace window if the user stays silent.

**Validates: Requirements 3.2, 3.4**

### Property 3: Backchannel never overlaps speech

A backchannel cue is only scheduled when no speech audio is queued or playing, and is flushed if speech starts.

**Validates: Requirements 4.3, 2.1**

## Error handling

Classifier failure => treat as complete (never blocks conversation) and log. Backchannel synthesis failure => disable for the session. All new paths wrapped like existing metrics (never break the audio path).

## Testing strategy

Unit: classifier parsing, holding state machine transitions, grace timer, backchannel gating (rate/silence), queue flush logic. Integration: simulated mic (synthesized speech) session covering: normal turn, incomplete-then-complete turn with backchannel, barge-in mid-speech. Manual: user run with the new UI.
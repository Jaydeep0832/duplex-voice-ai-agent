# Requirements Document

## Introduction

Production upgrade of the voice agent: true barge-in (immediate halt of generation and playback when the user speaks over the agent), non-overlapping sequential playback, two architectural differentiators (semantic end-of-turn detection, backchannel engine), and a modern UI. Reference: the ai-system-design-guide realtime voice agents chapter (cascaded pipeline, turn detection and barge-in, latency budgets) and Deepgram's voice agent architecture guide.

## Glossary

- **Barge-in:** user speech while the agent is speaking; agent must stop immediately.
- **Semantic end-of-turn (EoT):** an LLM-based judgment of whether the user's utterance is complete, replacing reliance on fixed endpointing alone.
- **Backchannel:** short acknowledgment cue (mm-hm, right) played while the user is still speaking.
- **Turn audio tagging:** every audio chunk carries turn_id so stale audio can be flushed on turn switch.

## Requirements

### FR-1: Barge-in

**Requirement 1.1:** While agent audio is playing, user speech (mic energy above threshold for ~200 ms, or any STT interim transcript) SHALL stop playback within 300 ms: the browser clears its queue and notifies the server.
**Requirement 1.2:** On barge-in the server SHALL cancel in-flight LLM generation, drop in-flight TTS audio, and close/drop the TTS socket turn, so no stale audio plays.
**Requirement 1.3:** All audio chunks SHALL carry turn_id; the client SHALL discard chunks whose turn_id is not the current turn.
**Requirement 1.4:** Barge-in count SHALL be logged per turn and session.

### FR-2: Sequential non-overlapping playback

**Requirement 2.1:** Sentence audio SHALL play strictly in order (FIFO) and never overlap; the next sentence starts only when the previous finished.
**Requirement 2.2:** On a new turn, any queued-but-unplayed audio from the previous turn SHALL be flushed before new audio plays.

### FR-3: Semantic end-of-turn detection (differentiator 1)

**Requirement 3.1:** When Deepgram signals speech_final, the accumulated transcript SHALL be classified by a fast LLM call (complete / incomplete) before the response turn is dispatched.
**Requirement 3.2:** If incomplete: the agent SHALL NOT respond; it SHALL keep accumulating user speech and SHALL optionally emit a backchannel (FR-4). If no further speech arrives within a grace window (default 4 s), the agent SHALL respond anyway.
**Requirement 3.3:** If complete: respond immediately (existing pipeline).
**Requirement 3.4:** The classifier decision and its latency SHALL be logged per turn (new EoT metrics: eot_decision, eot_latency_ms).
**Requirement 3.5:** The classifier SHALL be bypassable via env (EOT_ENABLED=false) for A/B comparison.

### FR-4: Backchannel engine (differentiator 2)

**Requirement 4.1:** The system SHALL pre-synthesize and cache a small set of backchannel cues (mm-hm, right, yeah) at server startup.
**Requirement 4.2:** A backchannel cue SHALL play when: EoT classified the utterance incomplete AND the user has been silent for ~800 ms AND no backchannel was played in the last 8 s.
**Requirement 4.3:** Backchannel audio SHALL use the same playback path, tagged as type backchannel, and SHALL be flushed if the agent starts speaking.
**Requirement 4.4:** Backchannel count SHALL be logged per session.

### FR-5: Modern UI

**Requirement 5.1:** Redesigned interface: animated voice orb with listening / thinking / speaking states, live latency chips (e2e, TTFB, TTS ms) updated per turn from server metrics messages, barge-in indicator, session turn count.
**Requirement 5.2:** The UI SHALL remain responsive (mobile-friendly, single page, no build tooling).
**Requirement 5.3:** A new `turn_latency` server message (or reuse existing console data) SHALL feed the latency chips.

### FR-6: Schema and config

**Requirement 6.1:** Log schema SHALL move to version 2 adding: eot_decision, eot_latency_ms, backchannel_played, barge_in (bool per turn), barge_in_count and backchannel_count (session summary).
**Requirement 6.2:** New env knobs: EOT_ENABLED (true), EOT_GRACE_MS (4000), BACKCHANNEL_ENABLED (true), BACKCHANNEL_MIN_GAP_MS (8000), BARGEIN_ENERGY_THRESHOLD (configurable client-side constant).
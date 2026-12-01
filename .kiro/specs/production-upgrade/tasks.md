# Implementation Plan: Production Upgrade

## Overview

Turn-control hardening (barge-in, sequential playback), semantic end-of-turn classifier, backchannel engine, modern UI. Six tasks, sequential where they touch voice_agent.py.

## Tasks

- [x] 1. **Schema v2 + metrics extensions.** metrics.py: SCHEMA_VERSION 2; new turn fields eot_decision, eot_latency_ms, backchannel_played, barge_in; session summary adds backchannel_count, barge_in_count; new config keys EOT_ENABLED/BACKCHANNEL_ENABLED; backward-tolerant defaults for missing fields. Unit tests updated/added.
- [x] 2. **turn_control.py: EoT classifier + backchannel engine.** classify_end_of_turn(text, history) via Groq (max_tokens 5, temperature 0, strict output parsing complete/incomplete, EOT_ENABLED bypass), returns (decision, latency_ms), failures => complete. BackchannelEngine: prewarm synthesizes and caches cues (mm-hm, right, yeah) as WAV bytes via Aura-2 at first use, should_cue gating (incomplete + silence >= BACKCHANNEL_MIN_SILENCE_MS + last-cue gap >= BACKCHANNEL_MIN_GAP_MS), next_cue rotation, rate limiting. Unit tests with mocked Groq.
- [x] 3. **Server: holding state machine + abort_turn.** voice_agent.py: on speech_final, run classifier; complete dispatches (existing flow); incomplete sets holding state (keep accumulating, re-classify on next speech_final), arms grace timer (EOT_GRACE_MS) that dispatches if no new speech; abort_turn(reason) helper cancels LLM task, drops TTS socket, marks turn interrupted, counts barge-in; server-side barge-in trigger on interim transcript during active turn; every audio chunk tagged {turn_id, kind}; backchannel cue emission per gating rules; turn_latency message after agent_done. All new env knobs read.
- [x] 4. **Client: tagged queue, energy barge-in, flush logic.** Embedded JS: audio queue entries carry turn_id/kind; FIFO strict order; on user_final/turn_aborted flush stale turn chunks; mic-energy barge-in in visualizer loop (RMS threshold, 200 ms sustain) while playing; backchannel plays only when queue idle, flushed on speech; send interrupt on barge-in; handle turn_latency message (store for UI).
- [x] 5. **Modern UI redesign.** Redesign embedded HTML: dark glass aesthetic, central animated orb with listening/thinking/speaking states (CSS keyframes), latency chips (e2e/TTFB/TTS/EoT ms) fed by turn_latency, turn counter, barge-in flash, collapsible transcript, mobile responsive, no build tooling. Preserve all functionality (text input, visualizer metrics).
- [x] 6. **Tests + integration verification.** Full pytest suite green; py_compile/import checks; simulated-mic integration test (synthesized speech): normal turn, incomplete-then-complete turn (verify hold + backchannel + eventual response), barge-in mid-speech (verify abort, no stale audio, turn logged interrupted with barge_in=true); server start/stop clean. Report turn-control behaviors verified.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2"] },
    { "id": 2, "tasks": ["3"] },
    { "id": 3, "tasks": ["4"] },
    { "id": 4, "tasks": ["5"] },
    { "id": 5, "tasks": ["6"] }
  ]
}
```

- Task 1 first (schema all later tasks write).
- Task 2 standalone module, then Task 3 wires both into the server.
- Tasks 4 and 5 both edit the embedded client; sequential.
- Task 6 last.

## Notes

- Reference guides: ai-system-design-guide realtime voice agents chapter; Deepgram voice agent architecture guide.
- Do not regress the latency instrumentation; all new timings (eot_latency_ms) flow into the same JSONL.
- Keep .env additions appended, existing keys untouched.
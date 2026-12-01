# Implementation Plan: Latency Instrumentation Layer

## Overview

Implements the per-stage latency timing layer defined in the requirements and design documents: a new `metrics.py` module, pipeline hooks in `voice_agent.py`, client-side timestamp reporting in the browser UI, and tests.

## Tasks

- [x] 1. **Implement metrics.py core.** Create `metrics.py` with `TurnTimer` (`mark(key)` storing `time.monotonic()` plus UTC wall clock; `to_dict()` producing the schema_version 1 record with null-tolerant intervals) and `SessionMetrics` (session ID, `logs/session_<UTC>.jsonl` naming, `start_turn(trigger)`, `finish_turn(timer, user_text, agent_text, status)`, async `log()` via `run_in_executor`, `write_summary()` with count/mean/median/p95/min/max over completed turns, `console_line()`). Add `INSTRUMENTATION_ENABLED` env gate making all public methods no-ops when false. Wrap all public methods with exception handling that logs once to stderr and never raises.

- [x] 2. **Wire hooks into voice_agent.py pipeline.** Instantiate `SessionMetrics` per WebSocket connection; pass a `timer` into `handle_user_utterance`. Add hook calls at every design-table boundary: endpoint_detected and final_transcript (Deepgram receive path), llm_request_sent/llm_first_token/llm_last_token (in `handle_user_utterance`), first_tts_chunk/last_tts_chunk (in `speak_sentence` via the `timer` parameter). Handle text-mode turns with `start_turn("text")` and `mark("user_text_received")` in the `user_text` branch. On interruption/task cancellation call `finish_turn(...)` with status interrupted; on `agent_done` with status completed. Call `write_summary()` in the WebSocket `finally` block.

- [x] 3. **Client-side timestamps and reporting.** In `HTML_UI` JS: record turn start reference (user final message received or Enter pressed), `playback_started` (first `playNextAudio` of the turn), `playback_ended` (queue drained after `agent_done`). Compute `perceived_response` from client-only timestamps. Send `{type: "turn_metrics", turn_id, playback_started, playback_ended, perceived_response_ms}`; handle it server-side in the text-message branch, merging by turn_id into the logged record.

- [x] 4. **Tests and verification.** Write pytest unit tests for `TurnTimer` (mark/to_dict, null tolerance) and `SessionMetrics` (summary stats, no-op mode, exception swallow), no network. Run the suite and confirm all tests pass. Smoke test: start the server, perform one voice turn and one text turn, verify `logs/` JSONL interval math and the summary JSON; verify the server still runs with `INSTRUMENTATION_ENABLED=false`.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2"] },
    { "id": 2, "tasks": ["3"] },
    { "id": 3, "tasks": ["4"] }
  ]
}
```

- Task 1 (metrics.py core) runs first; Tasks 2 and 4 depend on it.
- Task 2 (pipeline hooks) runs after Task 1; Task 3 (client reporting) depends on Task 2 being in place.
- Task 3 runs in wave 3.
- Task 4 (tests and verification) runs last, over the complete implementation.

## Notes

- Follow NFR-1: client and server clocks are never mixed; each side computes its own intervals.
- Follow the turn record schema (schema_version 1) exactly as defined in design.md.
- Logging must never block or crash the audio path (Requirements 4.4, 5.1).
# Design Document — Latency Instrumentation Layer

## Overview

A per-stage timing layer for the voice agent pipeline in `voice_agent.py`. A new server module `metrics.py` owns turn records, derived metrics, and persistence. The browser client gains timestamp capture and a small report message. The WebSocket pipeline gains non-blocking hook calls at each boundary.

## Goals

- Capture server-side and client-side timestamps per turn without blocking the audio path.
- Persist one JSONL file per session plus a summary JSON, under `logs/`.
- Provide live per-turn console output.

## Non-Goals

- Audio recording, transcripts beyond turn records, test harness, provider abstraction (later increments).

## Architecture

```
Browser (client timestamps)                    Server
  playback_started/playback_ended  ──ws msg──>  voice_agent.py hooks
                                               voice_agent.py ── calls ──> metrics.py (async, fire-and-forget)
                                                                          │
                                                                          v
                                                               logs/session_*.jsonl
                                                               logs/session_*_summary.json
```

## Components and Interfaces

Server module metrics.py exposes two classes:

### metrics.py interface

```python
class TurnTimer:
    # One instance per turn. Holds timestamps dict, user/agent text, status.
    def mark(self, key: str) -> None          # stamp monotonic + UTC wall clock
    def to_dict(self) -> dict                 # schema_version, ids, timestamps, metrics

class SessionMetrics:
    # One instance per WebSocket connection.
    def start_turn(self, trigger: str) -> TurnTimer
    def finish_turn(self, timer: TurnTimer, user_text, agent_text, status) -> None
    async def log(self, record: dict) -> None        # JSONL append via run_in_executor
    async def write_summary(self) -> None             # stats + close
    def console_line(self, timer: TurnTimer) -> None  # e.g. "turn 3: e2e 843ms | ttfb 312ms"
```

- Clock: `time.monotonic()` for intervals, `datetime.utcnow()` wall clock stored alongside.
- All file I/O through `loop.run_in_executor` or a background thread; hook calls never awaited on the audio path.
- `INSTRUMENTATION_ENABLED` env var (default true) gates everything; when false, hooks are no-ops.

## Data Models

```json
{
  "schema_version": 1,
  "session_id": "...", "turn_id": 3, "trigger": "voice|text", "status": "completed",
  "timestamps_server": {"endpoint_detected": 0.0, "final_transcript": 0.0,
    "llm_request_sent": 0.0, "llm_first_token": 0.0, "llm_last_token": 0.0,
    "first_tts_chunk": 0.0, "last_tts_chunk": 0.0},
  "timestamps_client": {"playback_started": 0.0, "playback_ended": 0.0},
  "intervals_server_ms": {"stt_delay": 0, "llm_time_to_first_token": 0,
    "llm_total": 0, "tts_first_audio": 0, "tts_total": 0, "end_to_end": 0},
  "intervals_client_ms": {"perceived_response": 0},
  "user_text": "...", "agent_text": "..."
}
```

Client/server timestamps are recorded separately; each side's intervals are computed from that side's values only (per NFR-1). The server cannot compute `perceived_response` itself, so it stores the client-computed value.

## Hook placement in voice_agent.py (interfaces to pipeline)

| Pipeline point | Hook call |
|---|---|
| Deepgram `speech_final` received | `timer.mark("endpoint_detected")` |
| Final text assembled (before dispatch) | `timer.mark("final_transcript")` |
| Just before `groq_client.chat.completions.create` | `timer.mark("llm_request_sent")` + `timer = session.start_turn("voice")` |
| First streamed token | `timer.mark("llm_first_token")` |
| Stream loop ends | `timer.mark("llm_last_token")` |
| First Edge-TTS audio byte | `timer.mark("first_tts_chunk")` |
| Last TTS chunk sent | `timer.mark("last_tts_chunk")` |
| After `agent_done` sent | `session.finish_turn(...)` status completed |
| Text-mode `user_text` received | `start_turn("text")`, `mark("user_text_received")` |
| Task cancelled (barge-in) | `session.finish_turn(...)` status interrupted |

`speak_sentence` gets an optional `timer` parameter so first/last TTS chunk marks land there.

## Client-side changes (in HTML_UI JS)

- Track `turnPlaybackStart` when the first audio chunk of a turn begins playing (`playNextAudio` start).
- Track `playback_ended` when the queue drains (`agent_done` + queue empty).
- Compute `perceived_response = playback_started − (time user final message received or Enter pressed)`, client-side only.
- Send `{type: "turn_metrics", turn_id, playback_started, playback_ended, perceived_response}` when the turn's audio finishes.
- Server matches by turn_id and merges into the already-logged record (re-write of that JSONL line) or appends an update line.

## Message protocol additions (interface)

- Client → server: `{ "type": "turn_metrics", ... }` handled in the text-message branch of the WebSocket loop; ignored when instrumentation disabled.

## Derived metrics and statistics

- Per-turn intervals computed in `TurnTimer.to_dict()` from monotonic stamps; missing stamps yield null.
- Summary: count, mean, median, p95, min, max per interval, over completed turns only, written at disconnect.

## Correctness Properties

### Property 1: Null tolerance

An interval is computed only when both of its boundary timestamps are present; otherwise it is null (Requirement 3.3).

**Validates: Requirements 3.3**

### Property 2: Clock separation

Client-side intervals are computed from client timestamps only, and server-side intervals from server timestamps only (NFR-1).

**Validates: Requirements 2.3**

### Property 3: Single record per turn

Each turn produces exactly one primary JSONL record; a client metrics report either amends that record or appends an update keyed by turn_id, never duplicates a primary record.

**Validates: Requirements 4.1, 3.1**

### Property 4: Interrupted turns always logged

Every interrupted or errored turn yields a record with status interrupted/error and nulls where stamps are missing, never a missing record.

**Validates: Requirements 2.4, 4.1**

**Validates: Requirements 3.3, 2.4, 4.1**

## Error handling

- All metrics.py public methods are wrapped so exceptions are caught, logged once to stderr, and never propagate into the pipeline (Requirement 4.4).
- JSONL append uses append mode with per-line flush.

## Testing strategy

- Unit-test `metrics.py` (TurnTimer marks, interval math, null tolerance, summary stats) with plain pytest, no network.
- Manual smoke test: run server, do one voice turn and one text turn, interrupt one turn; inspect `logs/*.jsonl` and summary; verify interruption produces an `interrupted` record with nulls, not a crash.

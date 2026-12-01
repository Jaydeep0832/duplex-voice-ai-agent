# Implementation Plan: Latency Fixes

## Overview

Streaming TTS swap, endpointing configurability, and the stt_delay measurement fix, in that order.

## Tasks

- [x] 1. **Swap Edge-TTS for Deepgram Aura-2 streaming TTS.** Implement TTS_PROVIDER env switch (deepgram default, edge fallback) in voice_agent.py; stream Aura-2 audio chunks to the client as received (base64 frames); automatic fallback to edge-tts on failure with console log; keep first_tts_chunk/last_tts_chunk marks working for the streaming path (first audio chunk received from Aura-2 marks first_tts_chunk).
- [x] 2. **Configurable endpointing.** Read ENDPOINTING_MS (default 600) from env, inject into the Deepgram STT URL; record endpointing_ms, tts_provider, and llm model in the session summary JSON config block (extend SessionMetrics).
- [x] 3. **Fix stt_delay measurement.** Stamp last_audio_packet_sent on the current voice turn timer in the mic audio forwarding loop; compute stt_delay as final_transcript minus last_audio_packet_sent (null-tolerant; 0 for text turns); verify with py_compile and unit tests still passing.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2"] },
    { "id": 2, "tasks": ["3"] }
  ]
}
```

- All three tasks modify voice_agent.py, so they run sequentially to avoid edit conflicts.
- Task 3 depends on Task 2 summary-config extension for verification context.

## Notes

- The old session logs are the baseline; do not delete them.
- After Task 3, restart the server and have the user rerun the same test sentences for the A/B comparison.
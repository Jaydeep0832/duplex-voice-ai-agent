"""Latency instrumentation core for the voice agent.

TurnTimer records timestamps at pipeline boundaries; SessionMetrics owns
per-session turn records, JSONL persistence, and summary statistics.

Design: .kiro/specs/latency-instrumentation/design.md
Stdlib only. All public methods swallow exceptions (Req 4.4) and are
no-ops when INSTRUMENTATION_ENABLED is false (Req 5.3).
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone

INSTRUMENTATION_ENABLED = os.environ.get("INSTRUMENTATION_ENABLED", "true").lower() not in (
    "0",
    "false",
    "no",
    "off",
)

SCHEMA_VERSION = 2

INTERVAL_DEFS = {
    # name: (end_key, start_key)
    "stt_delay": ("final_transcript", "last_audio_packet_sent"),  # fallback: endpoint_detected
    "llm_time_to_first_token": ("llm_first_token", "llm_request_sent"),
    "llm_total": ("llm_last_token", "llm_request_sent"),
    "tts_first_audio": ("first_tts_chunk", "llm_first_token"),
    "tts_total": ("last_tts_chunk", "llm_first_token"),
    "end_to_end": ("first_tts_chunk", "endpoint_detected"),  # start overridden for text turns
}

INTERVAL_ORDER = (
    "stt_delay",
    "llm_time_to_first_token",
    "llm_total",
    "tts_first_audio",
    "tts_total",
    "end_to_end",
)


def _utcnow_iso_ms() -> str:
    dt = datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def _diff_ms(end: float, start: float) -> int:
    return int(round((end - start) * 1000.0))


def _safe(func):
    """Decorator: catch exceptions, log once to stderr, never raise."""
    error_flag = "_metrics_error_logged"

    def wrapper(*args, **kwargs):
        if not INSTRUMENTATION_ENABLED:
            return None
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - Req 4.4: never propagate
            if not wrapper.__dict__.get(error_flag):
                sys.stderr.write(f"[metrics] error in {func.__name__}: {exc!r}\n")
                sys.stderr.flush()
                wrapper.__dict__[error_flag] = True
            return None

    wrapper.__name__ = getattr(func, "__name__", "wrapped")
    return wrapper


class _NullTimer:
    """No-op stand-in used when instrumentation is disabled."""

    session_id = ""
    turn_id = 0
    trigger = ""
    status = "disabled"
    user_text = ""
    agent_text = ""
    client_timestamps = {}
    client_intervals = {}

    def mark(self, key: str) -> None:
        pass

    eot_decision = None
    eot_latency_ms = None
    backchannel_played = False
    barge_in = False

    def set_stamp(self, key: str, monotonic_ts: float) -> None:
        pass

    def to_dict(self) -> dict:
        return {}


class TurnTimer:
    """One instance per turn. Holds timestamps and derived intervals."""

    def __init__(self, session_id: str, turn_id: int, trigger: str):
        self.session_id = session_id
        self.turn_id = turn_id
        self.trigger = trigger
        self.status = "in_progress"
        self.user_text = ""
        self.agent_text = ""
        # Schema v2 fields (production-upgrade FR-6). Plain attributes set
        # by the pipeline (e.g. timer.eot_decision = "incomplete");
        # to_dict() reads them with getattr defaults so v1-style timers
        # (and code that never sets them) still serialize cleanly.
        self.eot_decision = None
        self.eot_latency_ms = None
        self.backchannel_played = False
        self.barge_in = False
        self.client_timestamps: dict = {}
        self.client_intervals: dict = {}
        self._monotonic: dict[str, float] = {}
        self._utc: dict[str, str] = {}

    @_safe
    def mark(self, key: str) -> None:
        """Record time.monotonic() plus UTC wall clock under `key`."""
        self._monotonic[key] = time.monotonic()
        self._utc[key] = _utcnow_iso_ms()

    @_safe
    def set_stamp(self, key: str, monotonic_ts: float) -> None:
        """Record a previously captured monotonic timestamp under `key`.

        Used when the event happened before this timer existed (e.g.
        last_audio_packet_sent captured in the mic loop, injected when the
        voice turn starts). UTC wall clock is stamped now.
        """
        self._monotonic[key] = float(monotonic_ts)
        self._utc[key] = _utcnow_iso_ms()

    def _interval(self, end_key: str, start_key: str):
        end = self._monotonic.get(end_key)
        start = self._monotonic.get(start_key)
        if end is None or start is None:
            return None
        return _diff_ms(end, start)

    @_safe
    def to_dict(self) -> dict:
        """Schema_version 2 turn record per design.md Data Models.

        v2 adds top-level eot_decision, eot_latency_ms, backchannel_played,
        barge_in. Values are read with getattr defaults so timers missing
        these attributes (v1 shape) serialize as null/false.
        """
        is_text_turn = self.trigger == "text"
        if is_text_turn:
            stt_delay = 0
            e2e_start = "user_text_received"
        else:
            # Prefer the real finalization window: last mic audio forwarded
            # -> Deepgram final transcript. Fall back to the old
            # endpoint_detected-based pair for backward compatibility.
            stt_delay = self._interval("final_transcript", "last_audio_packet_sent")
            if stt_delay is None:
                stt_delay = self._interval("final_transcript", "endpoint_detected")
            e2e_start = "endpoint_detected"

        intervals = {
            "stt_delay": stt_delay,
            "llm_time_to_first_token": self._interval("llm_first_token", "llm_request_sent"),
            "llm_total": self._interval("llm_last_token", "llm_request_sent"),
            "tts_first_audio": self._interval("first_tts_chunk", "llm_first_token"),
            "tts_total": self._interval("last_tts_chunk", "llm_first_token"),
            "end_to_end": self._interval("first_tts_chunk", e2e_start),
        }

        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "trigger": self.trigger,
            "status": self.status,
            "timestamps_server": dict(self._monotonic),
            "timestamps_server_utc": dict(self._utc),
            "timestamps_client": dict(self.client_timestamps),
            "intervals_server_ms": intervals,
            "intervals_client_ms": dict(self.client_intervals),
            "user_text": self.user_text,
            "agent_text": self.agent_text,
            "eot_decision": getattr(self, "eot_decision", None),
            "eot_latency_ms": getattr(self, "eot_latency_ms", None),
            "backchannel_played": bool(getattr(self, "backchannel_played", False)),
            "barge_in": bool(getattr(self, "barge_in", False)),
        }


class SessionMetrics:
    """One instance per WebSocket connection."""

    def __init__(self, config: dict | None = None):
        self.session_id = str(uuid.uuid4())
        self._next_turn_id = 0
        self._completed: list[dict] = []
        self._error_logged = False
        self._jsonl = None
        self._jsonl_path = None
        self._summary_path = None
        self._config: dict | None = None
        # Schema v2 session counters (production-upgrade FR-6).
        # Mechanism: the pipeline sets flags on the TurnTimer
        # (timer.backchannel_played = True / timer.barge_in = True);
        # finish_turn() reads them and increments these counters, so both
        # the per-turn record and the session summary stay in sync from a
        # single write. Counting happens on every finish_turn regardless
        # of status, because a barge-in turn is often "interrupted".
        self.backchannel_count = 0
        self.barge_in_count = 0
        self.set_config(config)
        if not INSTRUMENTATION_ENABLED:
            return
        try:
            os.makedirs("logs", exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + self.session_id[:8]
            self._jsonl_path = os.path.join("logs", f"session_{stamp}.jsonl")
            self._summary_path = os.path.join("logs", f"session_{stamp}.json")
            self._jsonl = open(self._jsonl_path, "a", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            self._swallow("init", exc)

    def _swallow(self, where: str, exc: Exception) -> None:
        if not self._error_logged:
            sys.stderr.write(f"[metrics] {where}: {exc!r}\n")
            sys.stderr.flush()
            self._error_logged = True

    def set_config(self, config: dict | None) -> None:
        """Record the run configuration (endpointing_ms, tts, llm) for the summary.

        The summary JSON gains a top-level "config" block when a config dict
        is provided (Req 2.2); with no config the summary is unchanged.
        """
        if config:
            self._config = dict(config)
        else:
            self._config = None

    def start_turn(self, trigger: str) -> TurnTimer:
        if not INSTRUMENTATION_ENABLED:
            return _NullTimer()  # type: ignore[return-value]
        return self._start_turn(trigger)

    @_safe
    def _start_turn(self, trigger: str) -> TurnTimer:
        self._next_turn_id += 1
        return TurnTimer(self.session_id, self._next_turn_id, trigger)

    @_safe
    def finish_turn(self, timer: TurnTimer, user_text: str, agent_text: str, status: str) -> None:
        if timer is None:
            return
        timer.user_text = user_text or ""
        timer.agent_text = agent_text or ""
        timer.status = status
        # v2 counters: driven by timer flags set by the pipeline (see
        # __init__ docstring). getattr defaults keep v1-style timers safe.
        if getattr(timer, "backchannel_played", False):
            self.backchannel_count += 1
        if getattr(timer, "barge_in", False):
            self.barge_in_count += 1
        record = timer.to_dict()
        if record is None:
            return
        if status == "completed":
            self._completed.append(record)
        self._fire_and_forget(self._append_line, record)
        self.console_line(timer)

    async def log(self, record: dict) -> None:
        """Append one JSONL line via run_in_executor (never blocks the loop)."""
        if not INSTRUMENTATION_ENABLED:
            return
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._append_line, record)
        except Exception as exc:  # noqa: BLE001
            self._swallow("log", exc)

    @_safe
    def merge_client_metrics(self, turn_id: int, client_ts: dict, client_intervals: dict) -> None:
        """Merge a client turn_metrics report by turn_id (appends an update line)."""
        for record in self._completed:
            if record.get("turn_id") == turn_id:
                # .get with dict defaults: tolerate v1-shaped records that
                # predate the client-metrics keys (backward-tolerant read).
                record.setdefault("timestamps_client", {}).update(client_ts or {})
                record.setdefault("intervals_client_ms", {}).update(client_intervals or {})
                break
        update = {
            "schema_version": SCHEMA_VERSION,
            "type": "update",
            "session_id": self.session_id,
            "turn_id": turn_id,
            "timestamps_client": client_ts or {},
            "intervals_client_ms": client_intervals or {},
        }
        self._fire_and_forget(self._append_line, update)

    @_safe
    def console_line(self, timer: TurnTimer) -> None:
        record = timer.to_dict()
        if record is None:
            return
        iv = record["intervals_server_ms"]

        def fmt(v):
            return f"{v}ms" if v is not None else "n/a"

        print(
            f"turn {timer.turn_id}: e2e {fmt(iv.get('end_to_end'))}"
            f" | ttfb {fmt(iv.get('llm_time_to_first_token'))}"
            f" | tts {fmt(iv.get('tts_total'))}"
        )

    async def write_summary(self) -> None:
        """Write logs/session_<same>.json with stats per interval over completed turns."""
        if not INSTRUMENTATION_ENABLED:
            return
        try:
            summary = {
                "schema_version": SCHEMA_VERSION,
                "session_id": self.session_id,
                "turn_count_total": self._next_turn_id,
                "turn_count_completed": len(self._completed),
                "backchannel_count": self.backchannel_count,
                "barge_in_count": self.barge_in_count,
                "intervals": {},
            }
            if self._config:
                # Config block flows through unchanged; the pipeline is
                # expected to include EOT_ENABLED and BACKCHANNEL_ENABLED
                # (schema v2). Keys absent from an old config simply do
                # not appear (tolerant read).
                summary["config"] = dict(self._config)
            for name in INTERVAL_ORDER:
                values = [
                    r["intervals_server_ms"][name]
                    for r in self._completed
                    if r.get("intervals_server_ms", {}).get(name) is not None
                ]
                if not values:
                    continue
                p95 = (
                    statistics.quantiles(values, n=20, method="inclusive")[18]
                    if len(values) >= 2
                    else values[0]
                )
                summary["intervals"][name] = {
                    "count": len(values),
                    "mean": round(statistics.fmean(values), 2),
                    "median": round(statistics.median(values), 2),
                    "p95": round(p95, 2),
                    "min": min(values),
                    "max": max(values),
                }
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._write_json, self._summary_path, summary)
        except Exception as exc:  # noqa: BLE001
            self._swallow("write_summary", exc)

    # -- internals, never public ------------------------------------------------

    def _fire_and_forget(self, fn, *args) -> None:
        """Schedule fn off a running event loop; fall back to inline otherwise."""
        try:
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                loop.run_in_executor(None, fn, *args)
                return
        except Exception as exc:  # noqa: BLE001
            self._swallow("fire_and_forget", exc)
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - Req 4.4: never propagate
            self._swallow("append", exc)

    def _append_line(self, record: dict) -> None:
        if not INSTRUMENTATION_ENABLED or self._jsonl is None:
            return
        self._jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._jsonl.flush()

    def _write_json(self, path: str, payload: dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

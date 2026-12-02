"""
batch_transcribe.py
===================
Stage 5 — Offline Batch Re-Transcription
-----------------------------------------
After a call ends, re-process the saved .wav file through
Groq Whisper-Large-v3 (bidirectional, full context) to get
the most accurate transcript for logs, compliance, or training.

Usage:
    python batch_transcribe.py recordings/session_20260101_120000.wav
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from groq import Groq

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
client = Groq(api_key=GROQ_API_KEY)

def batch_transcribe(wav_path: str) -> str:
    """
    Send a saved .wav file to Groq Whisper-Large-v3.
    Returns the high-accuracy transcript string.
    """
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"File not found: {wav_path}")

    print(f"[batch] Transcribing: {wav_path.name}  ({wav_path.stat().st_size // 1024} KB)")
    print("[batch] Sending to Groq whisper-large-v3  (full bidirectional context)...")

    with open(wav_path, "rb") as f:
        transcription = client.audio.transcriptions.create(
            file=(wav_path.name, f.read()),
            model="whisper-large-v3",
            response_format="verbose_json",   # includes word-level timestamps
            language="en",
        )

    transcript_text = transcription.text
    duration_secs   = getattr(transcription, "duration", "?")

    # Save a .txt alongside the wav
    out_txt = wav_path.with_suffix(".txt")
    out_txt.write_text(transcript_text, encoding="utf-8")

    print(f"[batch] ✓ Done — {len(transcript_text)} characters, duration={duration_secs}s")
    print(f"[batch] Transcript saved → {out_txt}")
    print("\n--- TRANSCRIPT ---")
    print(transcript_text)
    print("------------------\n")

    return transcript_text


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # If no argument given, find the most recent recording
        recordings = sorted(Path("recordings").glob("*.wav"))
        if not recordings:
            print("Usage: python batch_transcribe.py <path_to_recording.wav>")
            print("No recordings found in ./recordings/ either.")
            sys.exit(1)
        wav = str(recordings[-1])
        print(f"[batch] No file given — using most recent: {wav}")
    else:
        wav = sys.argv[1]

    batch_transcribe(wav)


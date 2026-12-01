"""
list_tts_voices.py
==================
Helper script – lists all available Edge-TTS voices.
Run once to pick your preferred voice and paste it into voice_agent.py.

Usage:
    python list_tts_voices.py
    python list_tts_voices.py en      ← filter by language prefix
"""

import asyncio
import sys
import edge_tts

async def main():
    lang_filter = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    voices = await edge_tts.list_voices()

    print(f"{'ShortName':<40}  {'Gender':<8}  Locale")
    print("-" * 70)
    for v in voices:
        if lang_filter and not v["Locale"].lower().startswith(lang_filter):
            continue
        print(f"{v['ShortName']:<40}  {v['Gender']:<8}  {v['Locale']}")

if __name__ == "__main__":
    asyncio.run(main())


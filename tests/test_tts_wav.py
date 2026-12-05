"""Unit tests for the PCM->WAV wrapping used by the Aura-2 TTS path.

Validates: Requirements 1.1, 1.2 (latency-fixes) — audio frames sent to the
client must be decodable by the browser, i.e. each chunk is a complete WAV.
"""

import io
import struct
import wave

import voice_agent


def test_wav_header_fields():
    hdr = voice_agent._wav_header(100)
    riff, size, wave_, fmt, fmt_len, audio_fmt, channels, rate, byte_rate, block, bits, data, data_len = (
        struct.unpack("<4sI4s4sIHHIIHH4sI", hdr)
    )
    assert riff == b"RIFF" and wave_ == b"WAVE"
    assert size == 36 + 100
    assert audio_fmt == 1 and channels == 1  # PCM, mono
    assert rate == voice_agent.TTS_SAMPLE_RATE == 24000
    assert byte_rate == 24000 * 2
    assert block == 2 and bits == 16
    assert data == b"data" and data_len == 100


def test_wrap_pcm_as_wav_decodable():
    # 1 second of silence, 16-bit mono 24 kHz
    pcm = b"\x00\x00" * 24000
    wav = voice_agent.wrap_pcm_as_wav(pcm)
    assert len(wav) == 44 + len(pcm)
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        assert w.getnframes() == 24000


def test_wrap_empty_pcm_is_valid_empty_wav():
    wav = voice_agent.wrap_pcm_as_wav(b"")
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getnframes() == 0

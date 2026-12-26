"""
Text-to-speech via Microsoft Edge neural voices (edge-tts).
Free, no API key — suitable for local dev and HF Spaces.
"""
import io
import re
from typing import List, Optional, Tuple

import edge_tts

DEFAULT_VOICE = "en-US-AriaNeural"

# Curated voices for UI picker (all free via edge-tts)
VOICE_OPTIONS = [
    {"id": "en-US-AriaNeural", "label": "Aria (US, female)"},
    {"id": "en-US-GuyNeural", "label": "Guy (US, male)"},
    {"id": "en-GB-SoniaNeural", "label": "Sonia (UK, female)"},
    {"id": "en-IN-NeerjaNeural", "label": "Neerja (India, female)"},
    {"id": "en-IN-PrabhatNeural", "label": "Prabhat (India, male)"},
    {"id": "hi-IN-SwaraNeural", "label": "Swara (Hindi, female)"},
    {"id": "hi-IN-MadhurNeural", "label": "Madhur (Hindi, male)"},
]

# Hard cap per TTS request (Edge TTS handles long text but we chunk on client too)
MAX_TTS_CHARS = 500


def strip_for_speech(text: str) -> str:
    """Remove markdown/code so TTS sounds natural."""
    if not text:
        return ""
    t = text
    t = re.sub(r"```[\s\S]*?```", " ", t)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"#{1,6}\s*", "", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"^[-*+]\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:MAX_TTS_CHARS]


def _voice_id(voice: Optional[str]) -> str:
    voice_id = voice or DEFAULT_VOICE
    return voice_id if voice_id in {v["id"] for v in VOICE_OPTIONS} else DEFAULT_VOICE


async def synthesize_speech(text: str, voice: Optional[str] = None) -> bytes:
    """Return MP3 bytes for the given text."""
    data, _words = await synthesize_with_words(text, voice)
    return data


async def synthesize_with_words(
    text: str, voice: Optional[str] = None, rate: str = "+12%"
) -> Tuple[bytes, List[Tuple[str, int, int]]]:
    """MP3 bytes plus when each word is spoken: [(word, start_ms, end_ms)]."""
    clean = strip_for_speech(text)
    if not clean:
        raise ValueError("No speakable text")
    if not re.fullmatch(r"[+-]\d{1,2}%", rate or ""):
        rate = "+12%"

    communicate = edge_tts.Communicate(clean, _voice_id(voice), rate=rate, boundary="WordBoundary")
    buffer = io.BytesIO()
    words = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buffer.write(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            # offset and duration are in 100-nanosecond units
            start = chunk["offset"] // 10_000
            words.append((chunk["text"], int(start), int(start + chunk["duration"] // 10_000)))
    data = buffer.getvalue()
    if not data:
        raise RuntimeError("TTS produced empty audio")
    return data, words

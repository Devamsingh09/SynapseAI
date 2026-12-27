"""
Text-to-speech via Microsoft Edge neural voices (edge-tts).
Free, no API key — suitable for local dev and HF Spaces.
"""
import asyncio
import io
import logging
import re
import time
from typing import Dict, List, Optional, Tuple

import aiohttp
import edge_tts
from edge_tts.exceptions import ConnectionClosedBeforeAudio, IncompleteAudio, NoAudioReceived, WebSocketError

log = logging.getLogger("voice")

# The service sometimes hangs up before sending any audio. Measured on the EC2
# server on 2026-12-26: en-IN-PrabhatNeural and hi-IN-MadhurNeural failed on
# 10-30% of sentences at random, even after edge-tts's own two retries; the
# other voices didn't. edge-tts's default retry waits 1 s, then 2 s (3 s of
# silence before it gives up). Retried faster and once more here: 0.2, 0.4, 0.8 s.
_EDGE_RETRIES = 3
_EDGE_RETRY_DELAY_SEC = 0.2
_CONNECT_TIMEOUT_SEC = 5
_RECEIVE_TIMEOUT_SEC = 10            # per message; edge-tts default is 60
# Failures edge-tts doesn't retry (timeouts, a connection lost midway) get one
# more full attempt. The whole clip is rebuilt, so nothing is duplicated.
_RETRYABLE = (IncompleteAudio, WebSocketError, asyncio.TimeoutError, aiohttp.ClientError)
_RETRY_DELAYS_SEC = (0.2,)
# If one of the unreliable voices still hangs up, the sentence is spoken with
# a voice of the same language and accent instead, and so is everything for
# the next minute, so later sentences don't wait on a failing voice.
_FALLBACK_VOICE = {"en-IN-PrabhatNeural": "en-IN-NeerjaNeural", "hi-IN-MadhurNeural": "hi-IN-SwaraNeural"}
_FALLBACK_FOR_SEC = 60
_voice_down_until: Dict[str, float] = {}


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

    voice_id = _voice_id(voice)
    fallback = _FALLBACK_VOICE.get(voice_id)
    if fallback and time.monotonic() < _voice_down_until.get(voice_id, 0.0):
        return await _synthesize_retrying(clean, fallback, rate)
    try:
        return await _synthesize_retrying(clean, voice_id, rate)
    except ConnectionClosedBeforeAudio:
        if not fallback:
            raise
        _voice_down_until[voice_id] = time.monotonic() + _FALLBACK_FOR_SEC
        log.warning("[tts] %s keeps hanging up; using %s for %d s", voice_id, fallback, _FALLBACK_FOR_SEC)
        return await _synthesize_retrying(clean, fallback, rate)


async def _synthesize_retrying(clean: str, voice_id: str, rate: str) -> Tuple[bytes, List[Tuple[str, int, int]]]:
    for attempt, delay in enumerate(_RETRY_DELAYS_SEC + (None,)):
        try:
            return await _synthesize_once(clean, voice_id, rate)
        except ConnectionClosedBeforeAudio:
            raise                         # edge-tts already retried it
        except _RETRYABLE as e:
            if delay is None:
                raise
            log.warning("[tts] %s with %s (attempt %d), retrying", type(e).__name__, voice_id, attempt + 1)
            await asyncio.sleep(delay)


async def _synthesize_once(clean: str, voice_id: str, rate: str) -> Tuple[bytes, List[Tuple[str, int, int]]]:
    communicate = edge_tts.Communicate(
        clean, voice_id, rate=rate, boundary="WordBoundary",
        connect_timeout=_CONNECT_TIMEOUT_SEC, receive_timeout=_RECEIVE_TIMEOUT_SEC,
        max_retries=_EDGE_RETRIES, retry_delay=_EDGE_RETRY_DELAY_SEC,
    )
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
        raise NoAudioReceived("TTS produced empty audio")
    return data, words

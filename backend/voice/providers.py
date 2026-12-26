"""
The replaceable parts of the voice layer. VoiceSession only talks to these
interfaces; runtime.py wires in the real implementations.
"""
from dataclasses import dataclass, field
from typing import Iterator, Optional, Protocol

import numpy as np


@dataclass
class SpeechAudio:
    audio: bytes
    mime: str = "audio/mpeg"
    # (word, start_ms, end_ms) within `audio`, when the TTS provides them
    words: list = field(default_factory=list)


class STTProvider(Protocol):
    """Turns a user turn into text."""
    name: str
    # True: the browser recognises speech and sends the text (Web Speech API).
    client_side: bool

    async def transcribe(self, audio: np.ndarray) -> Optional[str]:
        """Server-side recognition of a whole turn (None if not supported)."""


class TTSProvider(Protocol):
    async def synthesize(self, text: str, voice: str, rate: str) -> SpeechAudio: ...


class TurnDetector(Protocol):
    def probability(self, audio: np.ndarray) -> float:
        """Blocking. Probability (0–1) that the user has finished their turn."""


class EmotionDetector(Protocol):
    def analyse(self, audio: np.ndarray):
        """Blocking. Returns a SenseVoiceResult-like object."""


class LLMAdapter(Protocol):
    def stream(self, text: str, thread_id: str, hint: Optional[str], stop) -> Iterator[tuple]:
        """Blocking generator of ("token", str) / ("status", str) / ("error", str) / ("done", None)."""

    def record_heard(self, thread_id: str, user_text: str, heard_text: str) -> None:
        """Blocking. Replace the stored reply with the part the user actually heard."""

    def forget_turn(self, thread_id: str, user_text: str) -> None:
        """Blocking. Remove the last turn: it is asked again with what the user added."""

    def authorize(self, user_id: int, thread_id: str) -> bool: ...


class BrowserSTT:
    """Speech is recognised in the browser; the text arrives in "stt" events."""
    name = "browser"
    client_side = True

    async def transcribe(self, audio):
        return None


@dataclass
class Providers:
    llm: LLMAdapter
    tts: TTSProvider
    stt: STTProvider = field(default_factory=BrowserSTT)
    turn_detector: Optional[TurnDetector] = None
    emotion: Optional[EmotionDetector] = None

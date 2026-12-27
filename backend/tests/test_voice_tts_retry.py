"""edge-tts failures: fast retries, and a fallback voice for the unreliable ones."""
import pytest
from edge_tts.exceptions import ConnectionClosedBeforeAudio, WebSocketError

import voice_service

pytestmark = pytest.mark.asyncio


class FakeCommunicate:
    """Raises `error` for the voices in `failing` (or the first `fail` calls), else speaks one word."""
    voices = []
    kwargs = {}
    fail = 0
    failing = set()
    error = ConnectionClosedBeforeAudio

    def __init__(self, text, voice, **kwargs):
        self.voice = voice
        FakeCommunicate.kwargs = kwargs

    async def stream(self):
        FakeCommunicate.voices.append(self.voice)
        if len(FakeCommunicate.voices) <= FakeCommunicate.fail or self.voice in FakeCommunicate.failing:
            raise FakeCommunicate.error("closed before audio")
        yield {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_500_000, "text": "Hello"}
        yield {"type": "audio", "data": self.voice.encode()}


@pytest.fixture
def fake_tts(monkeypatch):
    FakeCommunicate.voices, FakeCommunicate.fail, FakeCommunicate.failing = [], 0, set()
    FakeCommunicate.error = ConnectionClosedBeforeAudio
    monkeypatch.setattr(voice_service.edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.setattr(voice_service, "_RETRY_DELAYS_SEC", (0,))
    monkeypatch.setattr(voice_service, "_voice_down_until", {})
    return FakeCommunicate


async def test_edge_tts_is_asked_for_fast_retries_and_short_timeouts(fake_tts):
    data, words = await voice_service.synthesize_with_words("Hello", "en-US-AriaNeural")
    assert data == b"en-US-AriaNeural" and words == [("Hello", 100, 350)]
    assert fake_tts.kwargs["max_retries"] == 3 and fake_tts.kwargs["retry_delay"] == 0.2
    assert fake_tts.kwargs["receive_timeout"] == 10 and fake_tts.kwargs["connect_timeout"] == 5


async def test_a_lost_connection_gets_one_more_attempt(fake_tts):
    fake_tts.fail, fake_tts.error = 1, WebSocketError
    data, _ = await voice_service.synthesize_with_words("Hello", "en-US-AriaNeural")
    assert data == b"en-US-AriaNeural" and len(fake_tts.voices) == 2


async def test_gives_up_after_two_attempts(fake_tts):
    fake_tts.fail, fake_tts.error = 5, WebSocketError
    with pytest.raises(WebSocketError):
        await voice_service.synthesize_with_words("Hello", "en-US-AriaNeural")
    assert len(fake_tts.voices) == 2


async def test_unreliable_voice_falls_back_to_the_same_language_for_a_minute(fake_tts):
    fake_tts.failing = {"hi-IN-MadhurNeural"}
    data, _ = await voice_service.synthesize_with_words("Hello", "hi-IN-MadhurNeural")
    assert data == b"hi-IN-SwaraNeural"
    assert fake_tts.voices == ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]   # hang-up not retried again
    await voice_service.synthesize_with_words("Next sentence", "hi-IN-MadhurNeural")
    assert fake_tts.voices[2:] == ["hi-IN-SwaraNeural"]                     # straight to the fallback


async def test_other_voices_report_the_hang_up(fake_tts):
    fake_tts.failing = {"en-US-AriaNeural"}
    with pytest.raises(ConnectionClosedBeforeAudio):
        await voice_service.synthesize_with_words("Hello", "en-US-AriaNeural")
    assert fake_tts.voices == ["en-US-AriaNeural"]


async def test_other_errors_are_not_retried(fake_tts):
    fake_tts.fail, fake_tts.error = 5, RuntimeError
    with pytest.raises(RuntimeError):
        await voice_service.synthesize_with_words("Hello")
    assert len(fake_tts.voices) == 1

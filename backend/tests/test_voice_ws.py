"""
/voice/token and /voice/ws over a real WebSocket (Starlette test client),
with a fake agent and fake TTS: tokens, origin checks, limits, heartbeat and
one full spoken turn.
"""
import json
import os
import struct
import tempfile
import time

import numpy as np
import pytest

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="voice-test-"))

from fastapi import FastAPI                       # noqa: E402
from fastapi.testclient import TestClient         # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import auth                                       # noqa: E402
from voice import ws as voice_ws                  # noqa: E402
from voice.config import VoiceConfig              # noqa: E402
from voice.providers import Providers, SpeechAudio  # noqa: E402

ORIGIN = "http://localhost:3000"


class FakeLLM:
    def __init__(self):
        self.calls = []

    def stream(self, text, thread_id, hint, stop):
        self.calls.append(text)
        yield ("token", "Hello there. ")
        yield ("token", "How can I help?")
        yield ("done", None)

    def record_heard(self, *args):
        pass

    def authorize(self, user_id, thread_id):
        return thread_id != "not-mine"


class FakeTTS:
    async def synthesize(self, text, voice, rate):
        return SpeechAudio(b"ID3" + text.encode(), "audio/mpeg", [[w, 0, 100] for w in text.split()])


class FakeTurn:
    def probability(self, audio):
        return 0.95


class FakeRuntime:
    def __init__(self, **overrides):
        self.config = VoiceConfig(**overrides)
        self.status = {"smart_turn": "ready", "sensevoice": "disabled"}
        self.llm = FakeLLM()
        self.tts = FakeTTS()

    async def run_blocking(self, kind, fn, *args):
        import asyncio
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def providers(self):
        return Providers(llm=self.llm, tts=self.tts, turn_detector=FakeTurn(), emotion=None)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "FRONTEND_ORIGIN", ORIGIN)
    monkeypatch.setattr(voice_ws, "runtime", FakeRuntime())
    voice_ws._used_tokens.clear()
    voice_ws._sessions.clear()
    app = FastAPI()
    app.include_router(voice_ws.router)
    app.dependency_overrides[auth.get_current_user] = lambda: auth.User(id=7, email="a@b.c", is_verified=True)
    with TestClient(app) as c:
        yield c


def _hello(thread_id="thread-1", token=None):
    return json.dumps({"type": "hello", "token": token or voice_ws._create_token(7, 60),
                       "thread_id": thread_id, "voice": "en-US-AriaNeural"})


def _receive_until(ws, kind, limit=60):
    seen = []
    for _ in range(limit):
        message = ws.receive()
        if message.get("bytes") is not None:
            data = message["bytes"]
            n = struct.unpack_from("<I", data)[0]
            header = json.loads(data[4:4 + n])
            header["audio"] = data[4 + n:]
            seen.append(header)
        elif message.get("text") is not None:
            seen.append(json.loads(message["text"]))
        else:
            raise AssertionError(f"socket closed: {message}")
        if seen[-1].get("type") == kind:
            return seen
    raise AssertionError(f"no {kind} in {[e.get('type') for e in seen]}")


def test_token_endpoint_needs_login_and_returns_a_short_lived_token(client):
    data = client.post("/voice/token").json()
    assert data["expires_in"] == 60
    assert voice_ws._redeem_token(data["token"]) == 7


def test_token_works_once_and_is_not_a_session_cookie(client):
    token = voice_ws._create_token(7, 60)
    assert auth.decode_access_token(token) is None       # wrong audience for the session cookie
    assert voice_ws._redeem_token(token) == 7
    assert voice_ws._redeem_token(token) is None         # replay
    assert voice_ws._redeem_token(auth.create_access_token(7, "a@b.c")) is None   # cookie token is not a voice token
    assert voice_ws._redeem_token(voice_ws._create_token(7, -1)) is None          # expired


def test_wrong_origin_is_rejected(client):
    with pytest.raises(WebSocketDisconnect) as err:
        with client.websocket_connect("/voice/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()
    assert err.value.code == 1008


def test_bad_token_is_rejected(client):
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        ws.send_text(_hello(token="not-a-token"))
        with pytest.raises(WebSocketDisconnect) as err:
            ws.receive_text()
    assert err.value.code == 4401


def test_someone_elses_thread_is_rejected(client):
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        ws.send_text(_hello(thread_id="not-mine"))
        with pytest.raises(WebSocketDisconnect) as err:
            ws.receive_text()
    assert err.value.code == 4404


def test_full_spoken_turn_over_the_socket(client):
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        ws.send_text(_hello())
        ready = _receive_until(ws, "ready")[-1]
        assert ready["vad"] == {"redemptionMs": 250, "minSpeechMs": 200, "preSpeechPadMs": 300}
        ws.send_text(json.dumps({"type": "ping", "id": 1}))
        assert _receive_until(ws, "pong")[-1]["id"] == 1

        ws.send_text(json.dumps({"type": "vad", "event": "start", "sample": 4800}))
        pcm = (np.random.randn(16000) * 1000).astype("<i2").tobytes()
        ws.send_bytes(struct.pack("<I", 0) + pcm)
        ws.send_text(json.dumps({"type": "stt", "utterance": 1, "text": "hello", "final": True}))
        ws.send_text(json.dumps({"type": "vad", "event": "end", "sample": 16000}))

        events = _receive_until(ws, "reply.audio_done")
        turn = next(e for e in events if e["type"] == "turn")
        assert turn["text"] == "hello"
        audio = [e for e in events if e["type"] == "reply.audio"]
        assert [a["text"] for a in audio] == ["Hello there.", "How can I help?"]
        assert audio[0]["audio"].startswith(b"ID3") and audio[0]["words"][0] == ["Hello", 0, 100]
        reply_id = audio[0]["reply_id"]
        for a in audio:
            ws.send_text(json.dumps({"type": "playback", "event": "started", "reply_id": reply_id, "seq": a["seq"]}))
            ws.send_text(json.dumps({"type": "playback", "event": "finished", "reply_id": reply_id, "seq": a["seq"]}))
        end = _receive_until(ws, "reply.end")[-1]
        assert end["interrupted"] is False and end["text"] == "Hello there. How can I help?"


def test_oversized_and_malformed_messages_are_refused(client):
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        ws.send_text(_hello())
        _receive_until(ws, "ready")
        ws.send_text("x" * 9000)
        assert _receive_until(ws, "error")[-1]["code"] == "too_large"
        ws.send_text("{not json")
        ws.send_bytes(b"\x00\x01\x02")                       # too short to be audio
        ws.send_bytes(b"\x00" * 50_000)                      # bigger than one audio message
        ws.send_text(json.dumps({"type": "ping", "id": 2}))
        assert _receive_until(ws, "pong")[-1]["id"] == 2     # still alive


def test_message_flood_is_cut_off(client, monkeypatch):
    monkeypatch.setattr(voice_ws, "runtime", FakeRuntime(max_messages_per_sec=5))
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        ws.send_text(_hello())
        _receive_until(ws, "ready")
        for i in range(30):
            ws.send_text(json.dumps({"type": "ping", "id": i}))
        with pytest.raises((WebSocketDisconnect, AssertionError)):
            _receive_until(ws, "never", limit=100)


def test_silent_client_is_disconnected(client, monkeypatch):
    monkeypatch.setattr(voice_ws, "runtime", FakeRuntime(idle_timeout_sec=0.3))
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        ws.send_text(_hello())
        _receive_until(ws, "ready")
        time.sleep(0.6)
        with pytest.raises((WebSocketDisconnect, AssertionError)):
            _receive_until(ws, "never", limit=10)


def test_hello_must_come_first(client, monkeypatch):
    monkeypatch.setattr(voice_ws, "runtime", FakeRuntime(hello_timeout_sec=0.3))
    with client.websocket_connect("/voice/ws", headers={"origin": ORIGIN}) as ws:
        with pytest.raises(WebSocketDisconnect) as err:
            ws.receive_text()
    assert err.value.code == 1008

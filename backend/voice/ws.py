"""
/voice/token and /voice/ws.

The browser gets a short-lived, single-use token from /voice/token (same
origin, session cookie) and sends it in the first WebSocket message, so the
socket can go straight to this server even when the page is on another
domain. Messages:
  browser → server  binary: 4-byte little-endian start sample + PCM16 mono 16 kHz
                    text:   JSON events (hello, vad, stt, playback, text_turn,
                            configure, interrupt, ping)
  server → browser  binary: 4-byte header length + JSON header + MP3 audio
                    text:   JSON events (ready, state, turn, reply.*, cancel, ...)
"""
import asyncio
import json
import logging
import os
import re
import struct
import time
import uuid
from datetime import datetime, timedelta, timezone

import jwt
import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

import auth
from voice_service import DEFAULT_VOICE, VOICE_OPTIONS

from .clock import LoopClock
from .config import load_config
from .runtime import VoiceRuntime
from .session import VoiceSession

log = logging.getLogger("voice")
router = APIRouter()

TOKEN_AUDIENCE = "synapse-voice"
THREAD_ID = re.compile(r"^[A-Za-z0-9_\-:.]{1,100}$")
SEND_TIMEOUT_SEC = 10.0

runtime: VoiceRuntime | None = None
_used_tokens: dict = {}          # token id → expiry, so a token works once
_sessions: dict = {}             # user id → [(connected_at, websocket)]


def _setup_logging() -> None:
    """Per-turn timings, tone and session stats go to stdout (docker logs)."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


def start(shared_executor) -> VoiceRuntime:
    global runtime
    _setup_logging()
    runtime = VoiceRuntime(load_config(), shared_executor)
    runtime.start_loading()
    return runtime


def stop() -> None:
    if runtime:
        runtime.shutdown()


def _allowed_origins() -> set:
    extra = os.getenv("VOICE_ALLOWED_ORIGINS", "")
    return {o.strip().rstrip("/") for o in f"{auth.FRONTEND_ORIGIN},{extra}".split(",") if o.strip()}


def _create_token(user_id: int, ttl: int) -> str:
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user_id), "aud": TOKEN_AUDIENCE, "jti": uuid.uuid4().hex,
               "iat": now, "exp": now + timedelta(seconds=ttl)}
    return jwt.encode(payload, auth.JWT_SECRET, algorithm=auth.JWT_ALGORITHM)


def _redeem_token(token) -> int | None:
    if not isinstance(token, str) or len(token) > 2000:
        return None
    try:
        payload = jwt.decode(token, auth.JWT_SECRET, algorithms=[auth.JWT_ALGORITHM], audience=TOKEN_AUDIENCE)
    except jwt.PyJWTError:
        return None
    now = time.time()
    for jti, exp in list(_used_tokens.items()):
        if exp < now:
            del _used_tokens[jti]
    jti = payload.get("jti")
    if not jti or jti in _used_tokens:
        return None
    _used_tokens[jti] = float(payload["exp"])
    return int(payload["sub"])


@router.post("/voice/token")
async def voice_token(current_user: auth.User = Depends(auth.get_current_user)):
    ttl = runtime.config.token_ttl_sec if runtime else 60
    return {
        "token": _create_token(current_user.id, ttl),
        "expires_in": ttl,
        # Where the browser should connect; empty = same origin as the page.
        "ws_url": os.getenv("VOICE_PUBLIC_WS_URL", ""),
        "models": runtime.status if runtime else {},
    }


class _RateLimit:
    def __init__(self, per_sec: int):
        self.capacity = float(per_sec)
        self.tokens = float(per_sec)
        self.at = time.monotonic()

    def allow(self) -> bool:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.at) * self.capacity)
        self.at = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True


class _Sender:
    """One writer at a time; a client that stops reading is disconnected."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.lock = asyncio.Lock()
        self.broken = False

    async def _send(self, kind: str, data) -> None:
        if self.broken:
            return
        async with self.lock:
            try:
                if kind == "text":
                    await asyncio.wait_for(self.ws.send_text(data), SEND_TIMEOUT_SEC)
                else:
                    await asyncio.wait_for(self.ws.send_bytes(data), SEND_TIMEOUT_SEC)
            except Exception:
                self.broken = True
                raise

    async def json(self, event: dict) -> None:
        await self._send("text", json.dumps(event, ensure_ascii=False, separators=(",", ":")))

    async def bytes(self, data: bytes) -> None:
        await self._send("bytes", data)


async def _close(ws: WebSocket, code: int, reason: str = "") -> None:
    try:
        await ws.close(code=code, reason=reason)
    except Exception:
        pass


@router.websocket("/voice/ws")
async def voice_ws(ws: WebSocket):
    if runtime is None:
        await _close(ws, 1011)
        return
    cfg = runtime.config
    origin = (ws.headers.get("origin") or "").rstrip("/")
    if origin not in _allowed_origins():
        log.warning("[voice] rejected origin %r", origin)
        await _close(ws, 1008)
        return
    await ws.accept()

    try:
        first = await asyncio.wait_for(ws.receive_text(), cfg.hello_timeout_sec)
        hello = json.loads(first) if len(first) <= cfg.max_json_message_bytes else {}
    except Exception:
        await _close(ws, 1008, "hello expected")
        return
    user_id = _redeem_token(hello.get("token")) if hello.get("type") == "hello" else None
    if user_id is None:
        await _close(ws, 4401, "invalid or expired token")
        return
    thread_id = str(hello.get("thread_id") or "")
    if not THREAD_ID.match(thread_id) or not await runtime.run_blocking("io", runtime.llm.authorize, user_id, thread_id):
        await _close(ws, 4404, "thread not found")
        return
    voice = str(hello.get("voice") or DEFAULT_VOICE)
    if voice != "browser" and voice not in {v["id"] for v in VOICE_OPTIONS}:
        voice = DEFAULT_VOICE

    # Limit open voice sessions per user: the oldest one makes way.
    mine = _sessions.setdefault(user_id, [])
    entry = (time.monotonic(), ws)
    mine.append(entry)
    while len(mine) > cfg.max_sessions_per_user:
        _, old = mine.pop(0)
        asyncio.ensure_future(_close(old, 4409, "opened elsewhere"))

    sender = _Sender(ws)
    session = VoiceSession(
        session_id=uuid.uuid4().hex[:12], user_id=user_id, thread_id=thread_id, voice=voice,
        send_json=sender.json, send_bytes=sender.bytes, clock=LoopClock(),
        run_blocking=runtime.run_blocking, providers=runtime.providers(), config=cfg)
    limit = _RateLimit(cfg.max_messages_per_sec)
    log.info("[voice] session %s user=%s thread=%s", session.session_id, user_id, thread_id)
    code = 1000
    try:
        await session.start()
        while not sender.broken:
            message = await asyncio.wait_for(ws.receive(), cfg.idle_timeout_sec)
            if message["type"] == "websocket.disconnect":
                break
            if not limit.allow():
                await session.send({"type": "error", "code": "rate_limited", "message": "Too many messages"})
                code = 1008
                break
            data, text = message.get("bytes"), message.get("text")
            if data is not None:
                if len(data) < 6 or len(data) > cfg.max_audio_message_bytes + 4 or len(data) % 2:
                    continue
                start_sample = struct.unpack_from("<I", data)[0]
                session.on_audio(start_sample, np.frombuffer(data, dtype="<i2", offset=4))
            elif text is not None:
                if len(text) > cfg.max_json_message_bytes:
                    await session.send({"type": "error", "code": "too_large", "message": "Message too large"})
                    continue
                try:
                    event = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "ping":
                    await session.send({"type": "pong", "id": event.get("id")})
                    continue
                try:
                    await session.on_event(event)
                except Exception:
                    log.exception("[voice] bad event %s", event.get("type"))
    except asyncio.TimeoutError:
        code = 4408                            # no ping for idle_timeout_sec
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("[voice] session %s failed", session.session_id)
        code = 1011
    finally:
        await session.close()
        if entry in mine:
            mine.remove(entry)
        if not mine:
            _sessions.pop(user_id, None)
        await _close(ws, code)

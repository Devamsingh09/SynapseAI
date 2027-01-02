import hmac
import re
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response, UploadFile, File, Form
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import HumanMessage, AIMessage
import uuid
import json
import logging
import asyncio
import threading

import auth
import google_auth
import email_service
import feedback
import keepalive
import thread_titles
from chatbot_backend import (
    chatbot,
    retrieve_all_threads,
    delete_thread_data,
    generate_title,
    iter_chat_stream,
    get_thread_lock,
    GROQ_API_KEY,
    INTERRUPTED_MARK,
)
from voice_service import VOICE_OPTIONS, DEFAULT_VOICE, synthesize_speech
from voice import ws as voice_ws
from file_service import process_upload
from concurrency import (
    CHAT_STREAM_TIMEOUT_SEC,
    IO_TIMEOUT_SEC,
    chat_slot,
    io_slot,
    executor,
    get_concurrency_stats,
    run_auth,
    run_in_pool,
    shutdown_pool,
)

# ─────────────────────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not GROQ_API_KEY:
        print("WARNING: GROQ_API_KEY is missing — set it in synapse-ai-backend/.env")
    elif not GROQ_API_KEY.startswith("gsk_"):
        print("WARNING: GROQ_API_KEY format looks wrong — copy a fresh key from console.groq.com")
    keepalive_task = keepalive.start()
    voice_ws.start(executor)  # loads the voice models in the background
    yield
    if keepalive_task:
        keepalive_task.cancel()
    voice_ws.stop()
    shutdown_pool()


app = FastAPI(title="Synapse AI API", version="1.1.0", lifespan=lifespan)
app.include_router(voice_ws.router)

# Auth uses an httpOnly session cookie, which browsers refuse to send/accept
# cross-origin when the server allows "*" with credentials — so this must be
# an explicit origin list rather than a wildcard once login exists.
_FRONTEND_ORIGINS = [o.strip() for o in auth.FRONTEND_ORIGIN.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    thread_id: str
    message: str
    voice: bool = False


class SummaryRequest(BaseModel):
    text: str
    # Optional so older frontends keep working; when sent, the generated
    # title is persisted for that thread.
    thread_id: Optional[str] = None


class RenameThreadRequest(BaseModel):
    title: str

    @field_validator("title")
    @classmethod
    def _valid_title(cls, v: str) -> str:
        return thread_titles.normalize_user_title(v)


class StopRequest(BaseModel):
    thread_id: str


class TtsRequest(BaseModel):
    text: str
    voice: Optional[str] = None


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class SignupRequest(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def _valid_email(cls, v: str) -> str:
        v = v.strip().lower()
        if not _EMAIL_RE.match(v):
            raise ValueError("Enter a valid email address.")
        return v

    @field_validator("password")
    @classmethod
    def _valid_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters.")
        return v


class LoginRequest(BaseModel):
    email: str
    password: str


class GoogleLoginRequest(BaseModel):
    credential: str = Field(max_length=8192)


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def _valid_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters.")
        return v


class ResendVerificationRequest(BaseModel):
    email: str


class VerifyOtpRequest(BaseModel):
    email: str
    code: str


class FeedbackRequest(BaseModel):
    name: str
    message: str

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        return feedback.normalize_name(v)

    @field_validator("message")
    @classmethod
    def _valid_message(cls, v: str) -> str:
        return feedback.normalize_message(v)


# ─────────────────────────────────────────────────────────────────────────────
# ASYNC HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _load_thread_history(thread_id: str) -> dict:
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    history = state.values.get("messages", [])

    messages = []
    for msg in history:
        if isinstance(msg, HumanMessage):
            messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            content = msg.content
            if msg.additional_kwargs.get("interrupted") and content.endswith(INTERRUPTED_MARK):
                # Voice reply cut short: shown as what the user heard, marked.
                messages.append({"role": "assistant", "content": content[: -len(INTERRUPTED_MARK)], "interrupted": True})
                continue
            messages.append({"role": "assistant", "content": content})

    # Stored title first. Only threads that never got one (e.g. created
    # before titles were persisted) are titled here — once — and saved.
    title = auth.get_thread_title(thread_id)
    if not title:
        user_msgs = [m for m in messages if m["role"] == "user"]
        if user_msgs:
            source = thread_titles.title_source(user_msgs[0]["content"])
            title, persist = thread_titles.make_title(source, generate_title)
            if persist:
                auth.set_thread_title(thread_id, title, only_if_empty=True)
        else:
            title = thread_titles.DEFAULT_TITLE

    return {"thread_id": thread_id, "title": title, "messages": messages}


def _delete_thread(thread_id: str) -> dict:
    with get_thread_lock(thread_id):
        delete_thread_data(thread_id)
    return {"deleted": thread_id}


# Most recent /chat/stream request per thread → its stop Event, for /chat/stop.
_stop_events: dict[str, threading.Event] = {}


def _graph_worker(
    message: str,
    thread_id: str,
    voice: bool,
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue,
    stop_event: threading.Event,
) -> None:
    """Runs in thread pool; pushes stream events onto the async queue."""
    try:
        for event in iter_chat_stream(message, thread_id, voice=voice, stop_event=stop_event):
            loop.call_soon_threadsafe(queue.put_nowait, event)
    except Exception as exc:
        loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/")
async def root():
    stats = await get_concurrency_stats()
    return {
        "status": "Synapse AI API is running 🧠",
        "async": True,
        **stats,
    }


@app.get("/health")
async def health():
    stats = await get_concurrency_stats()
    groq_ok = bool(GROQ_API_KEY and GROQ_API_KEY.startswith("gsk_"))
    return {
        "ok": groq_ok,
        "groq_configured": groq_ok,
        **stats,
    }


# ─────────────────────────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────────────────────────


def _user_payload(user) -> dict:
    return {"id": user.id, "email": user.email, "is_verified": user.is_verified}


@app.post("/auth/signup", status_code=201)
async def signup(req: SignupRequest):
    """Create an account and email a verification code + link. Login is
    blocked until the email is verified (full verify+reset flow, not basic auth)."""
    try:
        async with io_slot():
            user = await run_auth(auth.create_user, req.email, req.password)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    email_sent = await _in_pool_or_false(_send_verification, user.id, user.email)
    return {
        "message": "Account created. Check your email for a code to verify your account.",
        "email_sent": email_sent,
    }


def _send_verification(user_id: int, email: str) -> bool:
    token = auth.create_verification_token(user_id)
    code = auth.create_verification_otp(user_id)
    return email_service.send_verification_email(email, token, code)


async def _in_pool_or_false(fn, *args) -> bool:
    """Email sends block on network I/O (the Gmail script takes a second or
    two), so run them off the event loop; any failure counts as "not sent"."""
    try:
        return bool(await run_in_pool(fn, *args, timeout=IO_TIMEOUT_SEC))
    except Exception as exc:
        print(f"[email] {getattr(fn, '__name__', fn)} failed: {type(exc).__name__}: {exc}", flush=True)
        return False


_OTP_ERRORS = {
    "wrong": "That code isn't right. Check the latest email from Synapse AI and try again.",
    "expired": "That code has expired. Send a new code and try again.",
    "missing": "That code has expired. Send a new code and try again.",
    "locked": "Too many wrong tries. Send a new code and try again.",
}


@app.get("/auth/verify-email")
async def verify_email(token: str):
    """Called by the link in the verification email."""
    user_id = auth.consume_email_token(token, "verify_email")
    if user_id is None:
        raise HTTPException(status_code=400, detail="This verification link is invalid or has expired.")
    auth.mark_verified(user_id)
    return {"message": "Email verified — you can now log in."}


@app.post("/auth/resend-verification")
async def resend_verification(req: ResendVerificationRequest):
    """Always returns success regardless of whether the email exists/is
    already verified — avoids leaking which emails have accounts."""
    user = auth.get_user_by_email(req.email)
    # The cooldown stops repeated clicks from flooding the inbox (and from
    # resetting the wrong-try counter over and over).
    if user and not user["is_verified"] and not auth.otp_sent_recently(user["id"]):
        await _in_pool_or_false(_send_verification, user["id"], user["email"])
    return {"message": "If that email has a pending account, a new code has been sent."}


@app.post("/auth/verify-otp")
async def verify_otp(req: VerifyOtpRequest, response: Response):
    """Verify the email with the 6-digit code from the verification email,
    then sign in right away (the code proves the inbox, like the link)."""
    user = auth.get_user_by_email(req.email)
    if not user:
        raise HTTPException(status_code=400, detail=_OTP_ERRORS["wrong"])
    if user["is_verified"]:
        raise HTTPException(status_code=409, detail="This email is already verified. Sign in with your password.")
    result = auth.check_verification_otp(user["id"], req.code)
    if result != "ok":
        raise HTTPException(status_code=400, detail=_OTP_ERRORS[result])
    auth.mark_verified(user["id"])
    token = auth.create_access_token(user["id"], user["email"])
    auth.set_session_cookie(response, token)
    return {"id": user["id"], "email": user["email"], "is_verified": True}


@app.post("/auth/login")
async def login(req: LoginRequest, response: Response):
    user = auth.get_user_by_email(req.email)
    if not user or not await run_auth(auth.verify_password, req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    if not user["is_verified"]:
        raise HTTPException(status_code=403, detail="Please verify your email before logging in.")

    token = auth.create_access_token(user["id"], user["email"])
    auth.set_session_cookie(response, token)
    return {"id": user["id"], "email": user["email"], "is_verified": True}


@app.get("/auth/config")
async def auth_config():
    """Which sign-in options to show. The client id is public."""
    return {"google_client_id": google_auth.client_id() or None}


async def _google_user(credential: str) -> auth.User:
    """The account for a Google ID token; HTTPException if it can't be used."""
    if not google_auth.client_id():
        raise HTTPException(status_code=404, detail="Google sign-in isn't available.")
    try:
        identity = await run_in_pool(google_auth.verify_credential, credential, timeout=IO_TIMEOUT_SEC)
    except ValueError as exc:
        print(f"[google] sign-in refused: {exc}", flush=True)
        raise HTTPException(status_code=401, detail="Google sign-in didn't work. Please try again.")
    except (google_auth.GoogleUnavailable, asyncio.TimeoutError):
        raise HTTPException(status_code=503, detail="We couldn't reach Google. Please try again in a moment.")
    try:
        return auth.user_for_google(identity.sub, identity.email, identity.authoritative)
    except auth.GoogleLinkRefused:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists. Please sign in with your password.",
        )


@app.post("/auth/google")
async def google_login(req: GoogleLoginRequest, response: Response):
    """Sign in or sign up with a Google ID token (popup flow)."""
    user = await _google_user(req.credential)
    auth.set_session_cookie(response, auth.create_access_token(user.id, user.email))
    return _user_payload(user)


@app.post("/auth/google/callback")
async def google_callback(
    credential: str = Form("", max_length=8192),
    form_token: str = Form("", alias="g_csrf_token", max_length=512),
    cookie_token: str = Cookie("", alias="g_csrf_token"),
):
    """Google sends the browser here after a same-tab sign-in, so the answer is
    always a redirect to a page. g_csrf_token is set as a cookie by Google's
    script on our login page and repeated in the form: it proves the sign-in
    started there and not on another site."""
    try:
        if not cookie_token or not hmac.compare_digest(cookie_token.encode(), form_token.encode()):
            print("[google] sign-in refused: csrf token missing or different", flush=True)
            raise HTTPException(status_code=401)
        user = await _google_user(credential)
    except HTTPException as exc:
        return RedirectResponse(f"/login?google_error={exc.status_code}", status_code=303)
    response = RedirectResponse("/", status_code=303)
    auth.set_session_cookie(response, auth.create_access_token(user.id, user.email))
    return response


@app.get("/auth/google/callback")
async def google_callback_opened():
    return RedirectResponse("/login", status_code=303)


@app.post("/auth/logout")
async def logout(response: Response):
    auth.clear_session_cookie(response)
    return {"message": "Logged out."}


@app.get("/auth/me")
async def me(current_user: auth.User = Depends(auth.get_current_user)):
    return _user_payload(current_user)


@app.post("/auth/forgot-password")
async def forgot_password(req: ForgotPasswordRequest):
    """Always returns success — never reveals whether the email has an account."""
    user = auth.get_user_by_email(req.email)
    if user:
        token = auth.create_reset_token(user["id"])
        await _in_pool_or_false(email_service.send_password_reset_email, user["email"], token)
    return {"message": "If that email has an account, a password reset link has been sent."}


@app.post("/auth/reset-password")
async def reset_password(req: ResetPasswordRequest):
    user_id = auth.consume_email_token(req.token, "reset_password")
    if user_id is None:
        raise HTTPException(status_code=400, detail="This reset link is invalid or has expired.")
    await run_auth(auth.update_password, user_id, req.new_password)
    return {"message": "Password updated — you can now log in."}


# ─────────────────────────────────────────────────────────────────────────────
# FEEDBACK (requires login)
# ─────────────────────────────────────────────────────────────────────────────

_feedback_limiter = feedback.RateLimiter()


@app.post("/feedback")
async def send_feedback(req: FeedbackRequest, current_user: auth.User = Depends(auth.get_current_user)):
    """Email the user's feedback to the creator. The sender's address comes
    from the session (not the form), and replies go straight to them."""
    if not _feedback_limiter.allow(current_user.id):
        raise HTTPException(
            status_code=429,
            detail="You've sent several messages in the last hour. Please try again a bit later.",
        )
    try:
        async with io_slot():
            sent = await run_in_pool(
                email_service.send_feedback_email,
                req.name,
                current_user.email,
                req.message,
                current_user.id,
                timeout=IO_TIMEOUT_SEC,
            )
    except Exception as exc:
        print(f"[feedback] send error: {type(exc).__name__}: {exc}", flush=True)
        sent = False
    if not sent:
        _feedback_limiter.refund(current_user.id)
        raise HTTPException(
            status_code=503,
            detail="We couldn't send your feedback right now. Please try again in a few minutes.",
        )
    return {"ok": True, "message": "Thanks! Your feedback was sent."}


# ─────────────────────────────────────────────────────────────────────────────
# THREAD / CHAT ROUTES (require login)
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/thread/new")
async def new_thread(current_user: auth.User = Depends(auth.get_current_user)):
    """Create a new thread ID, owned by the current user."""
    tid = str(uuid.uuid4())
    auth.claim_thread(tid, current_user.id)
    return {"thread_id": tid}


@app.get("/threads")
async def get_threads(current_user: auth.User = Depends(auth.get_current_user)):
    """Return this user's thread IDs only."""
    async with io_slot():
        all_threads = await run_in_pool(retrieve_all_threads, timeout=IO_TIMEOUT_SEC)
    owned = auth.list_user_thread_ids(current_user.id)
    threads = [t for t in all_threads if t in owned]
    # Stored titles ride along so the sidebar can show names immediately,
    # without waiting for every thread's history to load.
    stored = auth.list_user_thread_titles(current_user.id)
    return {"threads": threads, "titles": {t: stored[t] for t in threads if t in stored}}


@app.get("/thread/{thread_id}/history")
async def get_thread_history(thread_id: str, current_user: auth.User = Depends(auth.get_current_user)):
    """Load full message history for a thread from LangGraph state."""
    auth.require_thread_owner(thread_id, current_user.id)
    try:
        async with io_slot():
            return await run_in_pool(_load_thread_history, thread_id, timeout=IO_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="History request timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/thread/{thread_id}")
async def delete_thread(thread_id: str, current_user: auth.User = Depends(auth.get_current_user)):
    """Delete a thread and its data."""
    auth.require_thread_owner(thread_id, current_user.id)
    async with io_slot():
        result = await run_in_pool(_delete_thread, thread_id, timeout=IO_TIMEOUT_SEC)
    auth.delete_thread_ownership(thread_id)
    return result


@app.get("/voice/config")
async def voice_config():
    """Voice capabilities. Speech recognition runs in the browser; turn
    detection, interruptions, tone and speech (edge-tts) run on this server
    over /voice/ws."""
    return {
        "stt": "browser",
        "tts": "edge-tts",
        "server_voice": True,
        "models": voice_ws.runtime.status if voice_ws.runtime else {},
    }


@app.post("/voice/tts")
async def voice_tts(req: TtsRequest):
    """Synthesize speech (MP3) via Edge TTS — free neural voices."""
    try:
        audio = await synthesize_speech(req.text, req.voice)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.getLogger("voice").warning("[tts] /voice/tts failed: %s: %s (voice %s)",
                                           type(e).__name__, str(e)[:120], req.voice)
        raise HTTPException(status_code=500, detail=f"TTS failed: {e}")

    return Response(content=audio, media_type="audio/mpeg")


@app.get("/voice/options")
async def voice_options():
    """Curated voice list for the UI picker (edge-tts voices + browser default)."""
    return {"voices": VOICE_OPTIONS, "default": DEFAULT_VOICE}


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    question: str = Form(""),
    current_user: auth.User = Depends(auth.get_current_user),
):
    """Extract text (PDF/DOCX) or describe an image (Groq vision). Returns
    content for the frontend to fold into the next chat message — doesn't
    touch LangGraph state directly."""
    data = await file.read()
    try:
        async with io_slot():
            kind, result = await run_in_pool(
                process_upload,
                file.filename or "upload",
                file.content_type or "",
                data,
                question,
                timeout=IO_TIMEOUT_SEC,
            )
            print(f"[upload ok] {file.filename} -> kind={kind}, content_preview={result[:200]!r}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"[upload error] {file.filename}: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Couldn't process that file. Please try again.")

    return {"kind": kind, "filename": file.filename, "content": result}


@app.post("/chat/summary")
async def summarize(req: SummaryRequest, current_user: auth.User = Depends(auth.get_current_user)):
    """Title a conversation from its first user message, and persist it when
    `thread_id` is given. A title the user already typed is never replaced."""
    source = thread_titles.title_source(req.text)
    async with io_slot():
        title, persist = await run_in_pool(
            thread_titles.make_title, source, generate_title, timeout=IO_TIMEOUT_SEC
        )
    if req.thread_id and persist:
        # This request races the first /chat/stream on a client-generated
        # thread_id, so claim ownership here too — same rule as chat_stream.
        owner_id = auth.get_thread_owner(req.thread_id)
        if owner_id is None:
            auth.claim_thread(req.thread_id, current_user.id)
            owner_id = current_user.id
        if owner_id == current_user.id:
            if not auth.set_thread_title(req.thread_id, title, only_if_empty=True):
                title = auth.get_thread_title(req.thread_id) or title
    return {"title": title}


@app.patch("/thread/{thread_id}/title")
async def rename_thread(
    thread_id: str,
    req: RenameThreadRequest,
    current_user: auth.User = Depends(auth.get_current_user),
):
    """Rename a conversation (owner only)."""
    auth.require_thread_owner(thread_id, current_user.id)
    auth.set_thread_title(thread_id, req.title)
    return {"thread_id": thread_id, "title": req.title}


@app.post("/chat/stop")
async def chat_stop(req: StopRequest, current_user: auth.User = Depends(auth.get_current_user)):
    """Stop the answer currently being generated on this thread. The text
    produced so far is kept as the assistant's reply. Idempotent."""
    if auth.get_thread_owner(req.thread_id) != current_user.id:
        raise HTTPException(status_code=404, detail="Thread not found")
    event = _stop_events.get(req.thread_id)
    if event:
        event.set()
    return {"stopped": bool(event)}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, current_user: auth.User = Depends(auth.get_current_user)):
    """
    Stream the assistant reply using SSE.
    Up to MAX_CONCURRENT_REQUESTS (default 50) streams can run in parallel.
    """
    # The frontend generates the very first thread_id client-side (before
    # ever calling POST /thread/new), so ownership may not be claimed yet —
    # claim it here on first use rather than requiring pre-registration.
    # Once claimed, only the owner may keep chatting on that thread_id.
    owner_id = auth.get_thread_owner(req.thread_id)
    if owner_id is None:
        auth.claim_thread(req.thread_id, current_user.id)
    elif owner_id != current_user.id:
        raise HTTPException(status_code=404, detail="Thread not found")

    stop_event = threading.Event()
    _stop_events[req.thread_id] = stop_event

    async def event_generator():
        async with chat_slot():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            worker = loop.run_in_executor(
                executor,
                _graph_worker,
                req.message,
                req.thread_id,
                req.voice,
                loop,
                queue,
                stop_event,
            )

            try:
                while True:
                    try:
                        kind, payload = await asyncio.wait_for(
                            queue.get(),
                            timeout=CHAT_STREAM_TIMEOUT_SEC,
                        )
                    except asyncio.TimeoutError:
                        yield f"data: {json.dumps({'error': 'Request timed out. Please try again.'})}\n\n"
                        break

                    if kind == "done":
                        yield "data: [DONE]\n\n"
                        break

                    if kind == "error":
                        yield f"data: {json.dumps({'error': payload})}\n\n"
                        break

                    if kind == "status":
                        yield f"data: {json.dumps({'status': payload})}\n\n"
                        continue

                    if kind == "token":
                        yield f"data: {json.dumps({'token': payload})}\n\n"

            except (asyncio.CancelledError, GeneratorExit):
                # Client went away (Stop pressed, tab closed): stop the graph
                # too instead of letting it run to completion unseen.
                stop_event.set()
                raise
            finally:
                await worker
                if _stop_events.get(req.thread_id) is stop_event:
                    del _stop_events[req.thread_id]

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

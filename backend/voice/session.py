"""
One voice conversation: the server owns the state and every turn decision.

States: idle → listening ⇄ thinking → speaking, and overlap while the user
talks over a reply. The browser may pause playback on its own the instant it
hears speech; whether that speech interrupts is decided here.

Inputs (from ws.py): microphone audio with absolute sample numbers, VAD
events, recognised text, playback reports. Outputs: JSON events and binary
audio messages, each tagged with session_id, turn_id or reply_id.
"""
import asyncio
import json
import logging
import struct
import threading
import uuid
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import prosody
from .audio_buffer import AudioBuffer
from .config import VoiceConfig
from .providers import Providers
from .text_split import strip_markdown, take_chunks
from .tone import ToneTracker
from .echo import without_echo
from .words import classify_overlap, only_stop_words

log = logging.getLogger("voice")

IDLE, LISTENING, THINKING, SPEAKING, OVERLAP = "idle", "listening", "thinking", "speaking", "overlap"

# client_log: the fields kept, and at most this many lines per session.
CLIENT_LOG_FIELDS = ("event", "error", "mode", "attempt", "browser")
CLIENT_LOG_LIMIT = 20

# Tasks that must finish even after their session has closed (saving what was heard).
_background: set = set()


def pack_audio(header: dict, audio: bytes) -> bytes:
    """Binary message to the browser: 4-byte header length, JSON header, audio."""
    head = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<I", len(head)) + head + audio


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class Overlap:
    reply_id: str
    after_question: bool
    timer: object = None
    decision: Optional[str] = None      # None (undecided) · "resume" · "interrupt"
    drop_timer: object = None


def _latin_only(text: str) -> bool:
    """SenseVoice can label unclear audio English and still write Chinese,
    Japanese or Korean in it ("我 something"); such a transcript is a mishearing."""
    return all(ord(ch) < 0x250 for ch in text if ch.isalpha())


@dataclass
class UserTurn:
    id: str
    start_sample: int
    started_at: float
    version: int = 0
    speaking: bool = True
    end_sample: int = 0
    ended_at: float = 0.0
    texts: dict = field(default_factory=dict)     # part → latest text (part: utterance, or a later piece of it)
    finals: dict = field(default_factory=dict)    # part → no interim text pending
    raw: dict = field(default_factory=dict)       # part → (utterance, the recognizer's whole text)
    continues: Optional[tuple] = None             # (turn_id, text) of a turn this one finishes
    final_event: asyncio.Event = field(default_factory=asyncio.Event)
    flushed: asyncio.Event = field(default_factory=asyncio.Event)    # the browser reported all it heard
    timer: object = None
    overlap: Optional[Overlap] = None
    smart_turn: Optional[float] = None
    smart_turn_ms: float = 0.0

    def text(self) -> str:
        return " ".join(self.texts[u] for u in sorted(self.texts) if self.texts[u]).strip()

    def is_final(self) -> bool:
        """Some text has arrived and none of it is interim."""
        return bool(self.finals) and all(self.finals.values())


@dataclass
class Sentence:
    seq: int
    text: str
    task: Optional[asyncio.Task] = None
    words: list = field(default_factory=list)
    started_at: Optional[float] = None


@dataclass
class Reply:
    id: str
    turn_id: str
    user_text: str
    started_at: float
    stop: threading.Event = field(default_factory=threading.Event)
    sentences: list = field(default_factory=list)
    more: asyncio.Event = field(default_factory=asyncio.Event)
    full_text: str = ""
    llm_done: bool = False
    audio_done: bool = False
    playing: bool = False
    played: set = field(default_factory=set)
    finished: bool = False
    cancelled: bool = False
    error: Optional[str] = None
    merged: bool = False                   # the user kept talking before hearing any of it
    paused_at: Optional[float] = None      # the browser pauses playback when the user starts talking
    cut_at: Optional[float] = None
    heard_text: Optional[str] = None
    heard_event: asyncio.Event = field(default_factory=asyncio.Event)
    worker: Optional[asyncio.Future] = None
    tasks: set = field(default_factory=set)
    timings: dict = field(default_factory=dict)


class VoiceSession:
    def __init__(self, *, session_id, user_id, thread_id, voice, send_json, send_bytes,
                 clock, run_blocking, providers: Providers, config: VoiceConfig):
        self.session_id = session_id
        self.user_id = user_id
        self.thread_id = thread_id
        self.voice = voice
        self._send_json = send_json
        self._send_bytes = send_bytes
        self.clock = clock
        self.run_blocking = run_blocking      # async (kind, fn, *args) → result, kind: turn|emotion|llm|io
        self.p = providers
        self.cfg = config

        self.state = IDLE
        self.closed = False
        self.buffer = AudioBuffer(int(config.audio_buffer_sec * config.sample_rate))
        self.turn: Optional[UserTurn] = None
        self.reply: Optional[Reply] = None
        self.finished_replies: dict = {}      # reply_id → Reply, for late "heard" reports
        self.cleanups: set = set()            # saving what was heard of cancelled replies
        self.recent_spoken = ("", float("-inf"))   # last reply's tail, for echo removal
        self.closed_utterances: dict = {}     # utterance → the words of it already used
        self.utterance_parts: dict = {}       # utterance → how many turns used part of it
        self.orphans: dict = {}               # part → (utterance, whole text, part text, final, at)
        self.tone = ToneTracker(config.sensevoice_non_english_weight, config.tone_trend_turns)
        self.baseline = prosody.Baseline()
        self.last_question_at: Optional[float] = None
        self.tasks: set = set()
        self.reply_lock = asyncio.Lock()
        self.tts_slots = asyncio.Semaphore(config.tts_parallel)
        self.stats = {"turns": 0, "interruptions": 0, "resumes": 0, "cancelled": 0, "dropped": 0}
        self.client_logs = 0

    # ── plumbing ──────────────────────────────────────────────────────────

    async def send(self, event: dict) -> None:
        if self.closed:
            return
        event.setdefault("session_id", self.session_id)
        event.setdefault("ts", round(self.clock.now()))
        try:
            await self._send_json(event)
        except Exception as exc:              # connection gone; close() follows
            log.debug("send failed: %s", exc)

    def _emit(self, event: dict) -> None:
        self._spawn(self.send(event))

    def _spawn(self, coro, keep: bool = False) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        bucket = _background if keep else self.tasks
        bucket.add(task)
        task.add_done_callback(bucket.discard)
        task.add_done_callback(self._log_failure)
        return task

    @staticmethod
    def _log_failure(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception():
            log.error("voice task failed", exc_info=task.exception())

    def _refresh(self) -> None:
        if self.closed:
            new = IDLE
        else:
            turn, reply = self.turn, self.reply
            if turn and turn.overlap and turn.overlap.decision is None and reply:
                new = OVERLAP
            elif reply and not reply.finished:
                new = SPEAKING if reply.playing else THINKING
            else:
                new = LISTENING
        if new != self.state:
            self.state = new
            self._emit({"type": "state", "state": new})

    # ── lifecycle ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        c = self.cfg
        await self.send({"type": "ready", "vad": {
            "redemptionMs": c.vad_redemption_ms, "minSpeechMs": c.vad_min_speech_ms,
            "preSpeechPadMs": c.vad_pre_speech_pad_ms}})
        self._refresh()

    async def close(self) -> None:
        if self.closed:
            return
        if self.reply:
            self._cancel_reply(self.reply, "disconnected", report_wait=False)
        self.closed = True
        for t in list(self.tasks):
            t.cancel()
        if self.turn:
            self._cancel_timers(self.turn)
        self.turn = None
        self.buffer = AudioBuffer(1)
        self.state = IDLE
        log.info("[voice] session %s closed %s", self.session_id, json.dumps(self.stats))

    # ── input ─────────────────────────────────────────────────────────────

    def on_audio(self, start_sample: int, pcm: np.ndarray) -> None:
        self.buffer.write(start_sample, pcm)

    async def on_event(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "vad":
            self._on_vad(msg.get("event"), int(msg.get("sample", self.buffer.end)))
        elif kind == "stt":
            self._on_stt(int(msg.get("utterance", 0)), str(msg.get("text", ""))[:2000], bool(msg.get("final")))
        elif kind == "stt.flushed":
            if self.turn and msg.get("turn_id") == self.turn.id:
                self.turn.flushed.set()
        elif kind == "playback":
            self._on_playback(msg)
        elif kind == "text_turn":
            text = str(msg.get("text", "")).strip()[: self.cfg.max_text_turn_chars]
            if text:
                self._spawn(self._text_turn(text))
        elif kind == "interrupt":
            if self.reply:
                self.stats["interruptions"] += 1
                self._cancel_reply(self.reply, "button")
            self._refresh()
        elif kind == "configure":
            await self._configure(msg)
        elif kind == "client_log":
            self._client_log(msg)

    def _client_log(self, msg: dict) -> None:
        """Browser-side errors (names only), so failures on real devices are visible."""
        if self.client_logs >= CLIENT_LOG_LIMIT:
            return
        self.client_logs += 1
        details = {k: str(msg[k])[:160] for k in CLIENT_LOG_FIELDS if k in msg}
        log.info("[voice] session %s client %s", self.session_id, json.dumps(details))

    async def _configure(self, msg: dict) -> None:
        if msg.get("voice"):
            self.voice = str(msg["voice"])[:64]
        thread_id = msg.get("thread_id")
        if thread_id and thread_id != self.thread_id:
            allowed = await self.run_blocking("io", self.p.llm.authorize, self.user_id, str(thread_id))
            if not allowed:
                await self.send({"type": "error", "code": "thread", "message": "Thread not found"})
                return
            if self.reply:
                self._cancel_reply(self.reply, "thread-changed")
            if self.turn:
                self._drop_turn(self.turn, "thread-changed")
            self.thread_id = str(thread_id)
        self._refresh()

    # ── VAD and text ──────────────────────────────────────────────────────

    def _reply_active(self) -> bool:
        return bool(self.reply and not self.reply.finished and not self.reply.cancelled)

    def _after_question(self) -> bool:
        return self.last_question_at is not None and \
            self.clock.now() - self.last_question_at <= self.cfg.question_window_ms

    def _on_vad(self, event: str, sample: int) -> None:
        now = self.clock.now()
        turn = self.turn
        if event == "start":
            if turn is None:
                pad = int(self.cfg.vad_pre_speech_pad_ms * self.cfg.sample_rate / 1000)
                turn = self.turn = UserTurn(_new_id("turn"), max(0, sample - pad), now)
                for key, (u, whole, part, final, at) in list(self.orphans.items()):
                    if now - at <= self.cfg.orphan_text_ms:
                        turn.texts[key], turn.finals[key], turn.raw[key] = part, final, (u, whole)
                self.orphans.clear()
            else:
                turn.version += 1
                turn.speaking = True
                if turn.timer:
                    turn.timer.cancel()
                    turn.timer = None
                if turn.overlap and turn.overlap.drop_timer:
                    turn.overlap.drop_timer.cancel()
            if self._reply_active() and (turn.overlap is None or turn.overlap.decision == "resume"):
                self._open_overlap(turn)
            self._refresh()
        elif event in ("end", "misfire") and turn is not None:
            # A misfire is a very short sound: treated like the end of speech so
            # "yes" or "haan" is never lost when it has text.
            turn.speaking = False
            turn.end_sample = max(sample, turn.start_sample)
            turn.ended_at = now
            ov = turn.overlap
            if ov and ov.decision != "interrupt":
                if ov.decision == "resume":
                    self._schedule_overlap_drop(turn)
                else:
                    self._decide_overlap(turn, final=False)   # or the overlap timer does
            else:
                self._spawn(self._evaluate_end(turn, turn.version))

    def _open_overlap(self, turn: UserTurn) -> None:
        ov = turn.overlap = Overlap(self.reply.id, self._after_question())
        if self.reply.paused_at is None:
            self.reply.paused_at = self.clock.now()
        ov.timer = self.clock.call_later(self.cfg.overlap_decision_ms, lambda: self._decide_overlap(turn, final=True))
        # Text that arrived before the overlap opened
        self._decide_overlap(turn, final=False)

    def _part_of(self, utterance: int, text: str):
        """A recognizer can keep adding to a result after its turn was closed;
        only the words it adds count, as a new part. Returns (key, text)."""
        used = self.closed_utterances.get(utterance)
        if used is None:
            return utterance, text
        words, done = text.split(), len(used.split())
        if len(words) <= done:
            return None, ""                   # a revision of words already used
        return utterance + self.utterance_parts.get(utterance, 0) / 1000.0, " ".join(words[done:])

    def _on_stt(self, utterance: int, text: str, final: bool) -> None:
        text = text.strip()
        key, part = self._part_of(utterance, text)
        if key is None:
            return
        turn = self.turn
        if turn is None and self._reply_active() and self._stop_without_vad(utterance, text, part):
            return
        if turn is None:
            self.orphans[key] = (utterance, text, part, final, self.clock.now())
            return
        turn.texts[key] = part
        turn.raw[key] = (utterance, text)
        turn.finals[key] = final
        if turn.is_final():
            turn.final_event.set()
        else:
            turn.final_event.clear()
        ov = turn.overlap
        if ov and ov.decision != "interrupt":
            self._decide_overlap(turn, final=False)

    def _stop_without_vad(self, utterance: int, whole: str, part: str) -> bool:
        """A quiet "stop" can be recognised without the VAD having noticed it."""
        if not only_stop_words(without_echo(part, self._spoken_recently())):
            return False
        self.closed_utterances[utterance] = whole
        self.utterance_parts[utterance] = self.utterance_parts.get(utterance, 0) + 1
        self.stats["interruptions"] += 1
        self._cancel_reply(self.reply, "interrupted")
        return True

    def _spoken_recently(self) -> str:
        r = self.reply
        if not r:
            return ""
        started = [s for s in r.sentences if s.started_at is not None]
        return " ".join(s.text for s in started[-3:])

    def _decide_overlap(self, turn: UserTurn, final: bool) -> None:
        ov = turn.overlap
        if self.turn is not turn or ov is None or ov.decision == "interrupt":
            return
        text = without_echo(turn.text(), self._spoken_recently())
        # Done talking and the words are final: nothing more to wait for.
        final = final or (not turn.speaking and turn.is_final())
        verdict = classify_overlap(text, ov.after_question, final=final)
        if verdict in ("interrupt", "answer"):
            self._interrupt_from_overlap(turn, verdict, text)
        elif verdict == "resume" and ov.decision is None:
            ov.decision = "resume"
            self.stats["resumes"] += 1
            if self.reply and self.reply.id == ov.reply_id:
                self.reply.paused_at = None
            if self.reply and self.reply.id == ov.reply_id:
                self._emit({"type": "overlap.resume", "reply_id": ov.reply_id, "turn_id": turn.id})
            if not turn.speaking:
                self._schedule_overlap_drop(turn)
            self._refresh()

    def _schedule_overlap_drop(self, turn: UserTurn) -> None:
        """A backchannel ended: forget it unless meaningful words still arrive."""
        ov = turn.overlap
        if ov.drop_timer:
            ov.drop_timer.cancel()
        version = turn.version

        def drop():
            if self.turn is turn and turn.version == version and ov.decision == "resume" and not turn.speaking:
                self._drop_turn(turn, "backchannel")
        ov.drop_timer = self.clock.call_later(self.cfg.final_text_wait_ms + self.cfg.overlap_decision_ms, drop)

    def _interrupt_from_overlap(self, turn: UserTurn, verdict: str, text: str) -> None:
        ov = turn.overlap
        ov.decision = "interrupt"
        for timer in (ov.timer, ov.drop_timer):
            if timer:
                timer.cancel()
        self.stats["interruptions"] += 1
        reply = self.reply if self.reply and self.reply.id == ov.reply_id else None
        if reply:
            if not reply.playing and verdict == "interrupt" and not only_stop_words(text):
                # Nothing of the reply was heard: the user hadn't finished, so
                # what they add completes the same question.
                reply.merged = True
                turn.continues = (reply.turn_id, reply.user_text)
            self._cancel_reply(reply, "answer" if verdict == "answer" else "interrupted")
        if not turn.speaking:
            self._spawn(self._evaluate_end(turn, turn.version))
        self._refresh()

    # ── end of turn ───────────────────────────────────────────────────────

    def _stale(self, turn: UserTurn, version: int) -> bool:
        return self.closed or self.turn is not turn or turn.version != version or turn.speaking

    async def _evaluate_end(self, turn: UserTurn, version: int) -> None:
        probability = None
        if self.p.turn_detector is not None:
            audio = self.buffer.read(turn.start_sample, turn.end_sample)
            if len(audio):
                began = self.clock.now()
                probability = await self._turn_probability(audio)
                turn.smart_turn_ms = self.clock.now() - began
        if self._stale(turn, version):
            return
        turn.smart_turn = probability
        elapsed = self.clock.now() - turn.ended_at
        if probability is None:
            wait = self.cfg.fallback_silence_ms - elapsed
        elif probability >= self.cfg.smart_turn_threshold:
            wait = 0
        else:
            wait = self.cfg.incomplete_silence_ms - elapsed
        if turn.timer:
            turn.timer.cancel()
        turn.timer = self.clock.call_later(wait, lambda: self._spawn(self._commit(turn, version)))

    async def _turn_probability(self, audio: np.ndarray) -> Optional[float]:
        """None when the model fails or too many others are waiting for it."""
        task = asyncio.ensure_future(self.run_blocking("turn", self.p.turn_detector.probability, audio))
        done = asyncio.Event()
        task.add_done_callback(lambda _: done.set())
        try:
            if not await self.clock.wait(done, self.cfg.smart_turn_wait_ms):
                log.info("[voice] Smart Turn is busy, using the silence timeout")
                return None
            return task.result()
        except Exception as exc:
            log.warning("Smart Turn failed, using the silence timeout: %s", exc)
            return None
        finally:
            task.cancel()                     # leaves the queue if it hasn't started

    async def _commit(self, turn: UserTurn, version: int) -> None:
        if self._stale(turn, version):
            return
        # Even when every result so far is final, the recognizer may still be
        # working on the last words: ask the browser to report everything,
        # and wait at most final_text_wait_ms (then the latest interim text).
        turn.flushed.clear()
        await self.send({"type": "stt.finalize", "turn_id": turn.id})
        await self.clock.wait(turn.flushed, self.cfg.final_text_wait_ms)
        if self._stale(turn, version):
            return
        text = turn.text()
        ov = turn.overlap
        if ov:
            text = without_echo(text, self._spoken_recently())
        elif self.clock.now() - self.recent_spoken[1] < 3000:
            text = without_echo(text, self.recent_spoken[0])
        if ov and ov.decision != "interrupt":
            verdict = classify_overlap(text, ov.after_question, final=True)
            if verdict == "resume":
                self._drop_turn(turn, "backchannel")
                return
            self._interrupt_from_overlap(turn, verdict, text)
        if ov and only_stop_words(text):
            # "stop" / "ruko" on its own: the reply is cancelled, nothing to answer.
            self._drop_turn(turn, "stopped")
            return
        audio = self.buffer.read(turn.start_sample, turn.end_sample)
        backup = None
        if not text and self.p.emotion is not None and len(audio) >= self.cfg.sensevoice_min_sec * self.cfg.sample_rate:
            backup = await self._backup_transcript(audio)
            if self._stale(turn, version):
                return
            if backup is not None and backup.language == "en" and _latin_only(backup.text):
                text = backup.text.strip()
        if not text:
            self._drop_turn(turn, "no-text")
            return
        committed_at = self.clock.now()
        self._close_turn(turn)
        self.stats["turns"] += 1
        event = {"type": "turn", "turn_id": turn.id, "thread_id": self.thread_id, "text": text,
                 "utterances": sorted(turn.texts)}
        if turn.continues:
            previous_id, previous_text = turn.continues
            text = f"{previous_text} {text}"
            event.update(text=text, replaces_turn=previous_id, replaces_text=previous_text)
        await self.send(event)
        self._spawn(self._analyse_tone(text, audio, backup))
        timings = {"speech_end": turn.ended_at, "commit": committed_at,
                   "smart_turn_ms": round(turn.smart_turn_ms), "smart_turn_p": turn.smart_turn}
        await self._start_reply(turn.id, text, timings)

    async def _backup_transcript(self, audio):
        task = asyncio.ensure_future(self.run_blocking("emotion", self.p.emotion.analyse, audio))
        done = asyncio.Event()
        task.add_done_callback(lambda _: done.set())
        if not await self.clock.wait(done, self.cfg.stt_backup_timeout_ms):
            return None
        try:
            return task.result()
        except Exception as exc:
            log.warning("SenseVoice backup transcript failed: %s", exc)
            return None

    def _cancel_timers(self, turn: UserTurn) -> None:
        for timer in (turn.timer, turn.overlap and turn.overlap.timer, turn.overlap and turn.overlap.drop_timer):
            if timer:
                timer.cancel()

    def _close_turn(self, turn: UserTurn) -> None:
        self._cancel_timers(turn)
        for u, whole in turn.raw.values():
            if len(whole.split()) > len(self.closed_utterances.get(u, "").split()):
                self.closed_utterances[u] = whole
                self.utterance_parts[u] = self.utterance_parts.get(u, 0) + 1
        if self.turn is turn:
            self.turn = None
        self._refresh()

    def _drop_turn(self, turn: UserTurn, reason: str) -> None:
        self._close_turn(turn)
        self.stats["dropped"] += 1
        self._emit({"type": "turn.dropped", "turn_id": turn.id, "reason": reason, "utterances": sorted(turn.texts)})

    async def _text_turn(self, text: str) -> None:
        if self.turn:
            self._drop_turn(self.turn, "typed")
        turn_id = _new_id("turn")
        self.stats["turns"] += 1
        await self.send({"type": "turn", "turn_id": turn_id, "thread_id": self.thread_id, "text": text,
                         "utterances": [], "typed": True})
        self.tone.update(text)
        await self._start_reply(turn_id, text, {"commit": self.clock.now()})

    # ── tone ──────────────────────────────────────────────────────────────

    async def _analyse_tone(self, text: str, audio: np.ndarray, sensevoice=None) -> None:
        cfg = self.cfg
        if sensevoice is None and self.p.emotion is not None and len(audio) >= cfg.sensevoice_min_sec * cfg.sample_rate:
            try:
                clip = audio[-int(cfg.sensevoice_max_sec * cfg.sample_rate):]
                sensevoice = await self.run_blocking("emotion", self.p.emotion.analyse, clip)
            except Exception as exc:
                log.warning("SenseVoice failed, continuing without it: %s", exc)
        words = len(text.split())
        try:
            measures = await self.run_blocking("emotion", prosody.analyse, audio, words)
            z = self.baseline.compare(measures)
            rate = measures.rate_wps
        except Exception as exc:
            log.warning("Prosody failed: %s", exc)
            z, rate = {}, 0.0
        tone = self.tone.update(text, sensevoice, z, rate)
        log.info("[voice] tone %s sensevoice=%s", json.dumps(tone.as_dict()),
                 sensevoice and f"{sensevoice.language}/{sensevoice.emotion}/{sensevoice.event}")

    # ── replies ───────────────────────────────────────────────────────────

    async def _start_reply(self, turn_id: str, text: str, timings: dict) -> None:
        async with self.reply_lock:
            if self.reply:
                self._cancel_reply(self.reply, "superseded")
            if self.cleanups:                 # what was heard must be saved first
                await asyncio.gather(*[asyncio.shield(t) for t in list(self.cleanups)], return_exceptions=True)
            if self.closed:
                return
            reply = Reply(_new_id("reply"), turn_id, text, self.clock.now(), timings=dict(timings))
            reply.timings["reply_start"] = reply.started_at
            self.reply = reply
            await self.send({"type": "reply.start", "reply_id": reply.id, "turn_id": turn_id, "thread_id": self.thread_id})
            self._refresh()
            task = self._spawn(self._run_reply(reply))
            reply.tasks.add(task)

    async def _run_reply(self, reply: Reply) -> None:
        hint = self.tone.hint(self.cfg.tone_min_confidence)
        rate = self.tone.speech_rate(self.cfg)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        thread_id = self.thread_id

        def worker():
            try:
                for event in self.p.llm.stream(reply.user_text, thread_id, hint, reply.stop):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:
                log.warning("[voice] reply %s: %s: %s", reply.id, type(exc).__name__, exc)
                loop.call_soon_threadsafe(queue.put_nowait, ("error", "Something went wrong. Please try again."))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("_end", None))

        reply.worker = asyncio.ensure_future(self.run_blocking("llm", worker))
        sender = self._spawn(self._send_audio(reply, rate))
        reply.tasks.add(sender)
        position, error = 0, None
        while True:
            kind, payload = await queue.get()
            if reply.cancelled:
                return
            if kind == "token":
                if "first_token" not in reply.timings:
                    reply.timings["first_token"] = self.clock.now()
                reply.full_text += payload
                await self.send({"type": "reply.delta", "reply_id": reply.id, "text": payload})
                chunks, position = take_chunks(reply.full_text, position)
                for chunk in chunks:
                    self._add_sentence(reply, chunk, rate)
            elif kind == "status":
                await self.send({"type": "reply.status", "reply_id": reply.id, "status": payload})
            elif kind == "error":
                error = str(payload)
                break
            elif kind in ("done", "_end"):
                break
        chunks, position = take_chunks(reply.full_text, position, flush=True)
        for chunk in chunks:
            self._add_sentence(reply, chunk, rate)
        reply.llm_done = True
        reply.more.set()
        if error:
            log.warning("[voice] reply %s failed: %s", reply.id, error)
            reply.error = error
            if not reply.sentences:            # say it: the user may not be looking at the screen
                self._add_sentence(reply, error, rate)
        await self.send({"type": "reply.text_done", "reply_id": reply.id, "text": reply.full_text})
        if not reply.sentences:
            self._finish_reply(reply, error=error or "The assistant didn't return a response.")

    def _add_sentence(self, reply: Reply, text: str, rate: str) -> None:
        sentence = Sentence(len(reply.sentences), text)
        sentence.task = self._spawn(self._synthesize(sentence.text, rate))
        reply.tasks.add(sentence.task)
        reply.sentences.append(sentence)
        reply.more.set()

    async def _synthesize(self, text: str, rate: str):
        if self.voice == "browser":
            return None
        spoken = strip_markdown(text)
        async with self.tts_slots:
            for attempt in (1, 2):
                try:
                    return await self.p.tts.synthesize(spoken, self.voice, rate)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if attempt == 2:
                        log.warning("TTS failed, the browser will speak this sentence: %s", exc)
        return None

    async def _send_audio(self, reply: Reply, rate: str) -> None:
        index = 0
        while not reply.cancelled:
            if index >= len(reply.sentences):
                if reply.llm_done:
                    break
                reply.more.clear()
                await reply.more.wait()
                continue
            sentence = reply.sentences[index]
            result = await sentence.task
            if reply.cancelled:
                return
            if result is not None:
                sentence.words = result.words
                header = {"type": "reply.audio", "reply_id": reply.id, "seq": sentence.seq,
                          "text": sentence.text, "words": result.words, "mime": result.mime}
                await self._send_bytes(pack_audio(header, result.audio))
            else:
                await self.send({"type": "reply.speak", "reply_id": reply.id, "seq": sentence.seq,
                                 "text": strip_markdown(sentence.text)})
            reply.timings.setdefault("first_audio", self.clock.now())
            index += 1
        if not reply.cancelled and reply.sentences:
            reply.audio_done = True
            await self.send({"type": "reply.audio_done", "reply_id": reply.id, "last_seq": len(reply.sentences) - 1})
            self._maybe_finished(reply)

    def _on_playback(self, msg: dict) -> None:
        reply_id = msg.get("reply_id")
        event = msg.get("event")
        reply = self.reply if self.reply and self.reply.id == reply_id else self.finished_replies.get(reply_id)
        if reply is None:
            return
        if event == "heard":
            reply.heard_text = str(msg.get("text", ""))[:20000]
            reply.heard_event.set()
            return
        if reply.cancelled or reply.finished:
            return
        seq = msg.get("seq")
        sentence = reply.sentences[seq] if isinstance(seq, int) and 0 <= seq < len(reply.sentences) else None
        if event == "started" and sentence:
            sentence.started_at = self.clock.now()
            if not reply.playing:
                reply.playing = True
                reply.timings["playback_start"] = self.clock.now()
                self._log_timings(reply)
            if sentence.text.rstrip().endswith("?"):
                self.last_question_at = self.clock.now()
            self._refresh()
        elif event == "finished" and sentence:
            reply.played.add(seq)
            if sentence.text.rstrip().endswith("?"):
                self.last_question_at = self.clock.now()
            self._maybe_finished(reply)

    def _maybe_finished(self, reply: Reply) -> None:
        if reply.audio_done and len(reply.played) >= len(reply.sentences):
            self._finish_reply(reply)

    def _finish_reply(self, reply: Reply, error: Optional[str] = None) -> None:
        if reply.finished or reply.cancelled:
            return
        error = error or reply.error
        reply.finished = True
        self._remember(reply)
        self.recent_spoken = (" ".join(s.text for s in reply.sentences[-3:]), self.clock.now())
        event = {"type": "reply.end", "reply_id": reply.id, "turn_id": reply.turn_id,
                 "text": reply.full_text, "interrupted": False}
        if error:
            event["error"] = error
        self._emit(event)
        if self.reply is reply:
            self.reply = None
        self._refresh()

    def _remember(self, reply: Reply) -> None:
        self.finished_replies[reply.id] = reply
        while len(self.finished_replies) > 8:
            self.finished_replies.pop(next(iter(self.finished_replies)))

    def _cancel_reply(self, reply: Reply, reason: str, report_wait: bool = True) -> None:
        if reply.cancelled or reply.finished:
            return
        reply.cancelled = True
        reply.cut_at = reply.paused_at if reply.paused_at is not None else self.clock.now()
        reply.stop.set()
        reply.more.set()
        for task in reply.tasks:
            task.cancel()
        self.stats["cancelled"] += 1
        self._remember(reply)
        if self.reply is reply:
            self.reply = None
        self._emit({"type": "cancel", "reply_id": reply.id, "reason": reason})
        cleanup = self._spawn(self._save_heard(reply, report_wait), keep=True)
        self.cleanups.add(cleanup)
        cleanup.add_done_callback(self.cleanups.discard)
        self._refresh()

    def _estimate_heard(self, reply: Reply) -> str:
        """Fallback when the browser doesn't report: finished sentences, plus the
        words of the current one that should have played by now."""
        parts = []
        for s in reply.sentences:
            if s.seq in reply.played:
                parts.append(s.text)
            elif s.started_at is not None:
                elapsed = (reply.cut_at if reply.cut_at is not None else self.clock.now()) - s.started_at
                if s.words:
                    parts.extend(w[0] for w in s.words if w[2] <= elapsed)
                else:
                    duration = max(1.0, len(s.text) * 65.0)     # ~15 characters a second
                    parts.append(s.text[: int(len(s.text) * min(1.0, elapsed / duration))].rsplit(" ", 1)[0])
                break
        return " ".join(p for p in parts if p).strip()

    async def _save_heard(self, reply: Reply, report_wait: bool) -> None:
        if report_wait and reply.playing:
            await self.clock.wait(reply.heard_event, self.cfg.heard_report_wait_ms)
        heard = reply.heard_text if reply.heard_text is not None else self._estimate_heard(reply)
        if reply.worker is not None:
            try:
                await reply.worker             # the agent stops at its next step
            except Exception:
                pass
        try:
            if reply.merged:              # asked again, together with what the user added
                await self.run_blocking("io", self.p.llm.forget_turn, self.thread_id, reply.user_text)
            elif reply.full_text.strip():
                await self.run_blocking("io", self.p.llm.record_heard, self.thread_id, reply.user_text, heard)
        except Exception as exc:
            log.warning("Couldn't save the heard text: %s", exc)
        await self.send({"type": "reply.end", "reply_id": reply.id, "turn_id": reply.turn_id,
                         "text": heard, "heard_text": heard, "interrupted": True})

    def _log_timings(self, reply: Reply) -> None:
        t = reply.timings
        base = t.get("speech_end") or t.get("commit")

        def since(key):
            return round(t[key] - base) if key in t and base is not None else None
        log.info("[voice] timing %s", json.dumps({
            "reply_id": reply.id, "smart_turn_ms": t.get("smart_turn_ms"), "smart_turn_p": t.get("smart_turn_p"),
            "commit": since("commit"), "first_token": since("first_token"), "first_audio": since("first_audio"),
            "playback_start": since("playback_start"),
        }))

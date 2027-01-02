"""
VoiceSession (server-side turn taking) with a fake clock, a fake agent, fake
TTS and fake models: no network, no models, no microphone.

Run: pytest tests/test_voice_session.py -q
"""
import asyncio
import heapq
import itertools
import json
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from voice.config import VoiceConfig
from voice.providers import Providers, SpeechAudio
from voice.session import VoiceSession

pytestmark = pytest.mark.asyncio


# ── fakes ────────────────────────────────────────────────────────────────────

class Handle:
    def __init__(self):
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


async def settle(rounds=8):
    for _ in range(rounds):
        await asyncio.sleep(0.003)


async def until(condition, what="condition"):
    for _ in range(400):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


class FakeClock:
    """Time only moves when a test calls advance()."""

    def __init__(self):
        self.t = 0.0
        self.queue = []
        self.order = itertools.count()

    def now(self):
        return self.t

    def call_later(self, ms, fn):
        handle = Handle()
        heapq.heappush(self.queue, (self.t + max(0.0, ms), next(self.order), fn, handle))
        return handle

    async def wait(self, event, ms):
        if event.is_set():
            return True
        done = asyncio.get_running_loop().create_future()

        def finish(value):
            if not done.done():
                done.set_result(value)

        timer = self.call_later(ms, lambda: finish(False))
        waiter = asyncio.ensure_future(event.wait())
        waiter.add_done_callback(lambda w: None if w.cancelled() else finish(True))
        try:
            return await done
        finally:
            timer.cancel()
            waiter.cancel()

    async def advance(self, ms):
        target = self.t + ms
        while True:
            await settle()
            while self.queue and self.queue[0][3].cancelled:
                heapq.heappop(self.queue)
            if not self.queue or self.queue[0][0] > target:
                break
            due, _, fn, _ = heapq.heappop(self.queue)
            self.t = max(self.t, due)
            fn()
        self.t = target
        await settle()


class FakeLLM:
    def __init__(self, log):
        self.replies = []          # token lists, one per call
        self.calls = []            # (text, thread_id, hint)
        self.stops = []
        self.heard = []            # (thread_id, user_text, heard_text)
        self.forgotten = []        # (thread_id, user_text)
        self.gate = None           # threading.Event: hold the next reply after its first token
        self.log = log

    def stream(self, text, thread_id, hint, stop):
        self.calls.append((text, thread_id, hint))
        self.stops.append(stop)
        self.log.append(("llm", text))
        tokens = self.replies.pop(0) if self.replies else ["Okay, done."]
        gate, self.gate = self.gate, None                # holds this reply only
        for i, token in enumerate(tokens):
            if stop.is_set():
                break
            yield ("token", token)
            if i == 0 and gate is not None:
                deadline = time.monotonic() + 5          # never hang a failing test
                while not gate.wait(0.005) and not stop.is_set() and time.monotonic() < deadline:
                    pass
        yield ("done", None)

    def record_heard(self, thread_id, user_text, heard_text):
        self.heard.append((thread_id, user_text, heard_text))
        self.log.append(("heard", heard_text))

    def forget_turn(self, thread_id, user_text):
        self.forgotten.append((thread_id, user_text))
        self.log.append(("forget", user_text))

    def authorize(self, user_id, thread_id):
        return thread_id != "someone-elses"


class FakeTTS:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.gates = {}            # sentence text → asyncio.Event to hold it

    async def synthesize(self, text, voice, rate):
        self.calls.append((text, voice, rate))
        gate = self.gates.get(text)
        if gate:
            await gate.wait()
        if self.fail:
            raise RuntimeError("tts down")
        words = [[w, i * 300, i * 300 + 250] for i, w in enumerate(text.split())]
        return SpeechAudio(("mp3:" + text).encode(), "audio/mpeg", words)


class FakeTurn:
    def __init__(self, probabilities, fail=False, delay=0.0):
        self.probabilities = list(probabilities)
        self.fail = fail
        self.delay = delay
        self.lengths = []

    def probability(self, audio):
        self.lengths.append(len(audio))
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model broken")
        return self.probabilities.pop(0) if len(self.probabilities) > 1 else self.probabilities[0]


class FakeEmotion:
    def __init__(self, emotion="NEUTRAL", score=0.9, fail=False):
        self.emotion, self.score, self.fail = emotion, score, fail
        self.calls = 0

    def analyse(self, audio):
        self.calls += 1
        time.sleep(0.02)
        if self.fail:
            raise RuntimeError("sensevoice broken")
        rest = {"NEUTRAL": 1 - self.score} if self.emotion != "NEUTRAL" else {}
        return SimpleNamespace(language="en", emotion=self.emotion, emotion_scores={self.emotion: self.score, **rest},
                               event="Speech", event_scores={}, text="")


class Harness:
    def __init__(self, turn=None, emotion=None, voice="en-US-AriaNeural", threaded=("llm", "emotion"),
                 auto_flush=True):
        self.clock = FakeClock()
        self.events, self.audio, self.log = [], [], []
        self.llm, self.tts = FakeLLM(self.log), FakeTTS()
        self.turn = turn if turn is not None else FakeTurn([0.9])
        self.config = VoiceConfig()
        self.sample = 0
        self.next_utterance = 1
        loop = asyncio.get_running_loop()

        async def send_json(event):
            self.events.append(event)
            if event.get("type") == "stt.finalize" and auto_flush:      # like the browser
                await self.session.on_event({"type": "stt.flushed", "turn_id": event["turn_id"]})

        async def send_bytes(data):
            n = struct.unpack_from("<I", data)[0]
            header = json.loads(data[4:4 + n])
            header["audio"] = data[4 + n:]
            self.audio.append(header)
            self.events.append(header)

        async def run_blocking(kind, fn, *args):
            if kind in threaded:
                return await loop.run_in_executor(None, fn, *args)
            return fn(*args)

        self.session = VoiceSession(
            session_id="s1", user_id=1, thread_id="t1", voice=voice, send_json=send_json,
            send_bytes=send_bytes, clock=self.clock, run_blocking=run_blocking,
            providers=Providers(llm=self.llm, tts=self.tts, turn_detector=self.turn, emotion=emotion),
            config=self.config)

    # input helpers
    async def start(self):
        await self.session.start()
        await settle()

    async def event(self, **msg):
        await self.session.on_event(msg)
        await settle()

    async def vad(self, event):
        await self.event(type="vad", event=event, sample=self.sample)

    async def stt(self, utterance, text, final=True):
        await self.event(type="stt", utterance=utterance, text=text, final=final)

    def mic(self, ms):
        n = int(ms * 16)
        self.session.on_audio(self.sample, (np.random.randn(n) * 2000).astype(np.int16))
        self.sample += n

    async def say(self, text, final=True, misfire=False, speech_ms=400):
        """Speech start → recognised text → speech_ms of audio → speech end."""
        utterance = self.next_utterance
        self.next_utterance += 1
        await self.vad("start")
        if text is not None:
            await self.stt(utterance, text, final)
        self.mic(speech_ms)
        await self.clock.advance(speech_ms)
        await self.vad("misfire" if misfire else "end")
        return utterance

    async def playback(self, event, reply_id, seq):
        await self.event(type="playback", event=event, reply_id=reply_id, seq=seq)

    # output helpers
    def of(self, kind):
        return [e for e in self.events if e.get("type") == kind]

    def states(self):
        return [e["state"] for e in self.of("state")]

    def audio_for(self, reply_id):
        return [a for a in self.audio if a["reply_id"] == reply_id]

    async def ask(self, question, tokens):
        """A committed question whose reply has started playing; returns the reply id."""
        self.llm.replies.append(tokens)
        await self.say(question)
        await self.clock.advance(0)
        await until(lambda: self.of("reply.start") and self.audio_for(self.of("reply.start")[-1]["reply_id"]),
                    "first audio")
        reply_id = self.of("reply.start")[-1]["reply_id"]
        await self.playback("started", reply_id, 0)
        return reply_id

    async def play_out(self, reply_id):
        await until(lambda: self.of("reply.audio_done"), "audio done")
        for header in self.audio_for(reply_id):
            await self.playback("started", reply_id, header["seq"])
            await self.playback("finished", reply_id, header["seq"])


LONG = ["Python is a programming language. It", " was created by Guido. ", "It is popular."]


# ── end of turn ──────────────────────────────────────────────────────────────

async def test_complete_turn_commits_at_once_and_reply_plays_in_order():
    h = Harness(turn=FakeTurn([0.9]))
    await h.start()
    h.llm.replies.append(["Python is a ", "language. ", "It is popular."])
    await h.say("what is python")
    await h.clock.advance(0)
    await until(lambda: h.of("reply.audio_done"), "reply audio")

    assert [t["text"] for t in h.of("turn")] == ["what is python"]
    assert h.llm.calls[0][:2] == ("what is python", "t1")
    reply_id = h.of("reply.start")[0]["reply_id"]
    assert [(a["seq"], a["text"]) for a in h.audio_for(reply_id)] == [
        (0, "Python is a language."), (1, "It is popular.")]
    assert h.audio[0]["words"][0] == ["Python", 0, 250]
    assert h.of("reply.text_done")[0]["text"] == "Python is a language. It is popular."

    await h.play_out(reply_id)
    end = h.of("reply.end")[-1]
    assert end["interrupted"] is False and end["text"] == "Python is a language. It is popular."
    assert h.states() == ["listening", "thinking", "speaking", "listening"]
    assert all("session_id" in e and "ts" in e for e in h.events if "type" in e and e["type"] != "reply.audio")


async def test_incomplete_turn_commits_after_two_seconds_of_silence():
    h = Harness(turn=FakeTurn([0.2]))
    await h.start()
    await h.say("so what I want is")
    await h.clock.advance(1900)
    assert not h.of("turn")
    await h.clock.advance(150)
    assert [t["text"] for t in h.of("turn")] == ["so what I want is"]


async def test_new_speech_cancels_pending_commit_and_reruns_on_whole_turn():
    h = Harness(turn=FakeTurn([0.2, 0.9]))
    await h.start()
    await h.say("what is a decorator")
    await h.clock.advance(800)
    assert not h.of("turn")
    await h.say("in python")
    await h.clock.advance(0)
    await until(lambda: h.of("turn"))
    assert [t["text"] for t in h.of("turn")] == ["what is a decorator in python"]
    assert len(h.turn.lengths) == 2 and h.turn.lengths[1] > h.turn.lengths[0]   # whole turn, both parts
    await h.clock.advance(3000)
    assert len(h.of("turn")) == 1 and len(h.llm.calls) == 1


async def test_stale_smart_turn_result_is_ignored():
    h = Harness(turn=FakeTurn([0.9], delay=0.05), threaded=("llm", "emotion", "turn"))
    await h.start()
    await h.vad("start")
    await h.stt(1, "what is", final=True)
    h.mic(300)
    await h.vad("end")            # Smart Turn starts on "what is"...
    await h.vad("start")          # ...but the user keeps talking
    await h.stt(2, "a closure", final=True)
    await asyncio.sleep(0.12)
    await h.clock.advance(0)
    assert not h.of("turn")       # the result for the old version was dropped
    h.mic(300)
    await h.vad("end")
    await asyncio.sleep(0.12)
    await h.clock.advance(0)
    await until(lambda: h.of("turn"))
    assert [t["text"] for t in h.of("turn")] == ["what is a closure"]


async def test_asks_the_browser_for_its_last_words_before_committing():
    h = Harness(auto_flush=False)
    await h.start()
    u = await h.say("what is the capital of", final=True)     # all final so far...
    await h.clock.advance(0)
    assert h.of("stt.finalize") and not h.of("turn")
    await h.stt(u + 1, "France", final=True)                    # ...but one more word was coming
    await h.event(type="stt.flushed", turn_id=h.of("stt.finalize")[0]["turn_id"])
    await until(lambda: h.of("turn"))
    assert h.of("turn")[0]["text"] == "what is the capital of France"


async def test_waits_for_final_text():
    h = Harness(auto_flush=False)
    await h.start()
    u = await h.say("hello there", final=False)
    await h.clock.advance(0)
    assert h.of("stt.finalize") and not h.of("turn")
    await h.stt(u, "hello there friend", final=True)
    await h.event(type="stt.flushed", turn_id=h.of("stt.finalize")[0]["turn_id"])
    await until(lambda: h.of("turn"))
    assert h.of("turn")[0]["text"] == "hello there friend"


async def test_uses_latest_interim_text_after_300_ms():
    h = Harness(auto_flush=False)
    await h.start()
    await h.say("tell me a joke", final=False)
    await h.clock.advance(250)
    assert not h.of("turn")
    await h.clock.advance(100)
    assert h.of("turn")[0]["text"] == "tell me a joke"


async def test_empty_turn_is_never_committed():
    h = Harness()
    await h.start()
    await h.say(None)
    await h.clock.advance(1000)
    assert not h.of("turn") and not h.llm.calls
    assert h.of("turn.dropped")[0]["reason"] == "no-text"


async def test_same_turn_is_never_committed_twice():
    h = Harness()
    await h.start()
    u = await h.say("hi there")
    await h.clock.advance(0)
    await until(lambda: h.of("turn"))
    await h.stt(u, "hi there", final=True)     # late duplicate from the recognizer
    await h.vad("end")
    await h.vad("misfire")
    await h.clock.advance(5000)
    assert len(h.of("turn")) == 1 and len(h.llm.calls) == 1


@pytest.mark.parametrize("word", ["yes", "no", "haan", "हाँ"])
async def test_short_answers_survive_a_vad_misfire(word):
    h = Harness()
    await h.start()
    await h.say(word, misfire=True, speech_ms=150)
    await h.clock.advance(0)
    await until(lambda: h.of("turn"))
    assert h.of("turn")[0]["text"] == word


async def test_smart_turn_failure_falls_back_to_silence_timeout():
    h = Harness(turn=FakeTurn([0.9], fail=True))
    await h.start()
    await h.say("hello")
    await h.clock.advance(1100)
    assert not h.of("turn")
    await h.clock.advance(200)
    assert h.of("turn")[0]["text"] == "hello"


async def test_question_finished_after_a_pause_is_one_turn():
    """Smart Turn thought the user was done, but they kept talking before
    hearing any of the reply: the two parts are asked as one question."""
    h = Harness()
    await h.start()
    h.llm.gate = threading.Event()                     # the agent is still thinking
    h.llm.replies.append(["Planes fly because of lift."])
    await h.say("explain how airplanes fly")
    await h.clock.advance(0)
    await until(lambda: h.of("reply.start"))
    h.llm.replies.append(["In detail: lift, weight, thrust and drag."])
    await h.say("in detail please")
    assert h.of("cancel")
    await h.clock.advance(0)
    await until(lambda: len(h.llm.calls) == 2, "merged question")
    assert h.llm.calls[1][0] == "explain how airplanes fly in detail please"
    assert h.llm.forgotten == [("t1", "explain how airplanes fly")] and not h.llm.heard
    assert [k for k, _ in h.log] == ["llm", "forget", "llm"]
    merged = h.of("turn")[1]
    assert merged["text"] == "explain how airplanes fly in detail please"
    assert merged["replaces_text"] == "explain how airplanes fly"


async def test_stop_while_thinking_is_not_merged():
    h = Harness()
    await h.start()
    h.llm.gate = threading.Event()
    h.llm.replies.append(["Planes fly because of lift."])
    await h.say("explain how airplanes fly")
    await h.clock.advance(0)
    await until(lambda: h.of("reply.start"))
    await h.say("stop")
    await h.clock.advance(0)
    await h.clock.advance(1000)
    assert h.of("turn.dropped")[-1]["reason"] == "stopped"
    assert not h.llm.forgotten and len(h.llm.calls) == 1


async def test_words_added_to_an_old_result_start_a_new_turn():
    """Some recognizers keep adding to a result after a pause; the words that
    were already used aren't used twice, the new ones aren't lost."""
    h = Harness()
    await h.start()
    await h.say("hello there")                          # utterance 1
    await h.clock.advance(0)
    await until(lambda: h.of("reply.audio_done"))
    await h.play_out(h.of("reply.start")[0]["reply_id"])
    await h.vad("start")
    await h.stt(1, "hello there what is rust", final=False)
    h.mic(400)
    await h.vad("end")
    await h.clock.advance(400)
    await until(lambda: len(h.of("turn")) == 2)
    assert h.of("turn")[1]["text"] == "what is rust"


# ── interruptions ────────────────────────────────────────────────────────────

async def test_stop_word_interrupts_and_keeps_only_what_was_heard():
    h = Harness()
    await h.start()
    h.llm.gate = threading.Event()                    # the agent is still writing
    reply_id = await h.ask("what is python", LONG)
    assert h.states()[-1] == "speaking"

    await h.vad("start")
    assert h.states()[-1] == "overlap"
    await h.stt(9, "stop", final=False)
    cancel = h.of("cancel")
    assert cancel and cancel[0]["reply_id"] == reply_id and cancel[0]["reason"] == "interrupted"
    await until(lambda: h.llm.stops[0].is_set(), "agent stopped")

    await h.event(type="playback", event="heard", reply_id=reply_id, text="Python is a")
    h.mic(300)
    await h.vad("end")
    await h.clock.advance(0)
    await until(lambda: h.llm.heard, "heard text saved")
    assert h.llm.heard == [("t1", "what is python", "Python is a")]
    end = [e for e in h.of("reply.end") if e["reply_id"] == reply_id][0]
    assert end["interrupted"] is True and end["heard_text"] == "Python is a"
    await h.clock.advance(1000)
    assert h.of("turn.dropped")[-1]["reason"] == "stopped"     # "stop" alone isn't a question
    assert len(h.llm.calls) == 1
    assert h.states()[-1] == "listening"


async def test_two_meaningful_words_interrupt_and_next_reply_waits_for_saved_history():
    h = Harness()
    await h.start()
    h.llm.gate = threading.Event()
    reply_id = await h.ask("what is python", LONG)
    await h.clock.advance(1000)                        # 1 s of the first sentence played
    h.llm.replies.append(["Java is a language too."])
    await h.say("tell me about java")
    assert h.of("cancel")[0]["reply_id"] == reply_id
    await h.clock.advance(0)
    await h.clock.advance(800)                         # no report from the browser: estimated
    await until(lambda: len(h.llm.calls) == 2, "second reply")
    assert h.llm.calls[1][0] == "tell me about java"
    assert [k for k, _ in h.log] == ["llm", "heard", "llm"]            # history saved first
    assert h.llm.heard[0][2] == "Python is a"           # words finished when playback paused


async def test_backchannel_resumes_the_reply():
    h = Harness()
    await h.start()
    reply_id = await h.ask("what is python", LONG)
    await h.say("hmm", final=False)                    # more words may still come
    assert h.states()[-1] == "overlap"
    await h.clock.advance(300)                         # 700 ms after the speech started
    assert h.of("overlap.resume") and not h.of("cancel")
    assert h.states()[-1] == "speaking"
    await h.clock.advance(1100)
    assert h.of("turn.dropped")[-1]["reason"] == "backchannel"
    await h.play_out(reply_id)
    assert h.of("reply.end")[-1]["interrupted"] is False
    assert len(h.llm.calls) == 1 and not h.of("turn")[1:]


async def test_noise_without_text_resumes():
    h = Harness()
    await h.start()
    await h.ask("what is python", LONG)
    await h.say(None)                                  # a cough
    await h.clock.advance(300)
    assert h.of("overlap.resume") and not h.of("cancel")


async def test_okay_after_a_question_is_an_answer():
    h = Harness()
    await h.start()
    reply_id = await h.ask("help me", ["Do you want an example? I", " can show one in Python."])
    await h.playback("finished", reply_id, 0)          # the question was asked
    await h.playback("started", reply_id, 1)
    h.llm.replies.append(["Here it is."])
    await h.say("okay")
    assert h.of("cancel")[0]["reason"] == "answer"
    await h.clock.advance(0)
    await h.clock.advance(800)
    await until(lambda: len(h.llm.calls) == 2, "answer sent to the agent")
    assert h.llm.calls[1][0] == "okay"


async def test_okay_without_a_question_is_a_backchannel():
    h = Harness()
    await h.start()
    await h.ask("what is python", LONG)
    await h.say("okay")
    await h.clock.advance(300)
    assert h.of("overlap.resume") and not h.of("cancel")


async def test_meaningful_words_after_a_resume_interrupt():
    h = Harness()
    await h.start()
    await h.ask("what is python", LONG)
    await h.vad("start")
    await h.stt(7, "hmm", final=False)
    await h.clock.advance(700)
    assert h.of("overlap.resume") and not h.of("cancel")
    await h.stt(7, "hmm actually tell me about rust", final=False)
    assert h.of("cancel")


async def test_echo_of_the_assistant_is_not_an_interruption():
    h = Harness()
    await h.start()
    await h.ask("what is python", LONG)
    await h.say("python is a programming language")    # the speakers, picked up by the mic
    await h.clock.advance(300)
    assert h.of("overlap.resume") and not h.of("cancel")


async def test_late_audio_from_a_cancelled_reply_is_dropped():
    h = Harness()
    await h.start()
    gate = asyncio.Event()
    h.tts.gates["It was created by Guido."] = gate
    reply_id = await h.ask("what is python", LONG)
    await h.event(type="interrupt")
    assert h.of("cancel")[0]["reason"] == "button"
    gate.set()
    await settle()
    await h.clock.advance(1000)
    assert [a["seq"] for a in h.audio_for(reply_id)] == [0]
    assert not h.of("reply.audio_done")


# ── tone, failures, other inputs ─────────────────────────────────────────────

async def test_tone_never_delays_a_reply_and_reaches_the_agent_next_turn():
    h = Harness(emotion=FakeEmotion("ANGRY", 0.95))
    await h.start()
    for n, text in enumerate(["this is not working", "it is still not working"]):
        await h.say(text)
        await h.clock.advance(0)
        await until(lambda: len(h.llm.calls) == n + 1)
        await until(lambda: h.of("reply.audio_done")[n:], "reply")
        reply_id = h.of("reply.start")[-1]["reply_id"]
        await h.play_out(reply_id)
        await asyncio.sleep(0.1)                       # tone finishes after the reply started
    assert h.llm.calls[0][2] is None                   # the first reply didn't wait for tone
    hint = h.llm.calls[1][2]
    assert hint and "frustrated" in hint and "Never mention" in hint
    shown = json.dumps([e for e in h.events if "audio" not in e])
    assert "frustrated" not in shown                   # never sent to the browser


async def test_emotion_failure_does_not_stop_the_conversation():
    h = Harness(emotion=FakeEmotion(fail=True))
    await h.start()
    await h.say("what is python")
    await h.clock.advance(0)
    await until(lambda: h.of("reply.audio_done"), "reply despite the failure")


async def test_tts_failure_falls_back_to_browser_voice():
    h = Harness()
    h.tts.fail = True
    await h.start()
    await h.say("what is python")
    await h.clock.advance(0)
    await until(lambda: h.of("reply.audio_done"))
    assert [e["text"] for e in h.of("reply.speak")] == ["Okay, done."]


async def test_typed_turn_gets_a_spoken_reply():
    h = Harness()
    await h.start()
    await h.event(type="text_turn", text="hello there")
    await until(lambda: h.of("reply.audio_done"))
    assert h.of("turn")[0]["typed"] is True and h.llm.calls[0][0] == "hello there"


async def test_configure_changes_voice_and_rejects_foreign_thread():
    h = Harness()
    await h.start()
    await h.event(type="configure", voice="en-GB-SoniaNeural", thread_id="someone-elses")
    assert h.of("error")[0]["code"] == "thread" and h.session.thread_id == "t1"
    await h.say("hi")
    await h.clock.advance(0)
    await until(lambda: h.tts.calls)
    assert h.tts.calls[0][1] == "en-GB-SoniaNeural"


async def test_disconnect_cancels_the_reply_and_saves_what_was_heard():
    h = Harness()
    await h.start()
    h.llm.gate = threading.Event()
    await h.ask("what is python", LONG)
    await h.clock.advance(600)
    sent = len(h.events)
    await h.session.close()
    await until(lambda: h.llm.stops[0].is_set(), "agent stopped")
    await until(lambda: h.llm.heard, "heard text saved")
    assert h.llm.heard[0][2] == "Python is"
    assert len(h.events) == sent                        # nothing sent after closing
    assert h.session.state == "idle"


async def test_client_errors_are_logged_with_known_fields_only(caplog):
    h = Harness()
    await h.start()
    with caplog.at_level("INFO", logger="voice"):
        await h.event(type="client_log", event="stt_error", error="audio-capture", mode="track",
                      attempt=1, text="secret words", browser="x" * 500)
        for _ in range(30):
            await h.event(type="client_log", event="stt_error", error="network")
    lines = [r.getMessage() for r in caplog.records if " client " in r.getMessage()]
    assert len(lines) == 20                                     # capped per session
    first = json.loads(lines[0].split(" client ", 1)[1])
    assert first == {"event": "stt_error", "error": "audio-capture", "mode": "track",
                     "attempt": "1", "browser": "x" * 160}      # no text, long values cut
    assert h.session.state == "listening"


async def test_short_backchannel_that_ends_before_the_decision_still_resumes():
    h = Harness()
    await h.start()
    reply_id = await h.ask("what is python", LONG)
    await h.say("hmm", speech_ms=200)                  # over before the 700 ms decision
    await h.clock.advance(0)                           # the words are final, so it goes on at once
    assert [e["reply_id"] for e in h.of("overlap.resume")] == [reply_id]
    assert not h.of("cancel") and h.states()[-1] == "speaking"
    await h.clock.advance(1100)
    assert h.of("turn.dropped")[-1]["reason"] == "backchannel"
    assert len(h.of("overlap.resume")) == 1 and len(h.llm.calls) == 1
    await h.play_out(reply_id)
    assert h.of("reply.end")[-1]["interrupted"] is False


async def test_busy_turn_detector_falls_back_to_the_silence_timeout():
    h = Harness(turn=FakeTurn([0.9], delay=0.6), threaded=("llm", "emotion", "turn"))
    await h.start()
    await h.say("what is python")
    await h.clock.advance(1150)                     # given up at 900 ms, still waiting for 1200 ms of silence
    assert not h.of("turn")
    await h.clock.advance(100)
    await until(lambda: h.of("turn"))
    assert h.of("turn")[0]["text"] == "what is python" and len(h.of("turn")) == 1


async def test_finished_acknowledgement_resumes_without_waiting():
    h = Harness()
    await h.start()
    reply_id = await h.ask("what is python", LONG)
    await h.say("very good", speech_ms=300)
    await h.clock.advance(0)
    assert [e["reply_id"] for e in h.of("overlap.resume")] == [reply_id] and not h.of("cancel")


async def test_a_failed_reply_is_spoken():
    h = Harness()

    def failing(text, thread_id, hint, stop):
        yield ("error", "Please try again in about a minute.")
    h.llm.stream = failing
    await h.start()
    await h.say("what is python")
    await h.clock.advance(0)
    await until(lambda: h.of("reply.audio_done"), "spoken error")
    assert h.audio[0]["text"] == "Please try again in about a minute."
    await h.play_out(h.audio[0]["reply_id"])
    assert h.of("reply.end")[-1]["error"] == "Please try again in about a minute."


async def test_stop_works_even_when_the_vad_missed_it():
    h = Harness()
    await h.start()
    reply_id = await h.ask("what is python", LONG)
    await h.stt(50, "okay")                            # no VAD start: nothing happens
    assert not h.of("cancel")
    await h.stt(51, "stop")
    assert [e["reply_id"] for e in h.of("cancel")] == [reply_id]
    await h.stt(51, "stop")                            # the recognizer repeats its result
    await h.clock.advance(2000)
    await h.say("tell me a joke")
    await h.clock.advance(0)
    await until(lambda: len(h.of("turn")) == 2)
    assert h.of("turn")[-1]["text"] == "tell me a joke"


async def test_the_assistants_own_stop_is_not_an_interruption():
    h = Harness()
    await h.start()
    await h.ask("how do I end a loop", ["Use break to stop the loop early. ", "Then it ends."])
    await h.stt(50, "stop")
    assert not h.of("cancel")


@pytest.mark.parametrize("heard, used", [
    ("tell me a joke", True), ("what is a café", True),
    ("我 something", False), ("はい", False), ("그 something", False),
])
async def test_backup_transcript_with_foreign_characters_is_not_used(heard, used):
    emotion = FakeEmotion()
    analyse = emotion.analyse
    emotion.analyse = lambda audio: SimpleNamespace(**{**vars(analyse(audio)), "text": heard})
    h = Harness(emotion=emotion)
    await h.start()
    await h.say(None, speech_ms=1500)                  # the browser heard nothing
    await h.clock.advance(0)
    await until(lambda: h.of("turn") or h.of("turn.dropped"))
    assert [e["text"] for e in h.of("turn")] == ([heard] if used else [])

"""
Wires the voice layer to the real parts: the existing LangGraph agent (used
as-is, through iter_chat_stream), edge-tts, Smart Turn and SenseVoice.
Models are loaded once per process and shared by every session; inference
runs on its own small thread pools, never on the event loop.
"""
import asyncio
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from concurrency import io_executor

from . import words
from .config import VoiceConfig
from .providers import Providers, SpeechAudio

log = logging.getLogger("voice")


class AgentLLM:
    """The existing agent: same graph, tools, memory and thread state."""

    def stream(self, text, thread_id, hint, stop):
        from chatbot_backend import iter_chat_stream
        return iter_chat_stream(text, thread_id, voice=True, stop_event=stop, voice_hint=hint)

    def record_heard(self, thread_id, user_text, heard_text):
        from chatbot_backend import replace_last_reply
        replace_last_reply(thread_id, user_text, heard_text)

    def forget_turn(self, thread_id, user_text):
        from chatbot_backend import forget_last_turn
        forget_last_turn(thread_id, user_text)

    def authorize(self, user_id, thread_id):
        import auth
        owner = auth.get_thread_owner(thread_id)
        if owner is None:                      # new chat: the frontend makes the id
            auth.claim_thread(thread_id, user_id)
            owner = auth.get_thread_owner(thread_id)
        return owner == user_id


class EdgeTTS:
    timeout_sec = 15.0

    async def synthesize(self, text, voice, rate):
        from voice_service import synthesize_with_words
        audio, timed = await asyncio.wait_for(synthesize_with_words(text, voice, rate), self.timeout_sec)
        return SpeechAudio(audio, "audio/mpeg", [list(w) for w in timed])


class VoiceRuntime:
    def __init__(self, config: VoiceConfig, shared_executor):
        self.config = config
        self.executors = {
            "turn": ThreadPoolExecutor(max_workers=max(1, config.turn_workers), thread_name_prefix="voice-turn"),
            "emotion": ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-emotion"),
            "llm": shared_executor,
            "io": io_executor,
        }
        self.turn_detector = None
        self.emotion = None
        self.status = {"smart_turn": "loading", "sensevoice": "loading"}
        self.llm = AgentLLM()
        self.tts = EdgeTTS()
        if config.words_file:
            words.load_extra(config.words_file)

    def load_models(self) -> None:
        """Blocking. Each model is optional: without Smart Turn the end of a
        turn is a silence timeout; without SenseVoice tone uses voice and words."""
        cfg = self.config
        silence = np.zeros(cfg.sample_rate, dtype=np.float32)
        if cfg.enable_smart_turn:
            try:
                from .smart_turn import SmartTurn
                began = time.monotonic()
                model = SmartTurn(cfg.models_dir, cfg.smart_turn_max_sec, cfg.model_threads)
                model.probability(silence)     # warm up
                self.turn_detector = model
                self.status["smart_turn"] = f"ready ({time.monotonic() - began:.1f}s)"
            except Exception as exc:
                self.status["smart_turn"] = f"unavailable: {exc}"
                log.warning("Smart Turn not loaded, using silence timeouts: %s", exc)
        else:
            self.status["smart_turn"] = "disabled"
        if cfg.enable_sensevoice:
            try:
                from .sensevoice import SenseVoice
                began = time.monotonic()
                model = SenseVoice(os.path.join(cfg.models_dir, "sensevoice"), cfg.model_threads)
                model.analyse(silence)
                self.emotion = model
                self.status["sensevoice"] = f"ready ({time.monotonic() - began:.1f}s)"
            except Exception as exc:
                self.status["sensevoice"] = f"unavailable: {exc}"
                log.warning("SenseVoice not loaded, tone uses voice and words only: %s", exc)
        else:
            self.status["sensevoice"] = "disabled"
        log.info("[voice] models %s", self.status)

    def start_loading(self) -> threading.Thread:
        thread = threading.Thread(target=self.load_models, name="voice-models", daemon=True)
        thread.start()
        return thread

    async def run_blocking(self, kind: str, fn, *args):
        loop = asyncio.get_running_loop()
        if kind == "llm":
            from concurrency import chat_slot          # counts against the server's chat limit
            async with chat_slot():
                return await loop.run_in_executor(self.executors[kind], fn, *args)
        return await loop.run_in_executor(self.executors[kind], fn, *args)

    def providers(self) -> Providers:
        return Providers(llm=self.llm, tts=self.tts, turn_detector=self.turn_detector, emotion=self.emotion)

    def shutdown(self) -> None:
        for kind in ("turn", "emotion"):
            self.executors[kind].shutdown(wait=False, cancel_futures=True)

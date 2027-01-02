"""
Every voice threshold in one place. The values are starting points: tune them
with the per-turn timing logs. Any of them can be overridden with an
environment variable of the same name prefixed with VOICE_, e.g.
VOICE_SMART_TURN_THRESHOLD=0.6.
"""
import os
from dataclasses import dataclass, fields

# backend/models, which is /app/models inside the Docker image.
DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


@dataclass
class VoiceConfig:
    # Audio from the browser: 16 kHz mono PCM16.
    sample_rate: int = 16000
    audio_buffer_sec: float = 30.0          # in memory only, never written to disk
    max_audio_message_bytes: int = 32_000   # one binary message (~1 s of audio)
    max_json_message_bytes: int = 8_000

    # Browser VAD (sent to the client in the "ready" event).
    vad_redemption_ms: int = 250
    vad_min_speech_ms: int = 200
    vad_pre_speech_pad_ms: int = 300

    # End of turn
    smart_turn_threshold: float = 0.5       # probability of "turn complete"
    smart_turn_max_sec: float = 8.0
    incomplete_silence_ms: int = 2000       # commit anyway after this much silence
    fallback_silence_ms: int = 1200         # used when Smart Turn is unavailable
    smart_turn_wait_ms: int = 900           # busy server: stop waiting for the model, use the silence timeout
    final_text_wait_ms: int = 300           # wait for the recognizer's final text
    orphan_text_ms: int = 1500              # text heard just before speech was detected

    # Interruptions
    overlap_decision_ms: int = 700
    heard_report_wait_ms: int = 800         # wait for the browser to report heard text
    question_window_ms: int = 4000          # "haan" counts as an answer this soon after a question

    # Replies
    tts_parallel: int = 3
    tts_rate_normal: str = "+12%"
    tts_rate_slow: str = "+0%"
    tts_rate_fast: str = "+18%"

    # Tone
    tone_min_confidence: float = 0.55
    tone_trend_turns: int = 3
    sensevoice_min_sec: float = 0.4
    sensevoice_max_sec: float = 30.0
    sensevoice_non_english_weight: float = 0.3
    stt_backup_timeout_ms: int = 1500       # English backup transcript when the browser heard nothing

    # Connections
    token_ttl_sec: int = 60
    hello_timeout_sec: float = 5.0
    idle_timeout_sec: float = 45.0          # no message at all (the client pings every 15 s)
    max_sessions_per_user: int = 2
    max_messages_per_sec: int = 120
    max_text_turn_chars: int = 2000

    # Models (downloaded into the image at build time)
    models_dir: str = DEFAULT_MODELS_DIR        # backend/models; /app/models in the Docker image
    model_threads: int = 1
    turn_workers: int = 2                   # end-of-turn checks running at the same time
    enable_smart_turn: bool = True
    enable_sensevoice: bool = True          # ~300 MB of memory; set VOICE_ENABLE_SENSEVOICE=false to skip
    words_file: str = ""                    # optional JSON with extra stop words / backchannels / answers


def _coerce(value: str, current):
    if isinstance(current, bool):
        return value.strip().lower() in ("1", "true", "yes")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def load_config() -> VoiceConfig:
    config = VoiceConfig()
    for f in fields(config):
        raw = os.getenv(f"VOICE_{f.name.upper()}")
        if raw is not None:
            setattr(config, f.name, _coerce(raw, getattr(config, f.name)))
    return config

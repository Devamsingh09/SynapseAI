"""Word rules, sentence splitting, echo removal, audio buffer, prosody, tone and config."""
import json
import random

import numpy as np
import pytest

from voice import prosody, words
from voice.audio_buffer import AudioBuffer
from voice.config import load_config
from voice.echo import is_echo, without_echo
from voice.text_split import strip_markdown, take_chunks
from voice.tone import ToneTracker


# ── interruption words ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text, after_question, final, expected", [
    ("stop", False, False, "interrupt"),
    ("wait a second", False, False, "interrupt"),
    ("ruko", False, False, "interrupt"),
    ("रुको", False, False, "interrupt"),
    ("suno", False, False, "interrupt"),
    ("what about python", False, False, "interrupt"),        # two or more meaningful words
    ("hmm", False, False, "wait"),
    ("hmm", False, True, "resume"),
    ("achha theek hai", False, True, "resume"),
    ("अच्छा", False, True, "resume"),
    ("okay okay", False, True, "resume"),
    ("um uh", False, True, "resume"),
    ("", False, False, "wait"),
    ("", False, True, "resume"),                              # no text resumes
    ("okay", True, False, "answer"),                          # after the assistant's question
    ("haan", True, True, "answer"),
    ("no", True, False, "answer"),
    ("haan", False, True, "resume"),
    ("yes please explain more", True, False, "interrupt"),
    ("actually", False, False, "wait"),
    ("actually", False, True, "interrupt"),
])
def test_classify_overlap(text, after_question, final, expected):
    assert words.classify_overlap(text, after_question, final) == expected


def test_only_stop_words():
    assert words.only_stop_words("stop")
    assert words.only_stop_words("wait wait")
    assert words.only_stop_words("ruko")
    assert not words.only_stop_words("stop and tell me about java")
    assert not words.only_stop_words("")


def test_extra_words_from_a_file(tmp_path, monkeypatch):
    path = tmp_path / "words.json"
    path.write_text(json.dumps({"stop_words": {"ta": ["niruthu"]}, "backchannels": {"ta": ["seri"]}}), encoding="utf-8")
    for name in ("STOP_WORDS", "BACKCHANNELS", "ANSWERS", "_STOP", "_BACK", "_ANSWER"):
        value = getattr(words, name)
        monkeypatch.setattr(words, name, {k: list(v) for k, v in value.items()} if isinstance(value, dict) else value)
    words.load_extra(str(path))
    assert words.classify_overlap("niruthu", final=False) == "interrupt"
    assert words.classify_overlap("seri", final=True) == "resume"


# ── splitting a streamed answer ──────────────────────────────────────────────

TEXT = ("Sure. Here are three options:\n1. Python is great for data.\n2. Node.js works for web servers, e.g. APIs.\n"
        "Dr. Smith said it's 5 p.m. today. Do you want more? Yes.")


def test_no_word_is_lost_however_the_tokens_arrive():
    rng = random.Random(7)
    for _ in range(500):
        buffer, position, out, i = "", 0, [], 0
        while i < len(TEXT):
            n = rng.randint(1, 8)
            buffer += TEXT[i:i + n]
            i += n
            chunks, position = take_chunks(buffer, position)
            out += chunks
        chunks, position = take_chunks(buffer, position, flush=True)
        out += chunks
        assert " ".join(out).split() == TEXT.split()


def test_sentences_split_naturally():
    chunks, _ = take_chunks(TEXT, 0, flush=True)
    assert chunks == ["Sure. Here are three options:", "1. Python is great for data.",
                      "2. Node.js works for web servers, e.g. APIs.", "Dr. Smith said it's 5 p.m. today.",
                      "Do you want more?", "Yes."]


def test_strip_markdown():
    assert strip_markdown("**Bold** and `code` and [link](http://x)\n- item") == "Bold and code and link item"


def test_tables_are_read_one_row_at_a_time():
    table = "| Force | Direction |\n|-------|:---------:|\n| **Weight** | Down |"
    assert strip_markdown(table) == "Force, Direction. Weight, Down."
    assert [strip_markdown(c) for c in take_chunks(table, 0, flush=True)[0]] == ["Force, Direction.", "Weight, Down."]


# ── echo ─────────────────────────────────────────────────────────────────────

def test_echo_removal():
    spoken = "Python is a programming language created by Guido."
    assert is_echo("python is a programming language", spoken)
    assert without_echo("python is a programming language", spoken) == ""
    assert without_echo("is a programming language stop now", spoken) == "stop now"
    assert without_echo("tell me about java", spoken) == "tell me about java"


# ── audio buffer ─────────────────────────────────────────────────────────────

def test_audio_buffer_fills_gaps_and_wraps():
    b = AudioBuffer(100)
    b.write(0, np.arange(50, dtype=np.int16))
    b.write(60, np.arange(10, dtype=np.int16) + 100)                  # 10 samples lost in between
    assert (b.read(45, 65) * 32768).round().astype(int).tolist() == [45, 46, 47, 48, 49] + [0] * 10 + [100, 101, 102, 103, 104]
    b.write(200, np.ones(30, dtype=np.int16))
    assert b.end == 230 and len(b.read(0, 300)) == 100                # only the newest 100 kept
    assert len(b.read(500, 600)) == 0


# ── prosody and tone ─────────────────────────────────────────────────────────

def _voice(f0, seconds=2.0, level=0.3, sr=16000):
    t = np.arange(int(sr * seconds)) / sr
    return (level * np.sin(2 * np.pi * f0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_prosody_measures_pitch_loudness_and_rate():
    p = prosody.analyse(_voice(150), word_count=5)
    assert 140 < p.pitch_hz < 160
    assert -20 < p.loudness_db < -8
    assert 2.0 < p.rate_wps < 3.0
    silent = prosody.analyse(np.zeros(16000, dtype=np.float32), word_count=3)
    assert silent.pitch_hz == 0


def test_baseline_compares_with_the_users_own_voice():
    base = prosody.Baseline()
    assert base.compare(prosody.analyse(_voice(150), 5)) == {}                 # not enough turns yet
    base.compare(prosody.analyse(_voice(155), 5))
    base.compare(prosody.analyse(_voice(148), 5))
    z = base.compare(prosody.analyse(_voice(150, level=0.9), 5))
    assert z["loudness_db"] > 1.0


def _sv(emotion, score, language="en", event="Speech"):
    from types import SimpleNamespace
    scores = {emotion: score} if emotion == "NEUTRAL" else {emotion: score, "NEUTRAL": 1 - score}
    return SimpleNamespace(language=language, emotion=emotion, emotion_scores=scores,
                           event=event, event_scores={}, text="")


def test_tone_needs_evidence_and_never_names_the_emotion_to_the_user():
    t = ToneTracker()
    t.update("is python still popular")                   # one neutral question: nothing to say
    assert t.hint(0.55) is None
    t.update("this is not working", _sv("ANGRY", 0.95))
    hint = t.hint(0.55)
    assert "frustrated" in hint and "uncertain" in hint and "Never mention" in hint
    assert t.latest.as_dict().keys() == {"tone", "confidence", "trend", "pace"}


def test_tone_trusts_sensevoice_less_outside_english():
    english = ToneTracker().update("ok", _sv("SAD", 0.9))
    hindi = ToneTracker().update("ok", _sv("SAD", 0.9, language="nospeech"))
    assert english.tone == "upset" and hindi.confidence < english.confidence


def test_laughter_counts_as_positive():
    assert ToneTracker().update("haha", _sv("NEUTRAL", 0.6, event="Laughter")).tone == "positive"


def test_speech_rate_follows_the_user():
    cfg = load_config()
    t = ToneTracker()
    assert t.speech_rate(cfg) == cfg.tts_rate_normal
    t.update("I am so tired and sad", _sv("SAD", 0.9))
    assert t.speech_rate(cfg) == cfg.tts_rate_slow


def test_config_reads_environment(monkeypatch):
    monkeypatch.setenv("VOICE_SMART_TURN_THRESHOLD", "0.62")
    monkeypatch.setenv("VOICE_ENABLE_SENSEVOICE", "false")
    monkeypatch.setenv("VOICE_OVERLAP_DECISION_MS", "650")
    cfg = load_config()
    assert cfg.smart_turn_threshold == 0.62 and cfg.enable_sensevoice is False and cfg.overlap_decision_ms == 650


# ── listening sounds, praise and "go on" never interrupt ─────────────────────

@pytest.mark.parametrize("text", [
    "very good", "okay nice very good", "that's great", "thank you so much", "go on", "okay continue", "don't stop",
    "makes sense", "fair enough", "no problem", "bahut accha", "बहुत अच्छा",
])
def test_acknowledgements_let_the_reply_go_on(text):
    assert words.classify_overlap(text, final=False) == "wait"
    assert words.classify_overlap(text, final=True) == "resume"


@pytest.mark.parametrize("text, nothing_else", [
    ("okay stop", True), ("stop okay now listen", True), ("please stop talking", True), ("thanks that's enough", False),
    ("okay but what about java", False), ("good question but why", False), ("that is not what i asked", False),
])
def test_real_interruptions_still_interrupt(text, nothing_else):
    assert words.classify_overlap(text, final=True) == "interrupt"
    assert words.only_stop_words(text) is nothing_else


def test_go_on_answers_a_question():
    assert words.classify_overlap("yes continue", after_question=True, final=True) == "answer"
    assert words.classify_overlap("hmm", after_question=True, final=True) == "resume"


@pytest.mark.parametrize("text", ["that makes sense", "okay that's a good point", "nice explanation", "thank you so much",
                                  "i love it", "you are right", "yeah please go on", "don't stop"])
def test_no_interruption_while_the_words_are_still_arriving(text):
    parts = text.split()
    for n in range(1, len(parts) + 1):
        assert words.classify_overlap(" ".join(parts[:n]), final=False) == "wait", parts[:n]
    assert words.classify_overlap(text, final=True) == "resume"

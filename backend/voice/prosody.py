"""
Pitch, loudness and speaking rate of one user turn, compared with that user's
own baseline for the session. Plain signal processing, any language.
"""
import math
from dataclasses import dataclass

import numpy as np

FRAME = 640       # 40 ms at 16 kHz
HOP = 160         # 10 ms
F0_MIN, F0_MAX = 75.0, 400.0


@dataclass
class Prosody:
    speech_sec: float
    pitch_hz: float          # median over voiced frames, 0 if none
    pitch_spread: float      # semitones between the 10th and 90th percentile
    loudness_db: float       # median frame level of speech, dBFS
    rate_wps: float          # words per second of speech, 0 if unknown


def _frames(audio: np.ndarray) -> np.ndarray:
    if len(audio) < FRAME:
        return np.zeros((0, FRAME), dtype=np.float32)
    count = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    return audio[idx]


def _pitch(frames: np.ndarray, sr: int) -> np.ndarray:
    """Autocorrelation pitch per frame (0 = unvoiced)."""
    if not len(frames):
        return np.zeros(0)
    windowed = (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(FRAME)
    spec = np.fft.rfft(windowed, n=2 * FRAME)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:, :FRAME]
    lo, hi = int(sr / F0_MAX), int(sr / F0_MIN)
    lag = lo + np.argmax(ac[:, lo:hi], axis=1)
    strength = ac[np.arange(len(ac)), lag] / np.maximum(ac[:, 0], 1e-9)
    return np.where(strength > 0.45, sr / lag, 0.0)


def analyse(audio: np.ndarray, word_count: int, sr: int = 16000) -> Prosody:
    frames = _frames(audio.astype(np.float32))
    if not len(frames):
        return Prosody(0.0, 0.0, 0.0, -90.0, 0.0)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    speech = level > max(level.max() - 35, -55)          # frames with speech-level energy
    speech_sec = speech.sum() * HOP / sr
    f0 = _pitch(frames, sr)
    voiced = f0[(f0 > 0) & speech]
    if len(voiced) >= 5:
        pitch = float(np.median(voiced))
        p10, p90 = np.percentile(voiced, [10, 90])
        spread = float(12 * math.log2(p90 / p10)) if p10 > 0 else 0.0
    else:
        pitch, spread = 0.0, 0.0
    loudness = float(np.median(level[speech])) if speech.any() else -90.0
    rate = word_count / speech_sec if speech_sec > 0.3 and word_count else 0.0
    return Prosody(float(speech_sec), pitch, spread, loudness, float(rate))


class Baseline:
    """Running mean and spread of each measure for one user in one session."""

    KEYS = ("pitch_hz", "loudness_db", "rate_wps", "pitch_spread")
    MIN_TURNS = 2

    def __init__(self):
        self.n = {k: 0 for k in self.KEYS}
        self.mean = {k: 0.0 for k in self.KEYS}
        self.m2 = {k: 0.0 for k in self.KEYS}

    def compare(self, p: Prosody) -> dict:
        """z-scores of this turn against the turns before it, then learns it."""
        z = {}
        for k in self.KEYS:
            value = getattr(p, k)
            if not value:
                continue
            if self.n[k] >= self.MIN_TURNS:
                spread = math.sqrt(self.m2[k] / (self.n[k] - 1)) if self.n[k] > 1 else 0.0
                floor = {"pitch_hz": 10.0, "loudness_db": 2.0, "rate_wps": 0.3, "pitch_spread": 1.0}[k]
                z[k] = (value - self.mean[k]) / max(spread, floor)
            self.n[k] += 1
            delta = value - self.mean[k]
            self.mean[k] += delta / self.n[k]
            self.m2[k] += delta * (value - self.mean[k])
        return z

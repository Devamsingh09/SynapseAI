"""
Combines SenseVoice's emotion, the voice measurements and the words into one
uncertain hint, e.g. {"tone": "frustrated", "confidence": 0.71,
"trend": "rising", "pace": "fast"}. It only ever adjusts the assistant's
style; it is never shown to the user or used to decide anything about them.
"""
import re
from collections import deque
from dataclasses import asdict, dataclass

TONES = ("neutral", "positive", "frustrated", "upset", "anxious")
NEGATIVE = ("frustrated", "upset", "anxious")

FROM_SENSEVOICE = {
    "NEUTRAL": {"neutral": 1.0},
    "HAPPY": {"positive": 1.0},
    "SURPRISED": {"positive": 0.5, "neutral": 0.5},
    "ANGRY": {"frustrated": 1.0},
    "DISGUSTED": {"frustrated": 0.8, "upset": 0.2},
    "SAD": {"upset": 1.0},
    "FEARFUL": {"anxious": 1.0},
}

TEXT_CUES = {
    "frustrated": r"\b(not working|doesn'?t work|isn'?t working|still (not|doesn'?t|isn'?t|broken)|useless|ugh|"
                  r"seriously\?|why (won'?t|doesn'?t|isn'?t) it|bakwas|bekaar|kaam nahi kar)\b|बकवास|बेकार|काम नहीं",
    "upset": r"\b(sad|upset|tired|exhausted|lonely|hurt|depressed|dukhi|pareshan)\b|दुखी|परेशान",
    "anxious": r"\b(worried|nervous|scared|anxious|afraid|urgent|asap|quickly|jaldi|darr)\b|जल्दी|डर",
    "positive": r"\b(thanks|thank you|great|awesome|perfect|love it|nice|cool|shukriya|dhanyavaad|badhiya|"
                r"mast|zabardast|ha(ha)+|lol|hehe)\b|धन्यवाद|शुक्रिया|बढ़िया|मस्त",
}
WEIGHTS = {"sensevoice": 0.6, "voice": 0.25, "words": 0.15}
WITHOUT_SENSEVOICE = 0.7     # less sure when the emotion model didn't contribute


@dataclass
class Tone:
    tone: str
    confidence: float
    trend: str
    pace: str

    def as_dict(self) -> dict:
        return asdict(self)


def _words_score(text: str, previous: str) -> dict:
    t = text.lower()
    score = {k: 1.0 for k, pattern in TEXT_CUES.items() if re.search(pattern, t)}
    a, b = set(re.findall(r"\w+", t)), set(re.findall(r"\w+", previous.lower()))
    if len(a) >= 3 and b and len(a & b) / len(a | b) > 0.6:      # asking the same thing again
        score["frustrated"] = max(score.get("frustrated", 0.0), 0.8)
    return score or {"neutral": 0.5}


def _voice_score(z: dict) -> dict:
    """High energy, pitch and speed → agitated; low → subdued."""
    parts = [z[k] for k in ("loudness_db", "pitch_hz", "rate_wps") if k in z]
    if not parts:
        return {}
    arousal = sum(parts) / len(parts)
    if arousal > 1.0:
        return {"frustrated": 0.6, "anxious": 0.4}
    if arousal < -1.0:
        return {"upset": 0.7, "neutral": 0.3}
    return {"neutral": 1.0}


def _pace(z: dict, rate_wps: float) -> str:
    if "rate_wps" in z:
        return "fast" if z["rate_wps"] > 0.8 else "slow" if z["rate_wps"] < -0.8 else "normal"
    if not rate_wps:
        return "normal"
    return "fast" if rate_wps > 3.3 else "slow" if rate_wps < 1.8 else "normal"


class ToneTracker:
    def __init__(self, non_english_weight: float = 0.3, trend_turns: int = 3):
        self.non_english_weight = non_english_weight
        self.history = deque(maxlen=max(2, trend_turns))
        self.previous_text = ""
        self.latest: Tone | None = None

    def update(self, text: str, sensevoice=None, z: dict | None = None, rate_wps: float = 0.0) -> Tone:
        sources = []
        english = sensevoice is not None and sensevoice.language == "en"
        if sensevoice is not None:
            weight = WEIGHTS["sensevoice"] * (1.0 if sensevoice.language == "en" else self.non_english_weight)
            dist = {}
            for emotion, p in sensevoice.emotion_scores.items():
                for tone, share in FROM_SENSEVOICE.get(emotion, {}).items():
                    dist[tone] = dist.get(tone, 0.0) + p * share
            if sensevoice.event == "Laughter":
                dist["positive"] = dist.get("positive", 0.0) + 0.5
            sources.append((weight, dist))
        voice = _voice_score(z or {})
        if voice:
            sources.append((WEIGHTS["voice"], voice))
        sources.append((WEIGHTS["words"], _words_score(text, self.previous_text)))
        self.previous_text = text

        total = {t: 0.0 for t in TONES}
        weight_sum = sum(w for w, _ in sources)
        for w, dist in sources:
            norm = sum(dist.values()) or 1.0
            for tone, p in dist.items():
                total[tone] += w * p / norm
        total = {t: v / weight_sum for t, v in total.items()}
        tone = max(total, key=total.get)
        confidence = total[tone] * (1.0 if english else WITHOUT_SENSEVOICE)
        negative = sum(total[t] for t in NEGATIVE)
        self.history.append((tone, negative))

        trend = "steady"
        if len(self.history) >= 2:
            first, last = self.history[0][1], self.history[-1][1]
            trend = "rising" if last - first > 0.15 else "falling" if first - last > 0.15 else "steady"
        self.latest = Tone(tone, round(confidence, 2), trend, _pace(z or {}, rate_wps))
        return self.latest

    def hint(self, min_confidence: float) -> str | None:
        """Text for the assistant, or None when there is nothing reliable to say."""
        t = self.latest
        if t is None:
            return None
        repeated = sum(1 for tone, _ in self.history if tone == t.tone) >= 2
        notable = t.tone != "neutral" and t.confidence >= min_confidence and (repeated or t.confidence >= 0.75)
        if not notable and t.pace == "normal":
            return None
        advice = {
            "frustrated": "Be brief, calm and direct; go straight to the fix.",
            "upset": "Be warm and gentle, and keep it simple.",
            "anxious": "Be reassuring and clear; give the next step first.",
            "positive": "Match the friendly energy.",
            "neutral": "",
        }[t.tone if notable else "neutral"]
        pace = {"fast": "The user speaks fast: keep sentences short.",
                "slow": "The user speaks slowly: use shorter, simpler sentences.", "normal": ""}[t.pace]
        mood = (f"may sound {t.tone} (confidence {t.confidence:.2f}, {t.trend})" if notable else "sounds neutral")
        return (
            f"Voice tone hint (uncertain, from audio analysis): the user {mood}. {advice} {pace} "
            "Use this only to adjust length, pace and warmth. Never mention the user's emotions, "
            "this hint, or that their voice was analysed."
        ).replace("  ", " ").strip()

    def speech_rate(self, config) -> str:
        t = self.latest
        if t is None:
            return config.tts_rate_normal
        if t.pace == "slow" or (t.tone in ("upset", "anxious") and t.confidence >= config.tone_min_confidence):
            return config.tts_rate_slow
        if t.pace == "fast" and t.tone in ("neutral", "positive"):
            return config.tts_rate_fast
        return config.tts_rate_normal

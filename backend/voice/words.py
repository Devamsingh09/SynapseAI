"""
Word lists for interruptions, per language, in Latin and Devanagari script.
Edit freely: matching is case-insensitive on whole words and phrases.
"""
import re

STOP_WORDS = {
    "en": ["stop", "wait", "hold on", "hang on", "pause", "cancel", "enough", "shut up", "be quiet", "quiet"],
    "hi": ["ruko", "ruk", "ruk jao", "ruko zara", "suno", "suniye", "bas", "bas karo", "band karo", "ek minute",
           "रुको", "रुक", "रुक जाओ", "सुनो", "सुनिए", "बस", "बस करो", "बंद करो", "एक मिनट"],
}

# Sounds people make while listening. On their own they don't interrupt.
BACKCHANNELS = {
    "en": ["hmm", "hm", "mm", "mmm", "mhm", "uh huh", "uh-huh", "okay", "ok", "right", "yeah", "yes", "yep",
           "sure", "i see", "got it", "cool", "nice", "alright", "oh", "ah", "wow", "great",
           "haha", "hahaha", "hehe", "lol"],
    "hi": ["haan", "han", "haa", "ha", "haanji", "haan ji", "ji", "achha", "acha", "accha", "theek", "thik",
           "theek hai", "thik hai", "sahi", "sahi hai", "badhiya", "hmm",
           "हाँ", "हां", "हा", "हाँ जी", "जी", "अच्छा", "ठीक", "ठीक है", "सही", "सही है", "बढ़िया"],
}

# Short replies that answer a question the assistant just asked.
ANSWERS = {
    "en": ["yes", "yeah", "yep", "yup", "sure", "okay", "ok", "no", "nope", "alright", "correct", "right",
           "go ahead", "please do", "of course"],
    "hi": ["haan", "han", "haanji", "haan ji", "ji", "nahi", "nahin", "na", "theek hai", "thik hai", "bilkul",
           "हाँ", "हां", "हाँ जी", "जी", "नहीं", "ना", "ठीक है", "बिल्कुल"],
}

# Not words that carry meaning.
FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "eh", "the", "a", "an", "so", "and", "matlab", "woh", "वो"}


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s'\-\u0900-\u097F]|[।॥]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _phrases(table: dict) -> list:
    out = {normalise(p) for words in table.values() for p in words}
    return sorted(out, key=lambda p: -len(p.split()))   # longest first


_STOP = _phrases(STOP_WORDS)
_BACK = _phrases(BACKCHANNELS)
_ANSWER = _phrases(ANSWERS)


def _contains(text: str, phrases: list) -> bool:
    padded = f" {text} "
    return any(f" {p} " in padded for p in phrases)


def _only(text: str, phrases: list) -> bool:
    """True when the text is made up entirely of these phrases (and fillers)."""
    rest = f" {text} "
    for p in phrases:
        rest = rest.replace(f" {p} ", " ")
        rest = rest.replace(f" {p} ", " ")   # adjacent repeats ("haan haan")
    return all(w in FILLERS for w in rest.split())


def meaningful_words(text: str) -> list:
    rest = f" {normalise(text)} "
    for p in _BACK:
        rest = rest.replace(f" {p} ", " ").replace(f" {p} ", " ")
    return [w for w in rest.split() if w not in FILLERS]


def only_stop_words(text: str) -> bool:
    """True for "stop", "wait wait", "ruko" — a request to stop and nothing else."""
    t = normalise(text)
    return bool(t) and _only(t, _STOP)


def load_extra(path: str) -> None:
    """Add words from a JSON file: {"stop_words": {"en": [...]}, "backchannels": {...}, "answers": {...}}."""
    import json
    global _STOP, _BACK, _ANSWER
    with open(path, encoding="utf-8") as f:
        extra = json.load(f)
    for name, table in (("stop_words", STOP_WORDS), ("backchannels", BACKCHANNELS), ("answers", ANSWERS)):
        for lang, words in (extra.get(name) or {}).items():
            table.setdefault(lang, []).extend(str(w) for w in words)
    _STOP, _BACK, _ANSWER = _phrases(STOP_WORDS), _phrases(BACKCHANNELS), _phrases(ANSWERS)


def classify_overlap(text: str, after_question: bool = False, final: bool = False) -> str:
    """
    What to do with speech heard while the assistant is talking.
    Returns "interrupt", "answer" (an answer to the assistant's question),
    "resume" (backchannel or nothing) or "wait" (not enough words yet).
    `final`: the decision time has come, so "wait" is no longer an option.
    """
    t = normalise(text)
    if not t:
        return "resume" if final else "wait"
    if _contains(t, _STOP):
        return "interrupt"
    if after_question and _only(t, _ANSWER):
        return "answer"
    if _only(t, _BACK):
        return "resume" if final else "wait"
    words = meaningful_words(t)
    if len(words) >= 2:
        return "interrupt"
    return "interrupt" if final else "wait"

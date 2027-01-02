"""
Word lists for interruptions, per language, in Latin and Devanagari script.
Edit freely: matching is case-insensitive on whole words and phrases.
"""
import re

STOP_WORDS = {
    "en": ["stop", "wait", "hold on", "hang on", "pause", "cancel", "enough", "shut up", "be quiet", "quiet",
           "listen", "listen to me", "wait a second", "wait a minute", "one second", "one minute", "just a second",
           "just a minute", "give me a second", "let me speak", "let me talk"],
    "hi": ["ruko", "ruk", "ruk jao", "ruko zara", "suno", "suniye", "bas", "bas karo", "band karo", "ek minute", "ek second",
           "chup", "chup karo", "meri baat suno", "चुप", "चुप करो", "मेरी बात सुनो", "एक सेकंड",
           "रुको", "रुक", "रुक जाओ", "सुनो", "सुनिए", "बस", "बस करो", "बंद करो", "एक मिनट"],
}

# What people say while listening: sounds, praise, thanks and "go on". On their
# own they don't interrupt. Phrases with a stop word in them ("don't stop",
# "fair enough") belong here too: these are matched before the stop words.
BACKCHANNELS = {
    "en": ["hmm", "hm", "mm", "mmm", "mhm", "uh huh", "uh-huh", "okay", "ok", "right", "yeah", "yes", "yep",
           "sure", "i see", "got it", "cool", "nice", "alright", "oh", "ah", "wow", "great",
           "haha", "hahaha", "hehe", "lol",
           "good", "good job", "good point", "good to know", "well done", "nice one", "perfect", "awesome", "amazing",
           "excellent", "wonderful", "fantastic", "brilliant", "beautiful", "lovely", "superb", "interesting",
           "impressive", "all right", "fine", "exactly", "correct", "true", "absolutely", "definitely", "of course",
           "indeed", "really", "i know", "i understand", "understood", "makes sense", "sounds good",
           "super", "helpful", "useful", "i like", "like it", "love it", "i love", "you're right", "you are right",
           "tell me more", "fair enough", "good enough", "no problem", "no worries", "thank you", "thanks", "thanks a lot",
           "go on", "go ahead", "continue", "please continue", "carry on", "keep going", "keep talking", "keep it up",
           "don't stop", "do not stop", "dont stop"],
    "hi": ["haan", "han", "haa", "ha", "haanji", "haan ji", "ji", "achha", "acha", "accha", "theek", "thik",
           "theek hai", "thik hai", "sahi", "sahi hai", "sahi baat hai", "badhiya", "bahut badhiya", "bahut accha",
           "bahut acha", "bahut achha", "bahut khoob", "bahut sahi", "kamaal", "kamaal hai", "waah", "wah", "kya baat hai", "shabash", "mast", "zabardast", "samajh gaya",
           "samajh gayi", "samjha", "samajh aa gaya", "bilkul", "shukriya", "dhanyavaad", "aage bolo", "bolte raho",
           "jaari rakho", "hmm",
           "हाँ", "हां", "हा", "हाँ जी", "जी", "अच्छा", "ठीक", "ठीक है", "सही", "सही है", "बढ़िया",
           "बहुत अच्छा", "बहुत बढ़िया", "शाबाश", "समझ गया", "समझ गई", "बिल्कुल", "शुक्रिया", "धन्यवाद", "आगे बोलो",
           "बोलते रहो", "सही बात है"],
}

# Short replies that answer a question the assistant just asked.
ANSWERS = {
    "en": ["yes", "yeah", "yep", "yup", "sure", "okay", "ok", "no", "nope", "alright", "correct", "right",
           "go ahead", "please do", "of course", "absolutely", "definitely", "exactly", "fine", "sounds good", "continue",
           "go on", "keep going", "carry on"],
    "hi": ["haan", "han", "haanji", "haan ji", "ji", "nahi", "nahin", "na", "theek hai", "thik hai", "bilkul", "aage bolo",
           "हाँ", "हां", "हाँ जी", "जी", "नहीं", "ना", "ठीक है", "बिल्कुल"],
}

# Not words that carry meaning.
FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "eh", "the", "a", "an", "so", "and", "matlab", "woh", "वो"}

# Padding around a backchannel ("that's very good", "thank you so much").
SOFT = {"that's", "thats", "that", "it's", "its", "is", "this", "was", "very", "so", "too", "quite", "pretty", "much",
        "i", "yaar", "bhai", "hai", "please", "just", "such", "really"}
# What praise is usually about ("nice explanation", "great answer"). Only
# together with a backchannel: "this answer" on its own says something.
PRAISED = {"explanation", "answer", "job", "work", "idea", "one", "point", "example", "examples", "stuff", "story", "joke",
           "it", "man", "bro", "buddy", "you", "synapse"}
# Padding around a request to stop ("please stop talking now").
AROUND_STOP = {"please", "it", "now", "there", "talking", "speaking", "for", "me", "yaar", "bhai", "zara"}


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


def _without(text: str, phrases: list) -> str:
    rest = f" {text} "
    for p in phrases:
        rest = rest.replace(f" {p} ", " ")
        rest = rest.replace(f" {p} ", " ")   # adjacent repeats ("haan haan")
    return rest.strip()


def _only(text: str, phrases: list, padding=frozenset()) -> bool:
    """True when the text is made up entirely of these phrases (and fillers)."""
    return all(w in FILLERS or w in padding for w in _without(text, phrases).split())


def _only_listening(text: str) -> bool:
    """A backchannel, with at most padding around it."""
    rest = _without(text, _BACK).split()
    return all(w in FILLERS or w in SOFT for w in rest) or (
        len(rest) < len(text.split()) and all(w in FILLERS or w in SOFT or w in PRAISED for w in rest))


def _may_become_listening(text: str) -> bool:
    """Words arrive one by one: "that makes" may turn into "that makes sense"."""
    words = text.split()
    for n in range(1, min(4, len(words)) + 1):
        tail = " ".join(words[-n:]) + " "
        if any(p.startswith(tail) for p in _BACK) and _only_listening(" ".join(words[:-n])):
            return True
    return False


def meaningful_words(text: str) -> list:
    return [w for w in _without(normalise(text), _BACK).split() if w not in FILLERS]


def only_stop_words(text: str) -> bool:
    """True for "stop", "okay wait", "ruko" — a request to stop and nothing else."""
    rest = _without(normalise(text), _BACK)
    return _contains(rest, _STOP) and _only(rest, _STOP, AROUND_STOP)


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
    if _contains(_without(t, _BACK), _STOP):
        return "interrupt"
    if after_question and _contains(t, _ANSWER) and _only(t, sorted(_ANSWER + _BACK, key=lambda p: -len(p.split())), SOFT):
        return "answer"
    if _only_listening(t):
        return "resume" if final else "wait"
    if not final and _may_become_listening(t):
        return "wait"
    words = meaningful_words(t)
    if len(words) >= 2:
        return "interrupt"
    return "interrupt" if final else "wait"

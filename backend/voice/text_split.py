"""
Splits a streamed answer into pieces to speak, so the first sentence can be
synthesised while the rest is still being written. Same rules as the
browser's src/speechText.js: no word is ever dropped.
"""
import re

MAX_CHUNK = 400          # edge-tts requests stay well under voice_service's 500-char cap
MIN_CHUNK = 12           # "Yes." is spoken together with the next sentence
FIRST_CLAUSE_MIN = 40    # the first piece may end at a comma, so speech starts sooner

_BOUNDARY = re.compile(r"[.!?…।]+[\"'”’)\]*_]*(?=\s)|\n+")
_ABBREVIATION = re.compile(r"(?:^|[\s(\"'])(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|approx|e\.g|i\.e|u\.s|u\.k|[a-z])\.$", re.I)
_LIST_NUMBER = re.compile(r"(?:^|\n)\s*\d{1,3}\.$")
_SPEAKABLE = re.compile(r"[^\W_]", re.UNICODE)
_FIRST_CLAUSE = re.compile(r"^[\s\S]+?[,;:](?=\s)")


def _table_row(match) -> str:
    cells = [c.strip() for c in match.group(1).split("|") if c.strip()]
    return ", ".join(cells) + "." if cells else " "


def strip_markdown(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-*:?\s*$", " ", text, flags=re.M)   # table rules
    text = re.sub(r"^\s*\|(.+)\|\s*$", _table_row, text, flags=re.M)                     # one sentence a row
    text = re.sub(r"^\s*[-*_]{3,}\s*$", " ", text, flags=re.M)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"#{1,6}\s+", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def _next_end(text: str, first: bool, flush: bool, minimum: int) -> int:
    for m in _BOUNDARY.finditer(text):
        end = m.end()
        if end > MAX_CHUNK:
            break
        piece = text[:end]
        if m.group(0)[0] == "\n":
            if _SPEAKABLE.search(piece):
                return end
            continue
        if _ABBREVIATION.search(piece) or _LIST_NUMBER.search(piece):
            continue
        rest = text[end:].lstrip()
        if not rest and not flush:
            return -1
        if rest[:1].islower():
            continue
        if len(strip_markdown(piece)) >= minimum:
            return end
    if len(text) > MAX_CHUNK:
        part = text[:MAX_CHUNK]
        clause = max(part.rfind(s) for s in (". ", "! ", "? ", "\n", ", ", "; "))
        space = part.rfind(" ")
        return clause + 1 if clause > MAX_CHUNK // 3 else space if space > 0 else MAX_CHUNK
    if first:
        m = _FIRST_CLAUSE.match(text[FIRST_CLAUSE_MIN:])
        if m:
            return FIRST_CLAUSE_MIN + m.end()
    return len(text) if flush else -1


def take_chunks(buffer: str, position: int, flush: bool = False, minimum: int = MIN_CHUNK):
    """Pieces of buffer[position:] ready to speak, and the new position."""
    chunks = []
    while position < len(buffer):
        end = _next_end(buffer[position:], position == 0, flush, minimum)
        if end < 0:
            break
        chunk = buffer[position:position + end].strip()
        if _SPEAKABLE.search(chunk):
            chunks.append(chunk)
        position += end
    return chunks, position

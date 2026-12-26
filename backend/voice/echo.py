"""Removes the assistant's own words picked up by the microphone (same rules as the browser)."""
import re

ECHO_MATCH = 0.75
MIN_ECHO_PREFIX = 4


def _words(text: str) -> list:
    return re.findall(r"[^\W_]+", text.lower().replace("'", "").replace("’", ""))


def is_echo(heard: str, spoken: str) -> bool:
    a, b = _words(heard), _words(spoken)
    if not a or not b:
        return False
    prev = [0] * (len(b) + 1)
    for word in a:
        row = [0]
        for j, other in enumerate(b):
            row.append(prev[j] + 1 if word == other else max(prev[j + 1], row[j]))
        prev = row
    return prev[-1] / len(a) >= ECHO_MATCH


def without_echo(heard: str, spoken: str) -> str:
    if not spoken:
        return heard
    if is_echo(heard, spoken):
        return ""
    said = f" {' '.join(_words(spoken))} "
    tokens = heard.split()
    n = 0
    while n < len(tokens) and f" {' '.join(_words(' '.join(tokens[: n + 1])))} " in said:
        n += 1
    return " ".join(tokens[n:]) if n >= MIN_ECHO_PREFIX else heard

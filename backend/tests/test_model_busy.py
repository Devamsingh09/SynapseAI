"""Rate limits: short waits are sat out, long ones explained, Stop always works."""
import groq
import httpx
import pytest

import chatbot_backend as cb


def limited(retry_after):
    request = httpx.Request("POST", "http://test")
    return groq.RateLimitError("limit", response=httpx.Response(429, headers={"retry-after": str(retry_after)}, request=request), body=None)


@pytest.fixture(autouse=True)
def no_jitter(monkeypatch):
    monkeypatch.setattr(cb.random, "uniform", lambda a, b: 0.0)


def test_waits_then_answers_and_shows_a_busy_step():
    events, outcomes = [], [limited(0.1), "answer"]

    def call(writer):
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result
    assert cb._with_retries(call, events.append) == "answer"
    assert events == [{"status": "busy"}]


def test_long_wait_fails_at_once_with_a_clear_message():
    calls = []

    def call(writer):
        calls.append(1)
        raise limited(864)
    with pytest.raises(groq.RateLimitError) as e:
        cb._with_retries(call, lambda _: None, max_wait=40)
    assert len(calls) == 1
    assert "usage limit" in cb._error_message(e.value) and "15 minutes" in cb._error_message(e.value)
    assert "about a minute" in cb._error_message(limited(20))
    assert "went wrong" in cb._error_message(ValueError("secret detail"))


def test_never_repeats_text_already_shown():
    shown = []

    def call(writer):
        writer({"token": "Hel"})
        raise groq.APIConnectionError(request=httpx.Request("POST", "http://test"))
    with pytest.raises(groq.APIConnectionError):
        cb._with_retries(call, shown.append)
    assert shown == [{"token": "Hel"}]


def test_stop_ends_the_wait():
    def call(writer):
        raise limited(30)
    assert cb._with_retries(call, lambda _: None, should_stop=lambda: True) is None

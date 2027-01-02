"""Rate limits: a busy model is replaced by the next one; when all are busy,
short waits are sat out, long ones explained, and Stop always works."""
from types import SimpleNamespace

import groq
import httpx
import pytest

import chatbot_backend as cb

REQUEST = httpx.Request("POST", "http://test")


def error(kind, status, headers=None, message="error"):
    return kind(message, response=httpx.Response(status, headers=headers or {}, request=REQUEST), body=None)


def limited(retry_after):
    return error(groq.RateLimitError, 429, {"retry-after": str(retry_after)})


@pytest.fixture
def ask(monkeypatch):
    """ask(outcomes) runs _ask_models; outcomes: {model: [what each call returns or raises]}."""
    monkeypatch.setattr(cb.random, "uniform", lambda a, b: 0.0)
    monkeypatch.setattr(cb, "_model_free_at", {})
    monkeypatch.setattr(cb, "_CONNECTION_RETRY_DELAYS_SEC", (0.0, 0.0))
    monkeypatch.setattr(cb, "CHAT_MODELS", [SimpleNamespace(name=n) for n in "abc"])

    def run(outcomes, ways=1, **kwargs):
        run.events, run.calls = [], []

        def calls_for(model):
            def call(writer):
                run.calls.append(model.name)
                result = outcomes[model.name].pop(0)
                if callable(result):
                    result = result(writer)
                if isinstance(result, Exception):
                    raise result
                return result
            return [call] * ways
        return cb._ask_models(calls_for, run.events.append, **kwargs)
    return run


def test_next_model_answers_at_once_when_one_is_busy(ask):
    assert ask({"a": [limited(30)], "b": [limited(30)], "c": ["answer"]}) == "answer"
    assert ask.calls == ["a", "b", "c"] and ask.events == []
    # the busy ones aren't asked again until their limit allows it
    assert ask({"c": ["again"]}) == "again" and ask.calls == ["c"]


def test_preferred_model_is_used_again_when_it_is_free(ask):
    assert ask({"a": [limited(0.05)], "b": ["from b"]}) == "from b"
    cb.time.sleep(0.1)
    assert ask({"a": ["from a"]}) == "from a"


def test_waits_for_the_first_free_model_when_all_are_busy(ask):
    assert ask({"a": [limited(50)], "b": [limited(0.2), "answer"], "c": [limited(50)]}) == "answer"
    assert ask.calls == ["a", "b", "c", "b"] and ask.events == [{"status": "busy"}]


def test_long_wait_fails_at_once_with_a_clear_message(ask):
    with pytest.raises(cb.ModelsBusy) as e:
        ask({"a": [limited(864)], "b": [limited(900)], "c": [limited(870)]}, max_wait=40)
    assert ask.calls == ["a", "b", "c"]
    assert cb._error_message(e.value) == "I've reached my usage limit for now. Please try again in about 15 minutes."


def test_messages():
    assert cb._error_message(cb.ModelsBusy(17.2)) == "I need a short break. Please try again in about 20 seconds."
    assert "5 seconds" in cb._error_message(cb.ModelsBusy(0.5))
    assert "short break" in cb._error_message(limited(20))
    assert "went wrong" in cb._error_message(ValueError("secret detail"))


def test_never_repeats_text_already_shown(ask):
    for failure, kind in ((groq.APIConnectionError(request=REQUEST), groq.APIConnectionError),
                          (limited(1), groq.RateLimitError)):
        def half_an_answer(writer, failure=failure):
            writer({"token": "Hel"})
            return failure
        with pytest.raises(kind):
            ask({"a": [half_an_answer], "b": ["second answer"]})
        assert ask.events == [{"token": "Hel"}] and ask.calls == ["a"]


def test_stop_ends_the_wait(ask):
    asked = []
    assert ask({"a": [limited(5)], "b": [limited(5)], "c": [limited(5)]},
               should_stop=lambda: len(ask.calls) == 3 or asked.append(1)) is None


def test_short_network_failure_is_retried(ask):
    down = groq.APIConnectionError(request=REQUEST)
    assert ask({"a": [down, down, "answer"]}) == "answer"
    with pytest.raises(groq.APIConnectionError):
        ask({"a": [down, down, down]})


def test_botched_tool_call_tries_the_other_way_then_the_next_model(ask):
    botched = error(groq.BadRequestError, 400, message="tool_use_failed")
    assert ask({"a": [botched, botched], "b": ["answer"]}, ways=2) == "answer"
    assert ask.calls == ["a", "a", "b"]


def test_a_broken_backup_is_skipped_but_a_refusal_by_the_main_model_is_not_hidden(ask):
    refused = error(groq.BadRequestError, 400, message="bad request")
    assert ask({"a": [limited(50)], "b": [refused], "c": ["answer"]}) == "answer"
    cb._model_free_at.clear()
    with pytest.raises(groq.BadRequestError):
        ask({"a": [refused], "b": ["answer"]})

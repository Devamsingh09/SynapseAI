"""
'done' is sent as soon as the answer is complete; trimming the history follows,
unseen, before the turn's thread lock is released.
Same fake-graph approach as test_stop_generation.py — no network, no Groq.
"""
import uuid

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

import chatbot_backend as cb
import memory


@tool
def lookup(query: str) -> str:
    """Fake tool."""
    return "tool result"


def _graph():
    g = StateGraph(cb.ChatState)
    g.add_node("chat_node", cb.chat_node)
    g.add_node("tools", ToolNode([lookup]))
    g.add_node("adaptive_evaluator", cb.adaptive_evaluator_node)
    g.add_node("force_finalize", cb.force_finalize_node)
    g.add_node("trim_history", cb.trim_history)
    g.add_edge(START, "chat_node")
    g.add_conditional_edges("chat_node", cb.route_after_answer)
    g.add_conditional_edges("tools", cb.route_after_tools)
    g.add_edge("adaptive_evaluator", "chat_node")
    g.add_conditional_edges("force_finalize", cb.route_after_answer)
    g.add_edge("trim_history", END)
    return g.compile(checkpointer=MemorySaver())


@pytest.fixture
def graph(monkeypatch):
    g = _graph()
    monkeypatch.setattr(cb, "chatbot", g)
    # From the second turn on, everything before the latest exchange is trimmed.
    monkeypatch.setattr(cb, "_split_by_char_budget",
                        lambda messages, budget: (messages[:-2], messages[-2:]) if len(messages) > 2 else ([], messages))
    return g


def _answer(text):
    def fake_llm(messages, writer, should_stop=None):
        writer({"token": text})
        return AIMessage(content=text)
    return fake_llm


def _state(g, thread_id):
    return g.get_state({"configurable": {"thread_id": thread_id}}).values


def test_done_comes_before_the_history_is_trimmed(graph, monkeypatch):
    tid = f"t-{uuid.uuid4()}"
    monkeypatch.setattr(cb, "_run_chat_llm", _answer("First answer."))
    list(cb.iter_chat_stream("first", tid))
    monkeypatch.setattr(cb, "_run_chat_llm", _answer("Second answer."))
    events, at_done = [], None
    for event in cb.iter_chat_stream("second", tid):
        events.append(event)
        if event == ("done", None):
            at_done = len(_state(graph, tid)["messages"])
    assert at_done == 4                                 # the client had its answer first
    assert events == [("token", "Second answer."), ("done", None)]
    assert [m.content for m in _state(graph, tid)["messages"]] == ["second", "Second answer."]
    assert [m["content"] for m in memory.history(tid)] == ["first", "First answer.", "second", "Second answer."]
    assert tid not in cb._active_stop_events


def test_done_comes_after_tool_use_too(graph, monkeypatch):
    calls = []

    def fake_llm(messages, writer, should_stop=None):
        calls.append(1)
        if len(calls) == 1:
            return AIMessage(content="", tool_calls=[{"name": "lookup", "args": {"query": "q"}, "id": "c1", "type": "tool_call"}])
        writer({"token": "Found it."})
        return AIMessage(content="Found it.")

    monkeypatch.setattr(cb, "_run_chat_llm", fake_llm)
    events = list(cb.iter_chat_stream("look something up", f"t-{uuid.uuid4()}"))
    assert events.count(("done", None)) == 1 and events[-1] == ("done", None)
    assert ("token", "Found it.") in events
    assert events.index(("token", "Found it.")) < events.index(("done", None))


def test_memory_failures_never_cost_the_answer_or_any_message(graph, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("disk full")
    monkeypatch.setattr(memory, "archive", broken)
    tid = f"t-{uuid.uuid4()}"
    for n in ("One.", "Two.", "Three."):
        monkeypatch.setattr(cb, "_run_chat_llm", _answer(n))
        assert list(cb.iter_chat_stream("q", tid)) == [("token", n), ("done", None)]
    assert len(_state(graph, tid)["messages"]) == 6     # not stored, so not trimmed
    assert tid not in cb._active_stop_events

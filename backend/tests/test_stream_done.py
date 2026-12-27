"""
'done' is sent as soon as the answer is complete; the history summary that may
follow runs after it, unseen, before the turn's thread lock is released.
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
    g.add_node("summarize_conversation", cb.summarize_conversation)
    g.add_edge(START, "chat_node")
    g.add_conditional_edges("chat_node", cb.should_summarize)
    g.add_conditional_edges("tools", cb.route_after_tools)
    g.add_edge("adaptive_evaluator", "chat_node")
    g.add_conditional_edges("force_finalize", cb.should_summarize)
    g.add_edge("summarize_conversation", END)
    return g.compile(checkpointer=MemorySaver())


class FakeSummaryLLM:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def invoke(self, messages, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("summary model down")
        return AIMessage(content="SUMMARY")


@pytest.fixture
def graph(monkeypatch):
    g = _graph()
    monkeypatch.setattr(cb, "chatbot", g)
    # From the second turn on, everything before the latest exchange is summarised.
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


def test_done_comes_before_the_summary_runs(graph, monkeypatch):
    summary = FakeSummaryLLM()
    monkeypatch.setattr(cb, "summary_llm", summary)
    tid = f"t-{uuid.uuid4()}"
    monkeypatch.setattr(cb, "_run_chat_llm", _answer("First answer."))
    list(cb.iter_chat_stream("first", tid))
    assert summary.calls == 0                           # one exchange: nothing to summarise

    monkeypatch.setattr(cb, "_run_chat_llm", _answer("Second answer."))
    events, calls_at_done = [], None
    for event in cb.iter_chat_stream("second", tid):
        events.append(event)
        if event == ("done", None):
            calls_at_done = summary.calls
    assert calls_at_done == 0                           # the client had its answer first
    assert summary.calls == 1                           # ...and the summary still ran
    assert events == [("token", "Second answer."), ("done", None)]
    state = _state(graph, tid)
    assert state["summary"] == "SUMMARY"
    assert [m.content for m in state["messages"]] == ["second", "Second answer."]
    assert tid not in cb._active_stop_events


def test_done_comes_after_tool_use_too(graph, monkeypatch):
    monkeypatch.setattr(cb, "summary_llm", FakeSummaryLLM())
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


def test_a_failed_summary_after_the_answer_is_not_reported_as_an_error(graph, monkeypatch):
    monkeypatch.setattr(cb, "summary_llm", FakeSummaryLLM(fail=True))
    tid = f"t-{uuid.uuid4()}"
    monkeypatch.setattr(cb, "_run_chat_llm", _answer("One."))
    list(cb.iter_chat_stream("first", tid))
    monkeypatch.setattr(cb, "_run_chat_llm", _answer("Two."))
    events = list(cb.iter_chat_stream("second", tid))
    assert events == [("token", "Two."), ("done", None)]
    assert tid not in cb._active_stop_events
    monkeypatch.setattr(cb, "_run_chat_llm", _answer("Three."))      # the thread isn't stuck
    assert list(cb.iter_chat_stream("third", tid))[-1] == ("done", None)

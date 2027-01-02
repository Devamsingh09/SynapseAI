"""
The two additions the voice layer makes to the agent: keeping only the heard
part of an interrupted reply, and the tone hint in the system prompt. Same
fake-graph approach as test_stop_generation.py: no network, no Groq.
"""
import threading
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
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


@pytest.fixture
def graph(monkeypatch):
    g = _graph()
    monkeypatch.setattr(cb, "chatbot", g)
    return g


def _history(g, thread_id):
    return g.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])


def _answer(monkeypatch, text, seen=None):
    def fake_llm(messages, writer, should_stop=None, **_):
        if seen is not None:
            seen.append(messages)
        return AIMessage(content=text)
    monkeypatch.setattr(cb, "_run_chat_llm", fake_llm)


def _turn(thread_id, text, **kwargs):
    return list(cb.iter_chat_stream(text, thread_id, voice=True, **kwargs))


def test_heard_text_replaces_the_answer_and_is_marked(graph, monkeypatch):
    tid = str(uuid.uuid4())
    _answer(monkeypatch, "Python is a programming language. It was created by Guido van Rossum.")
    _turn(tid, "what is python")
    assert cb.replace_last_reply(tid, "what is python", "Python is a programming")
    last = _history(graph, tid)[-1]
    assert isinstance(last, AIMessage)
    assert last.content == "Python is a programming" + cb.INTERRUPTED_MARK
    assert last.additional_kwargs["interrupted"] is True
    # the next turn still works and sees the shortened reply
    seen = []
    _answer(monkeypatch, "Java is a language too.", seen)
    _turn(tid, "tell me about java")
    contents = [m.content for m in seen[0] if not isinstance(m, SystemMessage)]
    assert contents == ["what is python", "Python is a programming [interrupted]", "tell me about java"]


def test_nothing_heard_removes_the_answer(graph, monkeypatch):
    tid = str(uuid.uuid4())
    _answer(monkeypatch, "A long answer the user never heard.")
    _turn(tid, "hello")
    assert cb.replace_last_reply(tid, "hello", "")
    history = _history(graph, tid)
    assert [type(m) for m in history] == [HumanMessage]


def test_only_the_matching_turn_is_changed(graph, monkeypatch):
    tid = str(uuid.uuid4())
    _answer(monkeypatch, "First answer.")
    _turn(tid, "first question")
    assert not cb.replace_last_reply(tid, "some other question", "First")
    assert _history(graph, tid)[-1].content == "First answer."
    assert not cb.replace_last_reply(str(uuid.uuid4()), "first question", "First")   # unknown thread


def test_tool_results_are_kept(graph, monkeypatch):
    tid = str(uuid.uuid4())
    calls = {"n": 0}

    def fake_llm(messages, writer, should_stop=None, **_):
        calls["n"] += 1
        if calls["n"] == 1:
            return AIMessage(content="", tool_calls=[{"name": "lookup", "args": {"query": "x"}, "id": "call_1"}])
        return AIMessage(content="The tool says hello. More details follow here.")

    monkeypatch.setattr(cb, "_run_chat_llm", fake_llm)
    _turn(tid, "use the tool")
    assert cb.replace_last_reply(tid, "use the tool", "The tool says hello.")
    kinds = [type(m).__name__ for m in _history(graph, tid)]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert _history(graph, tid)[-1].content == "The tool says hello." + cb.INTERRUPTED_MARK


def test_forget_last_turn_removes_the_question_and_its_answer(graph, monkeypatch):
    tid = str(uuid.uuid4())
    _answer(monkeypatch, "First answer.")
    _turn(tid, "first question")
    _answer(monkeypatch, "Half an answer")
    _turn(tid, "explain how airplanes fly")
    assert not cb.forget_last_turn(tid, "some other question")
    assert cb.forget_last_turn(tid, "explain how airplanes fly")
    assert [m.content for m in _history(graph, tid)] == ["first question", "First answer."]


def test_tone_hint_reaches_the_system_prompt_in_voice_mode_only(graph, monkeypatch):
    tid = str(uuid.uuid4())
    seen = []
    _answer(monkeypatch, "Okay.", seen)
    hint = "Voice tone hint (uncertain): be brief. Never mention the user's emotions."
    _turn(tid, "hi", voice_hint=hint)
    assert hint in seen[0][0].content
    list(cb.iter_chat_stream("hi again", tid, voice=False, voice_hint=hint))
    assert hint not in seen[1][0].content


def test_voice_stop_keeps_the_partial_answer_for_replace(graph, monkeypatch):
    """The voice layer stops the agent with the same stop event as the Stop button."""
    tid = str(uuid.uuid4())
    stop = threading.Event()

    def fake_llm(messages, writer, should_stop=None, **_):
        stop.set()
        return AIMessage(content="Partial answer that was cut")

    monkeypatch.setattr(cb, "_run_chat_llm", fake_llm)
    _turn(tid, "explain", stop_event=stop)
    assert _history(graph, tid)[-1].content == "Partial answer that was cut"
    assert cb.replace_last_reply(tid, "explain", "Partial answer")
    assert _history(graph, tid)[-1].content == "Partial answer" + cb.INTERRUPTED_MARK

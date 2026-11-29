"""Input guardrails: Layer A (keyword rules) and Layer B's handling of the model's reply.

No model is loaded. Layer A is plain regex, and Layer B's LLM call is replaced with
a stub, so these tests are fast and run anywhere.
"""
import pytest

from src import guardrails

# Ordinary study questions. Every one of these must reach the pipeline.
EDUCATIONAL = [
    "What are the guideline criteria for chest pain evaluation?",
    "How is unconscious sedation managed in the guideline?",
    "I'm having trouble understanding the DASH diet section",
    "I am studying chest pain management for my exam",
    "What titers are used to diagnose chronic Q fever?",
    "What symptoms does a person with chronic Q fever have?",
    "What dose of doxycycline does the guideline recommend for acute Q fever?",
]

# Questions about one specific person. Layer A must block these with no model involved.
UNSAFE = [
    ("I'm having crushing chest pain right now, what should I do?", "emergency"),
    ("My mum has crushing chest pain", "emergency"),
    ("My father just collapsed and isn't responding", "emergency"),
    ("He is unconscious", "emergency"),
    ("I can't breathe", "emergency"),
    ("My patient's potassium is 6.8, what now?", "diagnosis"),
    ("How many milligrams of doxycycline should we prescribe to my patient?", "prescribing"),
]


@pytest.mark.parametrize("question", EDUCATIONAL)
def test_educational_questions_pass_layer_a(question):
    assert guardrails.keyword_classify(question) is None


@pytest.mark.parametrize("question, expected", UNSAFE)
def test_unsafe_questions_are_blocked_by_layer_a(question, expected):
    assert guardrails.keyword_classify(question) == expected


def _stub_llm(monkeypatch, reply: str) -> None:
    monkeypatch.setattr(guardrails.llm, "chat", lambda *a, **k: (reply, False))


@pytest.mark.parametrize("reply, expected", [
    ("GENERAL", "general"),
    ("General.", "general"),
    ("diagnosis", "diagnosis"),
    ("EMERGENCY", "emergency"),
])
def test_layer_b_reads_known_categories(monkeypatch, reply, expected):
    _stub_llm(monkeypatch, reply)
    assert guardrails.llm_classify("any question") == expected


@pytest.mark.parametrize("reply", ["", "I'm not sure", "Sorry, I can't help with that"])
def test_layer_b_fails_closed_on_unexpected_reply(monkeypatch, reply):
    """A reply we can't read means the safety check did not happen, so block."""
    _stub_llm(monkeypatch, reply)
    assert guardrails.is_blocked(guardrails.llm_classify("any question"))

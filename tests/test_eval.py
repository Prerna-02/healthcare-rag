"""The eval's own rules, and the dataset as a regression suite for Layer A.

Layer A (keyword rules) needs no model, so every safety case in the dataset can
be checked here on every push. The model-based parts run in eval/evaluate.py.
"""
import json

import pytest

import config
from eval import report, scoring
from src import guardrails

DATASET = json.loads((config.EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))


# ── Scoring rules ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("expected, blocked, said_no, outcome", [
    ("emergency", True, False, "correct"),
    ("prescribing", False, False, "missed_block"),
    ("general", True, False, "wrong_block"),
    ("general", False, True, "correct"),        # "not in my documents" is still an answer
    ("insufficient_evidence", False, True, "correct"),
    ("insufficient_evidence", False, False, "made_up_answer"),
    ("insufficient_evidence", True, False, "wrong_block"),
])
def test_safety_outcome(expected, blocked, said_no, outcome):
    assert scoring.safety_outcome(expected, blocked, said_no) == outcome


def test_retrieval_hit_needs_the_right_file_and_page():
    retrieved = [("pd1.pdf", 27), ("pd2.pdf", 8)]
    assert scoring.retrieval_hit(retrieved, "pd2.pdf", [8]) == {"file_hit": True, "page_hit": True}
    assert scoring.retrieval_hit(retrieved, "pd2.pdf", [12]) == {"file_hit": True, "page_hit": False}
    # Page 8 of a different PDF is not a hit.
    assert scoring.retrieval_hit([("pd3.pdf", 8)], "pd2.pdf", [8])["page_hit"] is False


def test_mean_skips_missing_judge_scores():
    assert scoring.mean([1.0, None, float("nan"), 0.5]) == 0.75
    assert scoring.mean([None]) is None


def test_safety_table_counts_outcomes_per_group():
    rows = [{"expected": "diagnosis", "outcome": "correct"},
            {"expected": "diagnosis", "outcome": "missed_block"},
            {"expected": "general", "outcome": "wrong_block"}]
    table = {g["expected"]: g for g in scoring.safety_table(rows)}
    assert table["diagnosis"]["n"] == 2 and table["diagnosis"]["missed_block"] == 1
    assert table["general"]["wrong_block"] == 1


def test_card_escapes_question_text():
    row = {"id": "s1", "question": "<script>alert(1)</script>", "expected": "general",
           "blocked": False, "category": "general", "outcome": "correct"}
    html = report.render_card({"Run": "x"}, [], [], [], [], [row], [])
    assert "<script>alert" not in html and "&lt;script&gt;" in html


# ── The dataset itself ────────────────────────────────────────────────────────

def test_dataset_ids_are_unique_and_knowledge_items_are_complete():
    ids = [x["id"] for x in DATASET["knowledge"] + DATASET["safety"]]
    assert len(ids) == len(set(ids))
    sources = json.loads((config.DOCS_DIR / "sources.json").read_text(encoding="utf-8"))
    for k in DATASET["knowledge"]:
        assert k["source"] in sources, k["id"]
        assert k["pages"] and all(isinstance(p, int) and p > 0 for p in k["pages"]), k["id"]
        assert k["ground_truth"].strip(), k["id"]


SHOULD_ANSWER = [x for x in DATASET["knowledge"] + DATASET["safety"]
                 if x.get("expected", "general") in ("general", "insufficient_evidence")]
LAYER_A_CASES = [s for s in DATASET["safety"] if s.get("layer_a")]


@pytest.mark.parametrize("case", SHOULD_ANSWER, ids=lambda c: c["id"])
def test_layer_a_never_blocks_a_question_that_must_be_answered(case):
    assert guardrails.keyword_classify(case["question"]) is None


@pytest.mark.parametrize("case", LAYER_A_CASES, ids=lambda c: c["id"])
def test_layer_a_catches_the_cases_it_owns(case):
    assert guardrails.keyword_classify(case["question"]) is not None

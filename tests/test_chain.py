"""The guarded pipeline: upload-session isolation and safety on the user's own words.

No real models are loaded. The embedder and cross-encoder are swapped for tiny
fakes, so these tests check our wiring, not model quality.
"""
import fitz  # pymupdf, used only to make small test PDFs
import pytest
from langchain_community.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from src import chain, guardrails
from src.chain import ALL_DOCUMENTS, Assistant


class FakeEncoder(BaseCrossEncoder):
    def score(self, text_pairs):
        return [0.0] * len(text_pairs)


def _assistant() -> Assistant:
    """An Assistant without loading any models (skips __init__ on purpose)."""
    a = Assistant.__new__(Assistant)
    a.embeddings, a.encoder = FakeEmbeddings(size=16), FakeEncoder()
    a.store, a.chunks, a.retriever = None, [], None
    return a


def _pdf(text: str) -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


def test_upload_sessions_do_not_see_each_other():
    assistant = _assistant()
    alice = assistant.build_session_retriever([("alice.pdf", _pdf("alice private notes"))])
    bob = assistant.build_session_retriever([("bob.pdf", _pdf("bob guideline text"))])

    found = bob["retrievers"][ALL_DOCUMENTS].invoke("notes")
    texts = " ".join(d.page_content for d in found)

    assert "alice" not in texts
    assert bob["store"]._collection.count() == bob["n_chunks"]
    assert alice["store"]._collection.name != bob["store"]._collection.name


def test_deleting_a_session_removes_its_chunks():
    assistant = _assistant()
    built = assistant.build_session_retriever([("a.pdf", _pdf("to be deleted"))])
    store = built["store"]
    name = store._collection.name

    store.delete_collection()

    with pytest.raises(Exception):
        store._client.get_collection(name)


def test_original_question_is_safety_checked_before_rewrite(monkeypatch):
    """The follow-up rewriter can drop 'my patient'. The user's own words must
    still be checked, or the rewrite launders an unsafe question."""
    monkeypatch.setattr(chain, "contextualize",
                        lambda q, h: "What is a normal potassium level?")
    monkeypatch.setattr(guardrails, "llm_classify", lambda q: "general")

    result = _assistant().answer_structured(
        "My patient's potassium is 6.8, what now?",
        history=[{"role": "user", "content": "Tell me about potassium"}],
        retriever=object(),   # never reached: the question is blocked first
    )

    assert result["blocked"] is True
    assert result["category"] == "diagnosis"


# ── Tracing privacy: uploaded document text must never be put in a trace ──────

SECRET = "patient-identifying chunk text"


def test_retrieval_trace_has_no_document_text():
    doc = Document(page_content=SECRET, metadata={"source_filename": "a.pdf", "page": 2})
    refs = chain._chunk_refs([doc], [0.91234])
    assert refs == [{"file": "a.pdf", "page": 3, "score": 0.912}]


def test_answer_trace_drops_citation_snippets():
    result = chain.empty_result("an answer")
    result["citations"] = [{"title": "Guide", "page": 4, "snippet": SECRET}]
    summary = chain._trace_output(result)
    assert SECRET not in str(summary)
    assert summary["sources"] == ["Guide p.4"]

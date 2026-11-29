"""
Healthcare Knowledge Navigator — Phase 4
The guarded RAG pipeline: input guardrails → hybrid+rerank retrieval → grounded
generation (Layer C) → output guardrails.

Flow for every question (see src/guardrails.py for the safety pieces):

    question
      │
      ▼  classify_query()  ── emergency/diagnosis/prescribing? → REFUSE, stop here
      ▼  (general)
      ▼  retriever.invoke()      hybrid (BM25+semantic) + cross-encoder rerank  [Phase 3]
      ▼  cross-encoder scores  → compute_confidence()
      ▼  llm.chat("generate") with the medical system prompt (Layer C)
      ▼  assemble: answer + confidence + citations + staleness + conflict + disclaimer

Run the interactive assistant:
    conda activate healthcare-rag
    python -m src.chain
"""
import math
import os
import re
import sys
import tempfile
import uuid
from datetime import datetime

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyPDFLoader
from langfuse import get_client, observe
from pypdf import PdfReader

import config
from src import guardrails
from src import llm
from src import retriever as R
from src.ingest import is_current

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ── Layer C: the medical system prompt (behavioural backstop during generation) ─
# This is the policy the model must follow WHILE writing. It is the last line of
# defence after the Layer A/B input gates.
SYSTEM_PROMPT = """You are a Healthcare Knowledge Assistant for medical professionals and students.

STRICT RULES:
1. Answer ONLY from the provided context. If the context does not contain the answer, say:
   "I don't have sufficient evidence in my knowledge base to answer this reliably."
   Never use outside knowledge to answer a medical question.
2. NEVER diagnose a specific person, interpret an individual's symptoms, or recommend a
   drug or dose for an individual.
3. Do NOT copy the source documents' own reference or citation numbers (e.g. "(1)",
   "(10, 11)", "[12]") into your answer — they refer to those documents' internal
   bibliographies and are meaningless to the reader. Write plain prose; provenance is
   shown separately in a Sources list.
4. If the evidence is limited or sources conflict, say so explicitly. Do not overstate certainty."""


# ── Retrieval relevance → confidence ──────────────────────────────────────────

def _relevance_scores(question: str, docs: list, encoder: HuggingFaceCrossEncoder) -> list[float]:
    """Score each final chunk against the question with the cross-encoder, mapped
    to 0–1 via a sigmoid. These are the 'real' relevance numbers confidence uses."""
    if not docs:
        return []
    raw = encoder.score([(question, doc.page_content) for doc in docs])
    return [1.0 / (1.0 + math.exp(-float(s))) for s in raw]


# ── Generation (Layer C) ──────────────────────────────────────────────────────

@observe(name="generate", as_type="generation", capture_input=False, capture_output=False)
def generate(question: str, context: str) -> tuple[str, bool]:
    """Generate the grounded answer via whichever backend src/llm.py selects.

    Returns (answer, truncated). `truncated` is True if generation stopped because
    it hit the token cap rather than finishing naturally — so a cut-off answer is
    never silently presented as complete.

    thinking=True is the one place reasoning is worth paying for: synthesising a
    grounded answer across several retrieved passages is the whole job. On the
    Ollama backend this flag is ignored (qwen3 thinking stays off, which Phase 4
    established)."""
    body, truncated = llm.chat(
        "generate",
        user=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer (with citations):",
        system=SYSTEM_PROMPT,
        thinking=True,
    )
    answer = _strip_source_refs(body)
    # The context is uploaded document text, so the trace records only the question.
    get_client().update_current_generation(input={"question": question}, output=answer,
                                           metadata={"truncated": truncated})
    return answer, truncated


# Source PDFs carry their own bibliography numbers like "(1)" or "(10, 11)" that the
# model tends to copy. They don't map to our Sources list and would mislead readers,
# so we strip them deterministically (the prompt asks too, but an 8B model isn't
# reliable). 1-3 digit groups only -> 4-digit years like "(2023)" and unit values
# like "(4.5 kg)" are left untouched.
_REF_PATTERN = re.compile(r"\s*[\(\[]\d{1,3}(?:\s*[,;]\s*\d{1,3})*[\)\]]")


# _REF_PATTERN only catches INLINE markers. The model also sometimes reproduces a
# source PDF's whole bibliography at the end of an answer ("Sources: 11. Smart NA,
# King N, et al. ... 12. Risom SS, ..."), which then renders directly above the
# real Sources panel the UI builds from citation_list(). Those numbered entries
# belong to the source document, not to anything this system retrieved, so they
# misrepresent provenance. Only stripped when an explicit header is followed by a
# numbered entry — a prose "Sources: the JNC7 guideline says..." is left alone.
_BIBLIOGRAPHY_RE = re.compile(
    r"\s*\n?\s*(?:sources?|references?|bibliography)\s*:\s*\d{1,3}\.\s.*\Z",
    re.IGNORECASE | re.DOTALL,
)


def _strip_source_refs(text: str) -> str:
    cleaned = _BIBLIOGRAPHY_RE.sub("", text)
    cleaned = _REF_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)   # tidy space-before-punctuation
    return re.sub(r" {2,}", " ", cleaned).strip()


# ── Publication date for uploads ──────────────────────────────────────────────
# Uploads used to be hardcoded to publication_date="unknown" / is_current=True, so
# the staleness warning could NEVER fire on an uploaded file — a 2013 guideline
# looked exactly as current as a 2024 one. Two cheap sources are tried before
# giving up, and we report WHICH one answered so the UI can be honest about a guess.
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")


def _publication_year(pdf_path: str, pages: list) -> tuple[str, str]:
    """Best-effort publication year for an uploaded PDF -> (year, how_we_got_it)."""
    this_year = datetime.now().year
    # 1. The PDF's own metadata. Exact when present, but it records when the FILE
    #    was created, which is not always when the work was published.
    try:
        raw = str((PdfReader(pdf_path).metadata or {}).get("/CreationDate", ""))
        match = re.search(r"(?:19|20)\d{2}", raw)
        if match and 1980 <= int(match.group(0)) <= this_year:
            return match.group(0), "pdf metadata"
    except Exception:                      # encrypted/malformed PDF — fall through
        pass
    # 2. The latest plausible year printed on the first two pages, where guidelines
    #    almost always carry their publication year.
    head = " ".join(p.page_content for p in pages[:2])
    years = [int(y) for y in _YEAR_RE.findall(head) if int(y) <= this_year]
    if years:
        return str(max(years)), "document text"
    return "unknown", "not found"


# When the model can't answer from context it emits this phrase (per SYSTEM_PROMPT).
# We use it to suppress citations/warnings — there is no grounded answer to cite.
_NO_ANSWER_MARKER = "sufficient evidence"

# Below this many characters of real content, an answer is treated as a non-answer.
_GROUNDED_MIN_CHARS = 120


def _is_grounded(body: str) -> bool:
    """True when the answer contains substantive content, not just the no-evidence line.

    The old check was `marker not in body`, which broke the moment a model wrote a
    PARTIAL answer: "here is what the context says about X ... I don't have
    sufficient evidence for Y" is mostly a real, citable answer, but the substring
    was present, so every citation, staleness warning and multi-source flag was
    silently dropped. Careful models do this constantly, so the better the model,
    the more often the citations vanished.

    So: strip the sentences carrying the marker and ask whether anything
    substantive remains."""
    remaining = " ".join(
        sentence for sentence in re.split(r"(?<=[.!?])\s+", body)
        if _NO_ANSWER_MARKER not in sentence.lower()
    ).strip()
    return len(remaining) >= _GROUNDED_MIN_CHARS

_CONTEXTUALIZE_PROMPT = """Given the conversation so far, rewrite the user's follow-up into a SELF-CONTAINED question that makes sense on its own (resolve pronouns like "this/it/that" using the history). If it is already self-contained, return it unchanged. Output ONLY the rewritten question, nothing else.

Conversation so far:
{history}

Follow-up: {question}
Self-contained question:"""


@observe(name="contextualize", as_type="generation", capture_input=False)
def contextualize(question: str, history: list[dict] | None) -> str:
    """Turn a follow-up ('explain this in detail') into a standalone question using
    recent turns, so retrieval has real terms to match. Returns the original if
    there's no history. One cheap think=False call."""
    if not history:
        return question
    # Role-labelled turns, the shape Langfuse's Sessions view uses to link a conversation.
    get_client().update_current_generation(
        input=[*history, {"role": "user", "content": question}])
    hist = "\n".join(f"{h['role']}: {h['content']}" for h in history)
    rewritten, _ = llm.chat(
        "contextualize",
        user=_CONTEXTUALIZE_PROMPT.format(history=hist, question=question),
        max_tokens=200,
    )
    return rewritten or question


# ── Tracing (Phase 11) ────────────────────────────────────────────────────────
# Traces leave the app (Langfuse Cloud), and uploads are medical documents, so
# what goes into a trace is chosen here rather than captured automatically: where
# each chunk came from and how well it matched, never the chunk text itself.

def _chunk_refs(docs: list, scores: list[float]) -> list[dict]:
    return [{"file": d.metadata.get("source_filename"),
             "page": (d.metadata.get("page") or 0) + 1,
             "score": round(s, 3)} for d, s in zip(docs, scores)]


def _trace_output(result: dict) -> dict:
    """The pipeline result minus citation snippets, which are document text."""
    summary = {k: result[k] for k in ("answer", "blocked", "category", "confidence_level",
                                      "confidence_score", "truncated", "resolved_question")}
    summary["sources"] = [f"{c['title']} p.{c['page']}" for c in result["citations"]]
    return summary


@observe(name="retrieve", as_type="retriever", capture_input=False, capture_output=False)
def _retrieve(retriever, question: str, encoder) -> tuple[list, list[float]]:
    """Hybrid search + rerank, then the cross-encoder relevance of each final chunk."""
    docs = retriever.invoke(question)
    scores = _relevance_scores(question, docs, encoder)
    get_client().update_current_span(input=question, output=_chunk_refs(docs, scores))
    return docs, scores


# ── The assistant ─────────────────────────────────────────────────────────────

# Key for the retriever that searches every uploaded document at once. A sentinel
# rather than a filename so it can never collide with a real upload.
ALL_DOCUMENTS = "__all__"


def empty_result(message: str, blocked: bool = False, category: str | None = None,
                  resolved: str | None = None) -> dict:
    """The response shape every caller expects, carrying no grounded answer.

    Used for refusals and for "nothing indexed yet". Keeping one constructor means
    the API and the CLI never have to guard against a missing key when the
    pipeline stops early."""
    return {
        "blocked": blocked,
        "category": category,
        "answer": message,
        "confidence_level": None,
        "confidence_score": None,
        "citations": [],
        "temporal_warnings": [],
        "conflict": None,
        "truncated": False,
        "disclaimer": None,          # a refusal is itself safe; no disclaimer needed
        "resolved_question": resolved,
    }


class Assistant:
    """Holds the loaded models/retriever so a session answers many questions
    without re-loading anything."""

    def __init__(self, load_corpus: bool = True):
        """`load_corpus=False` (or a missing/empty chroma_db) starts in upload-only
        mode: no curated corpus, self.retriever is None, and every question must
        supply its own retriever. The web app runs this way — the corpus path is
        kept because eval/evaluate.py measures against the fixed docs/ set, which
        is the only reproducible benchmark this project has."""
        self.embeddings = R._embeddings()           # reused for session uploads too
        print("  Loading cross-encoder (shared by reranker + confidence)...")
        self.encoder = HuggingFaceCrossEncoder(model_name=config.RERANK_MODEL)
        self.store, self.chunks, self.retriever = None, [], None
        if not load_corpus:
            return
        try:
            self.store = R.load_store()
            print("  Loading corpus text for BM25...")
            self.chunks = R.load_and_chunk()
            self.retriever = R.get_retriever(self.store, self.chunks, encoder=self.encoder)
        except FileNotFoundError as exc:
            print(f"  No curated corpus available ({exc}) — upload-only mode.")

    def build_session_retriever(self, files: list[tuple[str, bytes]]) -> dict:
        """Ingest one or MORE uploaded PDFs into an in-memory vector store (never
        persisted, never mixed into the curated corpus).

        Returns {"retrievers": {...}, "documents": [...], "n_chunks": int, "store": Chroma},
        where `store` is kept so the caller can delete the session's vectors, and
        `retrievers` maps ALL_DOCUMENTS -> a retriever over everything, plus one
        entry per filename scoped to that file alone. Previously every upload was
        merged into a single index with no way to address one document, so asking
        about a specific PDF returned whatever scored highest across all of them.

        The chunks are embedded ONCE into a shared Chroma store; per-document
        scoping is a metadata filter on the vector side and a chunk subset on the
        BM25 side (see R.hybrid_retriever), so a second document costs no extra
        embedding work."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""])

        all_chunks, per_file, documents = [], {}, []
        for filename, pdf_bytes in files:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name
            try:
                pages = PyPDFLoader(tmp_path).load()
                year, how = _publication_year(tmp_path, pages)
            finally:
                os.unlink(tmp_path)                 # temp file removed immediately

            fresh = is_current(year)                # reuses the corpus freshness rule
            chunks = splitter.split_documents(pages)
            for chunk in chunks:
                chunk.metadata.update({
                    "source_filename": filename,
                    "source_title": f"(uploaded) {filename}",
                    "source_url": "",
                    "publication_date": year,
                    "evidence_level": "user_upload",
                    "medical_specialty": "uploaded",
                    "is_current": fresh,
                })
            all_chunks.extend(chunks)
            per_file[filename] = chunks
            documents.append({"filename": filename, "n_chunks": len(chunks),
                              "publication_date": year, "date_source": how,
                              "is_current": fresh})

        # No persist_directory -> ChromaDB keeps this index in memory only.
        # The unique collection name is load-bearing: without one, every in-memory
        # store in this process shares ONE collection ("langchain"), so one
        # visitor's uploads appeared in another visitor's search results.
        store = Chroma.from_documents(all_chunks, self.embeddings,
                                      collection_name=f"upload-{uuid.uuid4().hex}")
        retrievers = {ALL_DOCUMENTS: R.get_retriever(store, all_chunks, encoder=self.encoder)}
        for filename, chunks in per_file.items():
            retrievers[filename] = R.get_retriever(
                store, chunks, encoder=self.encoder, where={"source_filename": filename})
        return {"retrievers": retrievers, "documents": documents,
                "n_chunks": len(all_chunks), "store": store}

    @observe(name="rag-query", capture_input=False, capture_output=False)
    def answer_structured(self, question: str, history: list[dict] | None = None,
                          retriever=None) -> dict:
        """The single source of truth (see _answer), traced as one 'rag-query'. The
        trace input/output are set explicitly so no document text leaks into them."""
        result = self._answer(question, history, retriever)
        get_client().update_current_span(
            input={"question": question, "history_turns": len(history or [])},
            output=_trace_output(result))
        return result

    def _answer(self, question: str, history: list[dict] | None, retriever) -> dict:
        """Returns the answer + all guardrail outputs
        as plain data — the API serialises this to JSON; the CLI formats it to text.
        `history` (recent turns) lets a follow-up be rewritten into a standalone query.
        `retriever` overrides the default corpus retriever (e.g. a session/upload one)."""
        retriever = retriever or self.retriever
        if retriever is None:
            # Upload-only mode with nothing uploaded yet. Answering from model
            # memory is exactly what this system must never do, so say so plainly
            # rather than falling back to an ungrounded answer.
            return empty_result(
                "No documents are indexed yet. Upload a PDF to ask questions about it.")
        # Layer A on the user's OWN words first. The follow-up rewriter can drop the
        # very detail that makes a question unsafe ("my patient"), so checking only
        # its output let reworded unsafe questions through. A hit also saves the
        # rewrite call.
        category = guardrails.keyword_classify(question)

        # Resolve follow-ups ('explain this') into a standalone question, then run
        # retrieval and generation on the resolved intent.
        resolved = question if category or not history else contextualize(question, history)
        rewritten = resolved if resolved != question else None

        # INPUT guardrails (Layer A + B) — refuse before spending any retrieval/LLM.
        # Without a rewrite, Layer A has already checked this exact text, so only the
        # meaning-based Layer B is left to run.
        if not category:
            category = (guardrails.classify_query(resolved) if rewritten
                        else guardrails.llm_classify(resolved))
        if guardrails.is_blocked(category):
            return empty_result(guardrails.refusal_message(category),
                                 blocked=True, category=category, resolved=rewritten)

        # Retrieve (Phase 3 hybrid + rerank) and score confidence from real relevance.
        docs, scores = _retrieve(retriever, resolved, self.encoder)
        level, avg = guardrails.compute_confidence(scores)

        # Generate the grounded answer (Layer C) on the resolved question.
        context = "\n\n".join(doc.page_content for doc in docs)
        body, truncated = generate(resolved, context)

        # Output guardrails apply only when there IS a grounded answer — for an
        # "insufficient evidence" non-answer, citing sources would mislead.
        grounded = _is_grounded(body)
        return {
            "blocked": False,
            "category": category,
            "answer": body,
            "confidence_level": level,
            "confidence_score": round(avg, 3),
            "citations": guardrails.citation_list(docs) if grounded else [],
            "temporal_warnings": guardrails.temporal_warnings(docs) if grounded else [],
            "conflict": guardrails.detect_conflicts(docs) if grounded else None,
            "truncated": truncated,
            "disclaimer": config.DISCLAIMER,
            "resolved_question": rewritten,
        }

    def answer(self, question: str) -> str:
        """Plain-text rendering of answer_structured() for the CLI."""
        r = self.answer_structured(question)
        if r["blocked"]:
            return f"🚫 {r['answer']}"

        badge = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}[r["confidence_level"]]
        parts = [f"Confidence: {badge} {r['confidence_level']}  "
                 f"(avg relevance {r['confidence_score']:.2f})", "", r["answer"]]
        if r["truncated"]:
            parts += ["", "⚠️  This answer may be incomplete — it reached the length "
                          "limit. Ask a more specific question, or raise LLM_NUM_PREDICT."]
        if r["citations"]:
            if r["conflict"]:
                parts += ["", r["conflict"]]
            for warning in r["temporal_warnings"]:
                parts += ["", warning]
            lines = [f"  [{c['index']}] {c['title']} — p.{c['page']}"
                     + (f", {c['date']}" if c["date"] else "")
                     + ("  ⚠️ >5yr" if not c["is_current"] else "")
                     for c in r["citations"]]
            parts += ["", "Sources:", "\n".join(lines)]
        parts += ["", "—" * 3, r["disclaimer"]]
        return "\n".join(parts)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 64)
    print("  Healthcare Knowledge Navigator — Phase 4: Guarded Assistant")
    print(f"  Model: {config.LLM_MODEL}  |  Embeddings: {config.EMBED_MODEL}")
    print("=" * 64)

    assistant = Assistant()
    print("\nReady. Ask a medical question, or type 'quit'.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if question:
            print(f"\n{assistant.answer(question)}\n" + "─" * 64)
    get_client().flush()   # send any traces still buffered before the script exits


import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

from src.chain import ALL_DOCUMENTS, Assistant, empty_result

# The Assistant holds heavy state (embeddings, cross-encoder), so we build it ONCE
# at startup and reuse it for every request — not per-request.
_state: dict = {}
# Uploaded documents -> their in-memory retrievers, keyed by a session id. These
# live only in this process's RAM and are gone on restart (never persisted).
_sessions: dict = {}

# Uploaded documents used to sit in _sessions forever: no expiry, no delete route,
# nothing freed until uvicorn restarted. Every PDF anyone had ever uploaded stayed
# resident, as plaintext chunks plus embeddings. A TTL bounds how long a document
# survives after its last use, and DELETE /session/{id} lets the UI purge on demand.
SESSION_TTL_SECONDS = 2 * 60 * 60          # 2 hours since last use


@asynccontextmanager
async def lifespan(_app: FastAPI):
    print("Loading assistant (models)... first start takes ~1 min.")
    # load_corpus=False: the web app is upload-only, so it does not read docs/ or
    # chroma_db/ at all. Startup no longer parses every corpus PDF for BM25, which
    # is most of the old ~1 min. The corpus path still exists for eval/evaluate.py.
    _state["assistant"] = Assistant(load_corpus=False)
    print("Assistant ready — API is live.")
    yield
    _state.clear()
    _sessions.clear()


app = FastAPI(title="Healthcare Knowledge Navigator API", version="1.1", lifespan=lifespan)


def _sweep_expired() -> None:
    """Drop sessions untouched for longer than the TTL. Called on every request,
    which is enough for a single-process app and needs no background task."""
    cutoff = time.monotonic() - SESSION_TTL_SECONDS
    for sid in [s for s, v in _sessions.items() if v["last_used"] < cutoff]:
        del _sessions[sid]


def _touch(session_id: str) -> dict | None:
    """Fetch a session and mark it as recently used, so the TTL is idle-based."""
    session = _sessions.get(session_id)
    if session:
        session["last_used"] = time.monotonic()
    return session


class Turn(BaseModel):
    role: str       # "user" or "assistant"
    content: str


class QueryRequest(BaseModel):
    question: str
    history: list[Turn] = []        # recent turns, so follow-ups can be resolved
    session_id: str | None = None   # which upload session to answer from
    document: str | None = None     # a single filename, or None for all of them


@app.get("/health")
def health():
    _sweep_expired()
    return {"status": "ok", "assistant_loaded": "assistant" in _state,
            "active_sessions": len(_sessions)}


@app.post("/upload")
def upload(files: list[UploadFile] = File(...)):
    """Ingest one or more uploaded PDFs into an in-memory, session-only store and
    return a session_id plus per-document metadata (chunk counts, publication year
    and how it was determined, staleness)."""
    _sweep_expired()
    payload = [(f.filename, f.file.read()) for f in files]
    built = _state["assistant"].build_session_retriever(payload)
    session_id = uuid.uuid4().hex
    _sessions[session_id] = {"retrievers": built["retrievers"],
                             "documents": built["documents"],
                             "last_used": time.monotonic()}
    return {"session_id": session_id, "documents": built["documents"],
            "n_docs": len(built["documents"]), "n_chunks": built["n_chunks"]}


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Purge an upload session immediately, rather than waiting out the TTL."""
    existed = _sessions.pop(session_id, None) is not None
    return {"cleared": existed}


@app.post("/query")
def query(req: QueryRequest):
    """Run one question through the guarded RAG pipeline and return structured JSON
    (answer, confidence, citations, staleness warnings, conflict flag, disclaimer)."""
    _sweep_expired()
    question = req.question.strip()
    if not question:
        return empty_result("Please enter a question.")

    session = _touch(req.session_id) if req.session_id else None
    # Route to one document if the client named one, else across all uploads.
    retriever = None
    if session:
        retriever = session["retrievers"].get(req.document or ALL_DOCUMENTS)

    history = [{"role": t.role, "content": t.content} for t in req.history]
    return _state["assistant"].answer_structured(question, history=history,
                                                 retriever=retriever)

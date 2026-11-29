"""
Healthcare Knowledge Navigator — Phase 6 (frontend)
A thin Streamlit client. It does NOT talk to the models directly — it POSTs the
user's question to the FastAPI backend (api.py) and renders the JSON it returns.

Run BOTH (in two terminals):
    1) uvicorn api:app --port 8000          # backend
    2) streamlit run app.py                 # this UI
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("HEALTHRAG_API_URL", "http://127.0.0.1:8000")
DISCLAIMER_BANNER = (
    "⚕️ **Educational use only. Not medical advice.** This tool retrieves from "
    "indexed clinical guidelines; it does not diagnose, prescribe, or handle "
    "emergencies. Always consult a qualified healthcare professional."
)
BADGE = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}
# Shown in the scope selector; maps to the backend's ALL_DOCUMENTS sentinel by
# being translated to None, which the API reads as "search everything".
ALL_DOCUMENTS_LABEL = "All uploaded documents"

st.set_page_config(page_title="Healthcare Knowledge Navigator", page_icon="⚕️")




def recent_history(messages: list, max_msgs: int = 4) -> list:
    """Build a compact {role, content} history from the last few turns, so the
    backend can resolve a follow-up like 'explain this' into a standalone question."""
    hist = []
    for m in messages[-max_msgs:]:
        if m["role"] == "user":
            hist.append({"role": "user", "content": m["content"]})
        else:
            answer = (m.get("data") or {}).get("answer")
            if answer:
                hist.append({"role": "assistant", "content": answer})
    return hist


def call_api(question: str, history: list | None = None, session_id: str | None = None,
             document: str | None = None) -> dict | None:
    """POST the question (+ recent history, + the upload session and optionally a
    single document to scope to) to the backend; return JSON or None if unreachable."""
    try:
        resp = requests.post(f"{API_URL}/query",
                             json={"question": question, "history": history or [],
                                   "session_id": session_id, "document": document},
                             timeout=300)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.HTTPError as exc:
        # The backend answered, but with an error. Saying "couldn't reach the
        # backend" here sent debugging after the network instead of the bug.
        return {"error": f"The server hit an error while answering "
                         f"(HTTP {exc.response.status_code}). Please try again or "
                         f"rephrase the question."}
    except requests.exceptions.RequestException:
        return None


def _delete_session() -> None:
    """Ask the backend to delete this visitor's uploaded documents, if any."""
    if st.session_state.get("session_id"):
        try:
            requests.delete(f"{API_URL}/session/{st.session_state.session_id}", timeout=30)
        except requests.exceptions.RequestException:
            pass        # the TTL will collect it anyway


def render_answer(data: dict | None) -> None:
    if data is None:
        st.error(f"Couldn't reach the backend at {API_URL}. "
                 "Is it running?  `uvicorn api:app --port 8000`")
        return

    if data.get("error"):
        st.error(data["error"])
        return

    if data.get("blocked"):
        st.error(data["answer"])          # refusal (emergency / diagnosis / prescribing)
        return

    if data.get("resolved_question"):
        st.caption(f"_Interpreted your follow-up as: “{data['resolved_question']}”_")

    level = data.get("confidence_level")
    if level:
        st.markdown(f"**Confidence:** {BADGE.get(level, '')} {level} "
                    f"&nbsp;·&nbsp; relevance {data['confidence_score']:.2f}")

    # A LOW score means the retrieved passages barely matched the question, but the
    # model still writes in the same assertive voice it uses when they matched well.
    # The badge and the prose then disagree, and readers follow the prose — so say
    # it in words, above the answer, where it cannot be missed.
    if level == "LOW":
        st.warning("Low retrieval confidence. The indexed documents may not really "
                   "cover this question, and the answer below can look more certain "
                   "than the evidence supports. Check the sources before relying on it.")

    st.markdown(data["answer"])

    if data.get("truncated"):
        st.warning("⚠️ This answer may be incomplete. It reached the length limit. "
                   "Try a more specific question.")
    if data.get("conflict"):
        st.info(data["conflict"])
    for warning in data.get("temporal_warnings", []):
        st.warning(warning)

    citations = data.get("citations", [])
    if citations:
        st.markdown("**Sources**")
        for c in citations:
            stale = " ⚠️ >5yr" if not c["is_current"] else ""
            date = f" · {c['date']}" if c["date"] else ""
            with st.expander(f"[{c['index']}] {c['title']}   p.{c['page']}{date}{stale}"):
                st.caption(f"…{c['snippet']}…")
                if c.get("source_url"):
                    st.markdown(f"[Open source]({c['source_url']})")

    if data.get("disclaimer"):
        st.caption(data["disclaimer"])


# ── Page ──────────────────────────────────────────────────────────────────────
st.title("⚕️ Healthcare Knowledge Navigator")
st.warning(DISCLAIMER_BANNER)   # re-rendered every run -> a persistent banner

with st.sidebar:
    st.subheader("Your documents")
    uploads = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
    if uploads:
        names = sorted(f.name for f in uploads)
        # Re-index only when the set of files changes (added/removed).
        if st.session_state.get("uploaded_names") != names:
            with st.spinner(f"Indexing {len(uploads)} document(s)…"):
                _delete_session()   # the new upload replaces the old session
                try:
                    files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploads]
                    resp = requests.post(f"{API_URL}/upload", files=files, timeout=600)
                    resp.raise_for_status()
                    info = resp.json()
                    st.session_state.session_id = info["session_id"]
                    st.session_state.uploaded_names = names
                    st.session_state.documents = info["documents"]
                    st.success(f"Indexed {info['n_docs']} doc(s) · {info['n_chunks']} chunks")
                except requests.exceptions.RequestException as exc:
                    st.error(f"Upload failed: {exc}")

    documents = st.session_state.get("documents") or []
    if documents:
        # Scope selector. Uploads all share one index, so without this a question
        # about one PDF returns whatever scored highest across every PDF loaded.
        st.session_state.document = st.selectbox(
            "Search in:", [ALL_DOCUMENTS_LABEL] + [d["filename"] for d in documents])

        # Publication year drives the >5yr staleness warning, and it is inferred
        # rather than known — show where it came from so a guess reads as a guess.
        with st.expander("Document details"):
            for d in documents:
                stale = " ⚠️ over 5 years old" if not d["is_current"] else ""
                year = d["publication_date"]
                shown = "year not found" if year == "unknown" else f"{year} ({d['date_source']})"
                st.caption(f"**{d['filename']}** · {d['n_chunks']} chunks · {shown}{stale}")

        if st.button("Clear documents"):
            _delete_session()
            for key in ("session_id", "uploaded_names", "documents", "document", "messages"):
                st.session_state.pop(key, None)
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Replay conversation history.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["data"])

# Handle new input. The app answers only from uploaded documents, so the input is
# disabled until at least one exists — asking with nothing indexed could only ever
# produce an ungrounded answer, which is the one thing this system must not do.
ready = bool(st.session_state.get("session_id"))
# No banner when empty — the disabled input's placeholder already says what to do.
placeholder = "Ask a question about your documents…" if ready else "Upload a document first…"
if prompt := st.chat_input(placeholder, disabled=not ready):
    history = recent_history(st.session_state.messages)   # before appending current turn
    # None means "search every uploaded document"; a filename scopes to just that one.
    chosen = st.session_state.get("document")
    document = None if chosen in (None, ALL_DOCUMENTS_LABEL) else chosen
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching and generating a grounded answer…"):
            data = call_api(prompt, history, st.session_state.get("session_id"), document)
        render_answer(data)
    st.session_state.messages.append({"role": "assistant", "data": data})

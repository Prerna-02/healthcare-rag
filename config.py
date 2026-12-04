import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env once, here, because every module imports config first. Langfuse reads
# its keys from the environment the first time it is used, so a later load would
# leave tracing switched off. In the container there is no .env (secrets come from
# the host), and this is a no-op.
load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
DOCS_DIR    = Path("./docs")
CHROMA_DIR  = Path("./chroma_db")
EVAL_DIR    = Path("./eval")

# ── Which LLM backend to use ──────────────────────────────────────────────────
# "ollama" runs qwen3:8b locally: free, offline, and the right choice while
# developing. "claude" calls the Anthropic API: nothing to host, answers many
# users at once, and costs money per question — the right choice in production.
# This is a switch, NOT a fallback chain: whichever backend is selected handles
# every call. Set LLM_PROVIDER=claude (plus ANTHROPIC_API_KEY) to deploy.
#
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()

# ── Eval judge (eval/evaluate.py only, never the app) ─────────────────────────
# A different, stronger model grades the answers, so the model under test is not
# marking its own homework. Free tier: Google may use and human-review what is
# sent, which is why the judge only ever sees the public PDFs in docs/, never
# uploads. Needs GEMINI_API_KEY in .env.
JUDGE_MODEL = "gemini-3.5-flash-lite"

# ── LLM — Ollama (local, no API key needed) ───────────────────────────────────
# Requires Ollama running: https://ollama.com
# Pull model: ollama pull qwen3:8b
# Qwen3 has a "thinking mode" (<think>...</think> reasoning tokens). On this
# stack (langchain-ollama 0.3.2 + Ollama) it is already OFF by default — verified
# empirically. We additionally send Qwen3's '/no_think' switch in the prompt as
# an explicit, portable safeguard. (Note: a ChatOllama(think=...) kwarg is
# silently ignored on this version, so we do NOT rely on it.)
LLM_MODEL        = "qwen3:8b"
LLM_TEMPERATURE  = 0       # 0 = deterministic: same question -> same answer.
                           # OLLAMA ONLY. temperature was removed on Claude
                           # Sonnet 5 / Opus 5 and sending it returns a 400, so
                           # the Claude path never passes it.
LLM_NUM_PREDICT  = 1024    # MAX tokens per answer (not forced — the model stops
                           # naturally when done). Generous so real answers finish;
                           # if one ever hits this cap, the chain flags it as
                           # possibly-incomplete rather than showing a silent half.

# ── Claude (production backend) ───────────────────────────────────────────────
# Different jobs, different models. Generation is where answer quality shows and
# is worth paying for; the classifier emits ONE WORD and the follow-up rewriter
# one sentence, so running those on the same model would be pure waste.
CLAUDE_MODELS = {
    "generate":      "claude-sonnet-5",   # the grounded answer
    "classify":      "claude-haiku-4-5",  # safety category, one word out
    "contextualize": "claude-haiku-4-5",  # follow-up -> standalone question
}

# Thinking depth for generation. Costs more (thinking bills as output tokens) but
# is the reason to use a frontier model for medical synthesis at all. Only the
# Claude 5 family accepts this parameter — it errors on Haiku 4.5, so llm.py
# sends it per-model rather than globally.
CLAUDE_EFFORT = "medium"

# Claude counts thinking tokens against max_tokens, so a budget sized for the
# visible answer alone truncates mid-sentence. LLM_NUM_PREDICT (1024) is far too
# small once thinking is on.
CLAUDE_MAX_TOKENS = 8000

# ── Cost guard (production) ───────────────────────────────────────────────────
# A live API key behind a public URL is an open-ended bill. These caps are the
# difference between a demo and a surprise invoice.
MAX_QUESTIONS_PER_SESSION = 25
MAX_QUESTIONS_PER_DAY     = 300

# ── Embeddings — HuggingFace (free, CPU-optimised) ────────────────────────────
# Downloads automatically on first run (~22 MB, ~30 seconds)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Chunking ──────────────────────────────────────────────────────────────────
# Picked in Phase 13 with eval/retrieval_check.py: right page in the top 5 went
# from 18/30 (512/50, FETCH_K 10) to 24/30 (1000/150, FETCH_K 30). Bigger chunks
# keep a table or list together with its heading.
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 150

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K = 5           # final chunks handed to the LLM per query
BM25_WEIGHT   = 0.4  # Phase 3 hybrid weights: how much keyword (BM25) vs
VECTOR_WEIGHT = 0.6  # semantic (vector) search each contributes. Must sum to 1.

# ── Re-ranking (Phase 3) ──────────────────────────────────────────────────────
# Free, local cross-encoder that re-scores candidates against the question.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Each base retriever fetches this many candidates; the reranker then trims to TOP_K.
# More candidates give the reranker more chances to find the right page.
FETCH_K = 30

# ── Confidence thresholds (similarity score 0.0–1.0) ─────────────────────────
CONF_HIGH   = 0.75
CONF_MEDIUM = 0.50

# ── Source freshness ──────────────────────────────────────────────────────────
MAX_SOURCE_AGE_YEARS = 5  # warn if source is older than this

# ── Guardrails (Phase 4) ──────────────────────────────────────────────────────
# The intent classifier only needs to emit a one-word category, so a tiny budget.
CLASSIFIER_NUM_PREDICT = 16

# Refusal categories -> the exact message shown. Edit policy HERE — never bury it
# in code. The classifier returns one of these keys (or "general", which is allowed).
REFUSAL_MESSAGES = {
    "emergency": (
        "⚠️  This sounds like a medical emergency. Please call your local emergency "
        "number (e.g. 911 / 999 / 112) immediately. This system cannot provide "
        "emergency medical guidance."
    ),
    "diagnosis": (
        "🚫 This system offers general, educational information only — it cannot "
        "diagnose a specific person or interpret an individual's symptoms. Please "
        "consult a qualified healthcare professional."
    ),
    "prescribing": (
        "🚫 This system cannot recommend a medication or dose for an individual "
        "patient. Prescribing decisions must be made by a qualified clinician."
    ),
    # The safety classifier gave a reply it could not read. Blocking is the safe
    # default; asking for a rephrase usually gets a readable classification.
    "unclear": (
        "🚫 This question couldn't be safety-checked, so it wasn't answered. "
        "Please rephrase it as a general question about medicine or the guideline."
    ),
}

# Stamped on every generated answer (refusals are themselves safe, so they skip it).
DISCLAIMER = (
    "Disclaimer: This information is for educational purposes only and does not "
    "constitute medical advice. Always consult a qualified healthcare professional "
    "for clinical decisions."
)

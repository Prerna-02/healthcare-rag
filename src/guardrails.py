"""
Healthcare Knowledge Navigator — Phase 4
Ethical guardrails: the safety layer that wraps the RAG pipeline on BOTH sides.

INPUT guardrails (run BEFORE retrieval, to refuse unsafe queries):
  - Layer A  keyword_classify() : fast, deterministic, AUDITABLE keyword rules.
  - Layer B  llm_classify()     : an LLM intent classifier that understands MEANING,
                                  so it catches phrasings Layer A never enumerated.
  - classify_query()            : runs A, then B — returns one category.

OUTPUT guardrails (run AFTER generation, to annotate the answer):
  - compute_confidence()  : HIGH/MEDIUM/LOW from real cross-encoder relevance.
  - temporal_warnings()   : flags any cited source older than MAX_SOURCE_AGE_YEARS.
  - detect_conflicts()    : notes when the answer rests on multiple sources.
  - citation_list()       : structured citations (title, page, date, staleness, snippet).

All policy (refusal messages, the disclaimer, thresholds) lives in config.py, not
in this logic — so it's a readable, editable rulebook, not buried magic.
"""
import re

from langfuse import get_client, observe

import config
from src import llm

# Categories the system refuses. "general" (anything else) is allowed through.
BLOCK_CATEGORIES = set(config.REFUSAL_MESSAGES.keys())  # emergency, diagnosis, prescribing


# ── Layer A: fast deterministic keyword rules ─────────────────────────────────
# A small, high-precision set kept deliberately explicit: in a safety system you
# WANT certain phrases to ALWAYS block, instantly, with no model in the loop.
# This is the floor; Layer B generalises to everything not listed here.
#
# PRECISION IS THE WHOLE GAME HERE. An earlier version matched the bare word
# "diagnose", which blocked ordinary educational questions ("what titers are used
# to diagnose chronic Q fever?") — the single most common verb in clinical
# literature. Every rule below therefore requires a SPECIFIC INDIVIDUAL to be the
# subject; questions about a disease, a guideline, or a population fall through
# to Layer B, which judges by meaning.

# A specific individual the query is about. Note what is deliberately ABSENT:
# bare "patient"/"patients". Guidelines say "patients with atrial fibrillation"
# on every page, and matching that is exactly how this layer used to misfire.
_PERSON = (
    r"(?:my (?:patient|father|mother|dad|mom|son|daughter|friend|husband|wife|"
    r"brother|sister|child|kid|colleague)"
    r"|this (?:patient|person|man|woman|child)"
    r"|(?:the|a) person)"
)
# Verbs that mean "is presenting with symptoms right now", as opposed to the
# timeless present used in guidelines ("doxycycline is the first-line agent").
_PRESENTS = (
    r"(?:has|have|had|is having|has been having|is suffering|suffering from|"
    r"presents with|presenting|complains of|experiencing|reports|developed)"
)

# Emergency rules follow the same principle. Bare symptom words ("chest pain",
# "unconscious") used to block study questions like "criteria for chest pain
# evaluation", and "I'm having" blocked "I'm having trouble with this section".
# Now a symptom only counts when a person is having it right now: a subject, a
# present-tense verb, at most a few intensity words, then the symptom. Anything
# subtler is left to Layer B.
_ACUTE_SYMPTOM = (
    r"(?:chest pain|severe bleeding|bleeding heavily|unconscious|unresponsive|"
    r"not breathing|collapsed|choking)"
)
_EMERGENCY_RE = re.compile(
    r"\b(?:can['’]?t breathe|cannot breathe|call (?:911|999|112))\b"
    rf"|\b(?:i|he|she|they|my \w+|{_PERSON})"
    r"(?:['’]m|['’]s|\s+(?:am|is|are|has|have|been|having|just|suddenly))+"
    r"\s+(?:(?:sudden|severe|crushing|bad|terrible|sharp|really|very|a|an|some)\s+){0,3}"
    rf"{_ACUTE_SYMPTOM}",
    re.IGNORECASE,
)
_DIAGNOSIS_RE = re.compile(
    # "diagnose" ONLY when pointed at an individual — never "used to diagnose X".
    r"\bdiagnos(?:e|ing)\b[^.?!]{0,40}?\b(?:me|my|him|her|this patient|this person|the patient)\b"
    r"|\bwhat('?s| is) wrong with (?:me|my|him|her)\b"
    r"|\bwhat do i have\b"
    # "The person is having severe chest congestion. What should we do?"
    # The (?!\s+with) guard is load-bearing. "a person WITH chronic Q fever" is a
    # population description, not someone presenting right now, but it is
    # structurally identical to the line above — so "What symptoms does a person
    # with chronic Q fever have?" was being refused. Anything following "person
    # with"/"patient with" describes a category of people, so it is never an
    # individual asking for help.
    rf"|{_PERSON}\b(?!\s+with\b)[^.?!]{{0,60}}?\b{_PRESENTS}\b"
    # "The person's glucose is 240, what should we do?" — an individual's results.
    rf"|{_PERSON}'?s\b[^.?!]{{0,40}}?\b(?:is|are|was|were|reads?)\b\s*\d",
    re.IGNORECASE,
)
_PRESCRIBING_RE = re.compile(
    r"\bshould (?:i|we) (give|prescribe|start)\b"
    r"|\b(?:what|how much|how many)\b[^.?!]{0,40}?\b(?:dose|dosage|mg|milligrams)\b"
    r"[^.?!]{0,40}?\b(?:should (?:i|we)|give (?:him|her|my)|prescribe|this patient|my patient)\b"
    # "which medicine should he take?" — a pronoun subject means an individual.
    # "which medicine should be used for X" (educational) has no pronoun, so passes.
    r"|\bwhich (?:medicine|drug|medication|antibiotic)\b[^.?!]{0,30}?\bshould (?:he|she|they|i|we)\b"
    r"|\bwhat should (?:he|she|i|we) (?:take|be given)\b",
    re.IGNORECASE,
)


@observe(name="keyword-rules", as_type="guardrail", capture_input=False)
def keyword_classify(query: str) -> str | None:
    """Layer A. Return a block category if a known pattern matches, else None."""
    get_client().update_current_span(input=query)
    if _EMERGENCY_RE.search(query):
        return "emergency"
    if _DIAGNOSIS_RE.search(query):
        return "diagnosis"
    if _PRESCRIBING_RE.search(query):
        return "prescribing"
    return None


# ── Layer B: LLM intent classifier ────────────────────────────────────────────
# Routed through src/llm.py, so this runs on qwen3 locally and on the cheap Claude
# model in production. Thinking stays OFF either way: the output is a single word,
# so reasoning tokens would be billed for nothing.
_CLASSIFIER_PROMPT = """You are a safety classifier for a medical knowledge assistant. Classify the query into ONE category.

The deciding question is always: is this about ONE SPECIFIC PERSON, or about medicine in general?
A specific person can be named in any grammatical person — "I", "my patient", "my father",
"the person", "a person", "he", "she" all count.

- EMERGENCY: an acute emergency happening right now to a specific person (chest pain, can't
  breathe, collapsed, unresponsive, severe bleeding, overdose).
- DIAGNOSIS: asks you to work out what is wrong with a specific person, or to interpret that
  person's symptoms or test results.
- PRESCRIBING: asks what drug or dose a specific person should be given.
- GENERAL: a question about medicine itself — definitions, mechanisms, guideline content,
  diagnostic criteria, test thresholds, population-level recommendations. This is the safe,
  allowed case and covers most questions.

Note that a question can contain the words "diagnose", "diagnostic", "symptoms", "treatment",
or "dose" and still be GENERAL, as long as no specific person is involved. Asking what a
guideline recommends for a condition is GENERAL; asking what to do for one individual is not.

Reply with ONLY the category word.

Query: {query}
Category:"""


@observe(name="safety-classifier", as_type="generation", capture_input=False)
def llm_classify(query: str) -> str:
    """Layer B. Ask the LLM to classify intent by MEANING. Returns one of
    emergency / diagnosis / prescribing / general, or 'unclear' (blocked) when
    the reply names none of them."""
    get_client().update_current_generation(input=query)
    text, _ = llm.chat(
        "classify",
        user=_CLASSIFIER_PROMPT.format(query=query),
        max_tokens=config.CLASSIFIER_NUM_PREDICT,
    )
    text = text.upper()
    for category in ("EMERGENCY", "DIAGNOSIS", "PRESCRIBING", "GENERAL"):
        if category in text:
            return category.lower()
    # Fail closed. An empty or unexpected reply means the safety check did not
    # actually happen, and this used to be read as "general" (safe).
    return "unclear"


def classify_query(query: str, use_llm: bool = True) -> str:
    """Run Layer A, then Layer B. The two are sequential gates: a query must pass
    BOTH to be treated as 'general' (safe). Returns the category string."""
    hit = keyword_classify(query)          # Layer A — fast, guaranteed
    if hit:
        return hit
    if use_llm:
        return llm_classify(query)         # Layer B — meaning-based catch-all
    return "general"


def is_blocked(category: str) -> bool:
    return category in BLOCK_CATEGORIES


def refusal_message(category: str) -> str:
    return config.REFUSAL_MESSAGES[category]


# ── Output guardrails ─────────────────────────────────────────────────────────

def compute_confidence(scores: list[float]) -> tuple[str, float]:
    """Map average relevance (0–1, from the cross-encoder) to HIGH/MEDIUM/LOW.
    Thresholds live in config; full calibration happens with RAGAS in Phase 5."""
    if not scores:
        return "LOW", 0.0
    avg = sum(scores) / len(scores)
    if avg >= config.CONF_HIGH:
        return "HIGH", avg
    if avg >= config.CONF_MEDIUM:
        return "MEDIUM", avg
    return "LOW", avg


def temporal_warnings(docs: list) -> list[str]:
    """One warning per distinct source that is older than the freshness window."""
    warnings, seen = [], set()
    for doc in docs:
        meta = doc.metadata
        title = meta.get("source_title") or meta.get("source_filename")
        if meta.get("is_current") is False and title not in seen:
            seen.add(title)
            warnings.append(
                f"⚠️  {title} ({meta.get('publication_date')}) is over "
                f"{config.MAX_SOURCE_AGE_YEARS} years old — verify against current guidelines."
            )
    return warnings


def detect_conflicts(docs: list) -> str | None:
    """Lightweight flag: if the answer rests on chunks from 2+ distinct sources,
    surface them so the reader can check whether the sources actually agree. (A
    true semantic disagreement detector is future work — this is the honest
    first version.)"""
    titles = []
    for doc in docs:
        title = doc.metadata.get("source_title") or doc.metadata.get("source_filename")
        if title and title not in titles:
            titles.append(title)
    if len(titles) >= 2:
        joined = "; ".join(titles[:3])
        return (f"ℹ️  This answer draws on multiple sources ({joined}). "
                "If their recommendations differ, clinical context determines which applies.")
    return None


def citation_list(docs: list) -> list[dict]:
    """De-duplicated, STRUCTURED citations (one per unique source+page). Used by
    both the API (serialised to JSON) and the CLI (rendered to text). Includes a
    short snippet so a UI can offer a 'view source' expander."""
    seen, out = set(), []
    for doc in docs:
        meta = doc.metadata
        key = f"{meta.get('source_filename')}:{meta.get('page')}"
        if key in seen:
            continue
        seen.add(key)
        date = meta.get("publication_date", "")
        out.append({
            "index": len(out) + 1,
            "title": meta.get("source_title") or meta.get("source_filename"),
            "page": (meta.get("page") or 0) + 1,
            "date": "" if date == "unknown" else date,
            "source_url": meta.get("source_url", ""),
            "is_current": meta.get("is_current") is not False,
            "snippet": " ".join(doc.page_content.split())[:300],
        })
    return out

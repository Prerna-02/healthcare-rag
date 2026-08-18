"""
Healthcare Knowledge Navigator — Phase 9
One chat() call, two backends.

WHY THIS EXISTS
    Local qwen3:8b is free and offline, which is right while developing but wrong
    for deployment: it needs ~8 GB of RAM resident, answers in 20-40s on CPU, and
    Ollama serves roughly one request at a time. The Claude API removes the model
    from the deployment entirely — the app then needs only the embedder and
    cross-encoder (~500 MB), which fits on free hosting.

    This is a SWITCH, not a fallback chain. Running local-primary with Claude as
    backup would still require the big server, so it would cost more and save
    nothing. Exactly one backend is active, chosen by LLM_PROVIDER.

THE THREE JOBS
    "generate"      the grounded answer          (quality matters, pay for it)
    "classify"      one-word safety category     (tiny, use the cheap model)
    "contextualize" follow-up -> standalone      (one sentence, cheap model)

CLAUDE GOTCHAS HANDLED HERE (each one is a 400, or a silent truncation)
    - temperature/top_p/top_k were REMOVED on the Claude 5 family. Never sent.
    - thinking tokens count against max_tokens, so the budget must cover both.
    - output_config.effort is Claude-5-family only; it ERRORS on Haiku 4.5.
    - stop_reason "refusal" returns HTTP 200 with empty content, so reading
      content[0] blindly raises IndexError instead of surfacing the refusal.
"""
import os

import ollama

import config

# Models that accept output_config.effort and adaptive thinking. Haiku 4.5 is an
# older generation and rejects both, so parameters are chosen per model, not
# globally — sending effort to Haiku is a 400.
_CLAUDE_5_FAMILY = {
    "claude-sonnet-5", "claude-opus-5", "claude-opus-4-8", "claude-fable-5",
}

_client = None

# Token usage from the most recent Claude call. Module-level rather than part of
# the return value, so the three call sites keep their simple (text, truncated)
# signature — cost reporting is observability, not something callers act on.
LAST_USAGE: dict = {}


def cost_usd(model: str, usage: dict) -> float:
    """Dollar cost of one call. Returns 0.0 for models with no price on file
    rather than guessing, so an unpriced model shows as free instead of wrong."""
    rates = config.CLAUDE_PRICING.get(model)
    if not rates or not usage:
        return 0.0
    price_in, price_out = rates
    return (usage.get("input_tokens", 0) * price_in
            + usage.get("output_tokens", 0) * price_out) / 1_000_000


def _anthropic():
    """Lazily build the Anthropic client so importing this module never requires
    an API key — the Ollama path and the test suite must work without one."""
    global _client
    if _client is None:
        import anthropic
        try:                                   # optional: local .env for dev
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        # .strip() is load-bearing. A secret pasted into a hosting provider's UI
        # very easily carries a trailing newline, and the SDK puts the key
        # straight into the x-api-key header. HTTP headers cannot contain
        # newlines, so httpx raises LocalProtocolError and the SDK reports it as
        # a generic "Connection error" — which points at the network rather than
        # at the key. python-dotenv strips values, so this only ever shows up in
        # production, never locally.
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "LLM_PROVIDER=claude but ANTHROPIC_API_KEY is not set. Put it in "
                ".env locally, or in the host's secrets in production.")
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def _ollama_chat(model: str, system: str | None, user: str,
                 max_tokens: int, temperature: float) -> tuple[str, bool]:
    """think=False keeps Qwen3 from spending its whole budget on hidden reasoning
    and returning nothing (verified during Phase 4)."""
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
    resp = ollama.chat(
        model=model, messages=messages, think=False,
        options={"temperature": temperature, "num_predict": max_tokens},
    )
    return resp.message.content.strip(), resp.done_reason == "length"


def _claude_chat(model: str, system: str | None, user: str,
                 max_tokens: int, thinking: bool, effort: str | None) -> tuple[str, bool]:
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
    }
    if system:
        kwargs["system"] = system
    if model in _CLAUDE_5_FAMILY:
        if effort:
            kwargs["output_config"] = {"effort": effort}
        if not thinking:
            # Nothing to reason about when the answer is one word — thinking here
            # would just bill output tokens for a classification.
            kwargs["thinking"] = {"type": "disabled"}
    # Haiku 4.5 gets neither parameter: it has no adaptive thinking, and omitting
    # `thinking` already means no thinking.

    resp = _anthropic().messages.create(**kwargs)

    # A safety classifier can decline with HTTP 200 and an EMPTY content list.
    # Check stop_reason before touching content, or this raises IndexError and
    # hides the real reason.
    if resp.stop_reason == "refusal":
        detail = getattr(resp, "stop_details", None)
        raise RuntimeError(
            f"Claude declined this request (category="
            f"{getattr(detail, 'category', 'unknown')}).")

    LAST_USAGE.clear()
    LAST_USAGE.update(
        model=model,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        # Thinking tokens are billed as output, so a large output_tokens on a
        # short visible answer is reasoning spend, not a verbose reply.
        cache_read=getattr(resp.usage, "cache_read_input_tokens", 0) or 0,
    )
    LAST_USAGE["cost_usd"] = cost_usd(model, LAST_USAGE)

    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return text, resp.stop_reason == "max_tokens"


def chat(job: str, user: str, system: str | None = None,
         max_tokens: int | None = None, thinking: bool = False) -> tuple[str, bool]:
    """Run one prompt through whichever backend is configured.

    `job` is one of generate / classify / contextualize and selects the model.
    Returns (text, truncated); `truncated` means generation stopped because it hit
    the token cap rather than finishing, so a cut-off answer is never presented as
    complete."""
    if config.LLM_PROVIDER == "claude":
        model = config.CLAUDE_MODELS[job]
        return _claude_chat(
            model, system, user,
            max_tokens or config.CLAUDE_MAX_TOKENS,
            thinking=thinking,
            effort=config.CLAUDE_EFFORT if job == "generate" else None,
        )
    return _ollama_chat(
        config.LLM_MODEL, system, user,
        max_tokens or config.LLM_NUM_PREDICT,
        config.LLM_TEMPERATURE,
    )


def describe() -> str:
    """One line naming the active backend, for startup logs."""
    if config.LLM_PROVIDER == "claude":
        models = ", ".join(f"{j}={m}" for j, m in config.CLAUDE_MODELS.items())
        return f"Claude API ({models}, effort={config.CLAUDE_EFFORT})"
    return f"Ollama local ({config.LLM_MODEL})"

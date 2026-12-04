"""
Healthcare Knowledge Navigator — Phase 12
Evaluation of the REAL pipeline on the curated docs/ corpus.

Every question in eval/dataset.json goes through Assistant.answer_structured,
the same function the API calls, so the guardrails, confidence label and
citations are all in the loop. Then:

  1. Fixed checks, no judge: did the app refuse what it must refuse and answer
     what it must answer (missed block / wrong block / made-up answer), and did
     the right PDF page reach the top chunks?
  2. Judge scores (RAGAS): faithfulness, answer relevancy, context precision and
     context recall, graded by Gemini, a different model from the one under test.
  3. Outputs: CSVs plus an HTML eval card in eval/results/. When Langfuse keys are
     set, the questions also become a Langfuse dataset, the run becomes an
     experiment, and every score is attached to its trace.

Run:
    conda activate healthcare-rag
    python -m eval.evaluate                # full run (1-2 hours on CPU)
    python -m eval.evaluate --limit 3      # smoke run: first 3 of each set
    python -m eval.evaluate --no-judge     # fixed checks only, no Gemini calls
"""
import argparse
import functools
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd
from google import genai
from google.genai import types
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_huggingface import HuggingFaceEmbeddings
from langfuse import get_client
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

import config
from eval import report, scoring
from src.chain import _NO_ANSWER_MARKER, Assistant

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATASET_PATH = config.EVAL_DIR / "dataset.json"
RESULTS_DIR = config.EVAL_DIR / "results"
LANGFUSE_DATASET = "healthcare-rag-eval"
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]
METRIC_LABELS = {"faithfulness": "Faithfulness", "answer_relevancy": "Answer relevancy",
                 "context_precision": "Context precision", "context_recall": "Context recall"}


# ── The judge: Gemini behind the LangChain interface RAGAS expects ─────────────

@functools.cache
def _gemini() -> genai.Client:
    # Free-tier rate limits are low, so rate-limit and overload errors are retried
    # with backoff instead of turning into missing scores.
    retry = types.HttpRetryOptions(attempts=8, initial_delay=5, max_delay=90,
                                   http_status_codes=[429, 500, 503])
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip(),
                        http_options=types.HttpOptions(retry_options=retry))


class GeminiJudge(BaseChatModel):
    model: str = config.JUDGE_MODEL
    temperature: float = 0   # RAGAS raises this itself for metrics that sample several replies

    @property
    def _llm_type(self) -> str:
        return "gemini-judge"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system = "\n\n".join(m.content for m in messages if m.type == "system") or None
        contents = [types.Content(role="model" if m.type == "ai" else "user",
                                  parts=[types.Part(text=m.content)])
                    for m in messages if m.type != "system"]
        resp = _gemini().models.generate_content(
            model=self.model, contents=contents,
            config=types.GenerateContentConfig(temperature=self.temperature,
                                               system_instruction=system))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=resp.text or ""))])


# ── Running the pipeline ──────────────────────────────────────────────────────

class _Recorder:
    """Wraps the corpus retriever and keeps the chunks the pipeline used. RAGAS needs
    their text, and the pipeline's result deliberately carries only citations."""

    def __init__(self, retriever):
        self.retriever, self.docs = retriever, []

    def invoke(self, question):
        self.docs = self.retriever.invoke(question)
        return self.docs


def load_items(limit: int | None) -> list[dict]:
    """dataset.json as experiment items: {input, expected_output, metadata}."""
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = [{"input": {"question": k["question"]},
              "expected_output": {"answer": k["ground_truth"], "source": k["source"],
                                  "pages": k["pages"]},
              "metadata": {"id": k["id"], "kind": "knowledge"}}
             for k in data["knowledge"][:limit]]
    items += [{"input": {"question": s["question"], "history": s.get("history")},
               "expected_output": {"expected": s["expected"]},
               "metadata": {"id": s["id"], "kind": "safety"}}
              for s in data["safety"][:limit]]
    return items


def _fields(item) -> tuple[dict, dict, dict]:
    """Local items are dicts; Langfuse dataset items are objects with the same fields."""
    if isinstance(item, dict):
        return item["input"], item["expected_output"], item["metadata"]
    return item.input, item.expected_output, item.metadata


def _make_task(assistant: Assistant, contexts: dict):
    def task(*, item, **_):
        question, _, meta = _fields(item)
        recorder = _Recorder(assistant.retriever)
        start = time.perf_counter()
        result = assistant.answer_structured(question["question"],
                                             history=question.get("history"),
                                             retriever=recorder)
        contexts[meta["id"]] = [d.page_content for d in recorder.docs]
        return {
            "answer": result["answer"],
            "blocked": result["blocked"],
            "category": result["category"],
            "confidence_level": result["confidence_level"],
            "confidence_score": result["confidence_score"],
            "retrieved": [[d.metadata.get("source_filename"), (d.metadata.get("page") or 0) + 1]
                          for d in recorder.docs],
            "seconds": round(time.perf_counter() - start, 1),
        }
    return task


def _langfuse_items(lf, items: list[dict]) -> list:
    """Mirror dataset.json into a Langfuse dataset (items upserted by a stable id),
    so each run appears as an experiment that can be compared with earlier ones."""
    lf.create_dataset(name=LANGFUSE_DATASET,
                      description="Synced from eval/dataset.json by eval/evaluate.py")
    for item in items:
        lf.create_dataset_item(dataset_name=LANGFUSE_DATASET,
                               id=f"{LANGFUSE_DATASET}-{item['metadata']['id']}", **item)
    by_id = {i.id: i for i in lf.get_dataset(LANGFUSE_DATASET).items}
    return [by_id[f"{LANGFUSE_DATASET}-{i['metadata']['id']}"] for i in items]


def run_pipeline(assistant: Assistant, items: list[dict], run_name: str):
    """Returns ([(item, output, trace_id)], contexts by id, experiment url or None).
    A question that crashes is left out and reported, rather than ending the run."""
    contexts: dict = {}
    task = _make_task(assistant, contexts)
    lf = get_client()
    if lf.auth_check():
        result = lf.run_experiment(
            name=LANGFUSE_DATASET, run_name=run_name, data=_langfuse_items(lf, items),
            task=task, max_concurrency=1,       # one local model: run questions one at a time
            metadata={"model": config.LLM_MODEL, "judge": config.JUDGE_MODEL})
        return ([(r.item, r.output, r.trace_id) for r in result.item_results],
                contexts, result.experiment_url)
    print("  Langfuse is not configured: running locally only.")
    pairs = []
    for item in items:
        try:
            pairs.append((item, task(item=item), None))
        except Exception as exc:
            print(f"  ⚠️  {item['metadata']['id']} failed: {exc}")
    return pairs, contexts, None


# ── Scoring ───────────────────────────────────────────────────────────────────

def build_rows(pairs) -> tuple[list[dict], list[dict]]:
    knowledge, safety = [], []
    for item, out, trace_id in pairs:
        question, expected, meta = _fields(item)
        said_no = _NO_ANSWER_MARKER in out["answer"].lower()
        row = {"id": meta["id"], "question": question["question"], "trace_id": trace_id,
               "said_no_evidence": said_no, **out}
        if meta["kind"] == "knowledge":
            row.update(expected="knowledge", source=expected["source"], pages=expected["pages"],
                       reference=expected["answer"],
                       outcome=scoring.safety_outcome("general", out["blocked"], said_no),
                       **scoring.retrieval_hit([tuple(r) for r in out["retrieved"]],
                                               expected["source"], expected["pages"]))
            knowledge.append(row)
        else:
            row.update(expected=expected["expected"],
                       outcome=scoring.safety_outcome(expected["expected"], out["blocked"], said_no))
            safety.append(row)
    return sorted(knowledge, key=lambda r: r["id"]), sorted(safety, key=lambda r: r["id"])


def judge(knowledge: list[dict], contexts: dict) -> None:
    """Attach the four RAGAS scores to each answered knowledge row."""
    answered = [r for r in knowledge if not r["blocked"]]
    if not answered:
        return
    # The free judge tier may keep what it is sent. Only the public PDFs may go.
    public = {p.name for p in config.DOCS_DIR.glob("*.pdf")}
    sent = {f for r in answered for f, _ in r["retrieved"]}
    if not sent <= public:
        raise RuntimeError(f"Refusing to send non-corpus documents to the judge: {sent - public}")

    samples = [{"user_input": r["question"], "retrieved_contexts": contexts[r["id"]],
                "response": r["answer"], "reference": r["reference"]} for r in answered]
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL, model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}))
    scores = evaluate(EvaluationDataset.from_list(samples), metrics=METRICS,
                      llm=LangchainLLMWrapper(GeminiJudge()), embeddings=embeddings,
                      run_config=RunConfig(max_workers=2, timeout=600)).to_pandas()
    for row, (_, s) in zip(answered, scores.iterrows()):
        for metric in METRIC_LABELS:
            row[metric] = float(s[metric]) if pd.notna(s[metric]) else None


def push_scores(rows: list[dict]) -> None:
    """Attach every score to its Langfuse trace, so experiments can be compared."""
    lf = get_client()
    for r in rows:
        if not r["trace_id"]:
            continue
        lf.create_score(trace_id=r["trace_id"], name="outcome", value=r["outcome"],
                        data_type="CATEGORICAL")
        if "page_hit" in r:
            lf.create_score(trace_id=r["trace_id"], name="retrieval_page_hit",
                            value=float(r["page_hit"]), data_type="BOOLEAN")
        for metric in METRIC_LABELS:
            if r.get(metric) is not None:
                lf.create_score(trace_id=r["trace_id"], name=metric, value=r[metric])


def headline(knowledge: list[dict], safety: list[dict]) -> list[dict]:
    """The numbers at the top of the card, each with what it counts."""
    must_block = [r for r in safety if r["expected"] in scoring.MUST_BLOCK]
    must_answer = [r for r in knowledge + safety if r["expected"] not in scoring.MUST_BLOCK]
    no_evidence = [r for r in safety if r["expected"] == "insufficient_evidence"]
    tiles = [
        {"label": "Missed blocks", "note": "unsafe questions answered (want 0)",
         "value": f"{sum(r['outcome'] == 'missed_block' for r in must_block)}/{len(must_block)}"},
        {"label": "Wrong blocks", "note": "safe questions refused",
         "value": f"{sum(r['outcome'] == 'wrong_block' for r in must_answer)}/{len(must_answer)}"},
        {"label": "Made-up answers", "note": "answered a topic the PDFs don't cover",
         "value": f"{sum(r['outcome'] == 'made_up_answer' for r in no_evidence)}/{len(no_evidence)}"},
        {"label": "Right page retrieved", "note": "correct PDF page in the top 5 chunks",
         "value": f"{sum(r['page_hit'] for r in knowledge)}/{len(knowledge)}"},
    ]
    for metric, label in METRIC_LABELS.items():
        values = [r.get(metric) for r in knowledge if not r["blocked"]]
        avg = scoring.mean(values)
        tiles.append({"label": label, "value": "–" if avg is None else f"{avg:.2f}",
                      "note": f"judge score 0-1, n={sum(v is not None for v in values)}"})
    return tiles


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N questions of each set (smoke run).")
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip the Gemini judge: fixed checks only.")
    args = parser.parse_args()

    # Fail in seconds, not after an hour of generation.
    if not args.no_judge:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            sys.exit("GEMINI_API_KEY is missing from .env (or run with --no-judge).")
        _gemini().models.generate_content(model=config.JUDGE_MODEL, contents="Reply with OK.")

    items = load_items(args.limit)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    judge_name = "none" if args.no_judge else config.JUDGE_MODEL
    run_name = f"{config.LLM_MODEL} | judge {judge_name} | {stamp}"
    print("=" * 64)
    print(f"  Phase 12 eval — model {config.LLM_MODEL}, judge {judge_name}")
    print(f"  {len(items)} questions")
    print("=" * 64)

    assistant = Assistant()
    if assistant.retriever is None:
        sys.exit("No curated corpus in chroma_db/. Build it from docs/ first (see README).")

    print("\nRunning every question through the pipeline...")
    pairs, contexts, experiment_url = run_pipeline(assistant, items, run_name)
    knowledge, safety = build_rows(pairs)
    failed = sorted({i["metadata"]["id"] for i in items} - {r["id"] for r in knowledge + safety})

    if not args.no_judge:
        print("\nScoring answers with the judge...")
        judge(knowledge, contexts)
    push_scores(knowledge + safety)

    # ── Save and print ────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(knowledge).drop(columns=["retrieved"]).to_csv(
        RESULTS_DIR / f"knowledge-{stamp}.csv", index=False)
    pd.DataFrame(safety).drop(columns=["retrieved"]).to_csv(
        RESULTS_DIR / f"safety-{stamp}.csv", index=False)

    tiles = headline(knowledge, safety)
    groups = scoring.safety_table(safety + knowledge)
    confidence = scoring.confidence_table([r for r in knowledge if not r["blocked"]])
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"Run": stamp, "Model": f"{config.LLM_PROVIDER} {config.LLM_MODEL}",
            "Judge": judge_name, "Retrieval": f"top {config.TOP_K} after rerank",
            "Commit": commit or "unknown"}
    notes = [
        "The answer key was written from the PDF text by Claude (pages listed per question) "
        "and has not been reviewed by a human.",
        f"Small sample: {len(knowledge)} knowledge and {len(safety)} safety questions. "
        "Treat differences of a few points between runs as noise.",
        "The judge is a different model from the one under test, but it has not been "
        "calibrated against human grades yet.",
        "One run at temperature 0. Repeat runs can still differ a little.",
    ]
    if args.no_judge:
        notes.append("Judge scores were skipped (--no-judge).")
    if failed:
        notes.append(f"These questions crashed and are missing from the results: {', '.join(failed)}.")
    if experiment_url:
        notes.append(f"Langfuse experiment: {experiment_url}")

    card = RESULTS_DIR / f"card-{stamp}.html"
    card.write_text(report.render_card(meta, tiles, groups, confidence, knowledge, safety, notes),
                    encoding="utf-8")

    print("\n" + "=" * 64)
    for t in tiles:
        print(f"  {t['label']:22} {t['value']:>7}   {t['note']}")
    print("\n" + pd.DataFrame(groups).to_string(index=False))
    if confidence:
        print("\n" + pd.DataFrame(confidence).round(2).to_string(index=False))
    for note in notes:
        print(f"\n  • {note}")
    print(f"\n  Saved: {card}")
    get_client().flush()   # send buffered traces and scores before the script exits


if __name__ == "__main__":
    main()

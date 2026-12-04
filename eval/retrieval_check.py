"""
Fast search-only check: no LLM, no judge, a few minutes on CPU.

Rebuilds the corpus index in memory with the current ingest code (optionally
with a different chunk size, overlap or rerank pool), runs every knowledge
question through search, and reports how often the right PDF page reached the
top chunks. Use it to try retrieval changes quickly; confirm the winner with
the full eval (python -m eval.evaluate).

"""
import argparse
import json
import math
import sys
import time
import uuid

from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

import config
from eval import scoring
from src import ingest
from src import retriever as R

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--fetch-k", type=int, default=config.FETCH_K)
    args = parser.parse_args()
    # The ingest and retriever code read these at call time, so overriding works.
    config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.FETCH_K = args.chunk_size, args.overlap, args.fetch_k

    start = time.perf_counter()
    chunks = ingest.load_and_chunk()
    store = Chroma.from_documents(chunks, R._embeddings(),
                                  collection_name=f"check-{uuid.uuid4().hex}")
    encoder = HuggingFaceCrossEncoder(model_name=config.RERANK_MODEL)
    search = R.get_retriever(store, chunks, encoder=encoder)

    items = json.loads((config.EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))["knowledge"]
    hits, hit_scores, miss_scores = 0, [], []
    for item in items:
        docs = search.invoke(item["question"])
        found = [(d.metadata["source_filename"], (d.metadata.get("page") or 0) + 1) for d in docs]
        hit = scoring.retrieval_hit(found, item["source"], item["pages"])["page_hit"]
        hits += hit
        # Same 0-1 relevance the app uses for confidence: sigmoid of the cross-encoder score.
        raw = encoder.score([(item["question"], d.page_content) for d in docs])
        for (f, p), s in zip(found, raw):
            relevance = 1 / (1 + math.exp(-float(s)))
            (hit_scores if f == item["source"] and p in item["pages"] else miss_scores).append(relevance)
        print(f"  {item['id']}  {'HIT ' if hit else 'miss'}  {item['source']} p.{item['pages']}  got {found}")

    q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")  # noqa: E731
    print(f"\n  chunk_size={args.chunk_size} overlap={args.overlap} fetch_k={args.fetch_k} "
          f"chunks={len(chunks)}  ({time.perf_counter() - start:.0f}s)")
    print(f"  Right page in top {config.TOP_K}: {hits}/{len(items)}")
    print(f"  Relevance of right-page chunks: median {q(hit_scores, .5):.3f}, 10th pct {q(hit_scores, .1):.3f}")
    print(f"  Relevance of other chunks:      median {q(miss_scores, .5):.3f}, 90th pct {q(miss_scores, .9):.3f}")


if __name__ == "__main__":
    main()

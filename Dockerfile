# Healthcare Knowledge Navigator — container for Hugging Face Spaces (Docker SDK).
#
# The app is two processes: a FastAPI backend that owns the models, and a thin
# Streamlit client. A Docker Space is used rather than the Streamlit SDK precisely
# so that split survives deployment — collapsing them would undo Phase 6 and make
# the architecture in the README untrue.

FROM python:3.11-slim

# libgomp1 is required by faiss/torch wheels; curl is used by the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Spaces run as UID 1000. Model caches and Streamlit's state directory must be
# writable by that user, or sentence-transformers fails on first download.
RUN useradd -m -u 1000 appuser
ENV HOME=/home/appuser \
    HF_HOME=/home/appuser/.cache/huggingface \
    STREAMLIT_SERVER_HEADLESS=true \
    PYTHONUNBUFFERED=1 \
    LLM_PROVIDER=claude

WORKDIR /app

# Dependencies first: this layer is cached and only rebuilds when requirements
# change, which keeps redeploys fast.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser . .

# Bake the embedder and cross-encoder into the image. Without this the first
# visitor waits through a ~100 MB download before their first answer.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
    && chown -R appuser:appuser /home/appuser/.cache

USER appuser

# 7860 is the port Spaces expects. The API stays on loopback — it is an internal
# detail, not a public surface.
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["bash", "start.sh"]

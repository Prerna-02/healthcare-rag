#!/usr/bin/env bash
# Launch both processes in one container: FastAPI on loopback, Streamlit public.
set -euo pipefail

# The API binds to 127.0.0.1 so only the Streamlit client in this container can
# reach it. Exposing it publicly would let anyone POST /query and bypass the
# frontend entirely — including the rate limiting the UI relies on.
uvicorn api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# If the backend dies the frontend is useless, so take the container down with it
# rather than serving a UI that errors on every question.
trap 'kill -TERM "$API_PID" 2>/dev/null || true' EXIT

# Wait for model loading before accepting traffic (~30-60s cold).
echo "Waiting for the API to finish loading models..."
for _ in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "API is up."
        break
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "API process died during startup." >&2
        exit 1
    fi
    sleep 2
done

exec streamlit run app.py \
    --server.port 7860 \
    --server.address 0.0.0.0 \
    --server.enableCORS false \
    --server.enableXsrfProtection true

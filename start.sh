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

# XSRF protection is disabled DELIBERATELY, and only here in the container.
#
# Hugging Face serves the Space inside an iframe on huggingface.co, which makes
# Streamlit's XSRF cookie a third-party cookie — browsers block it. The file
# uploader then POSTs without a valid token and the server answers 403
# ("AxiosError: Request failed with status code 403"). Nothing else in the app
# breaks, because only uploads carry that check.
#
# The residual risk is small for this app: there is no login, no account, and no
# destructive action an attacker could trigger on a victim's behalf. The worst
# case is a cross-site request adding a document to someone's own throwaway
# session. Local development (two terminals, no proxy) keeps XSRF ON — this
# relaxation is scoped to the deployed container.
exec streamlit run app.py \
    --server.port 7860 \
    --server.address 0.0.0.0 \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --server.fileWatcherType none \
    --browser.gatherUsageStats false

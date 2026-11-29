"""Shared test setup."""
import os

# Tests must never send traces. On a dev machine .env holds real Langfuse keys,
# and these runs would otherwise land in the real project as fake questions.
# Set before any test imports the app, which is when Langfuse reads it.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

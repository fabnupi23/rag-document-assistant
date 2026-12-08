#!/bin/sh
# Apply pending database migrations, then hand PID 1 over to the API server.
set -eu
alembic upgrade head
exec uvicorn rag_assistant.main:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}"

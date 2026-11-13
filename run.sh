#!/usr/bin/env bash
# Start backend (FastAPI :8000) and frontend (Vite :5173) together.
# Ctrl+C stops both.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

cleanup() {
  trap - EXIT INT TERM
  [[ -n "${BACKEND_PID:-}" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  [[ -n "${FRONTEND_PID:-}" ]] && kill "$FRONTEND_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ ! -x backend/.venv/bin/uvicorn ]]; then
  echo "Creating backend/.venv and installing dependencies..."
  python3 -m venv backend/.venv
  backend/.venv/bin/pip install -r backend/requirements-dev.txt
  backend/.venv/bin/pip install onnx
fi

if [[ ! -d frontend/node_modules ]]; then
  echo "Installing frontend dependencies..."
  (cd frontend && npm install)
fi

echo "Backend  -> http://localhost:8000/docs"
echo "Frontend -> http://localhost:5173"
backend/.venv/bin/uvicorn app.main:app --reload --port 8000 --app-dir backend &
BACKEND_PID=$!
(cd frontend && npm run dev) &
FRONTEND_PID=$!
wait

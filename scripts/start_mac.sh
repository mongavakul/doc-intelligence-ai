#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -d ".venv" ]; then
  echo "Virtual environment .venv not found. Run setup first."
  exit 1
fi

export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting local Ollama server..."
  ollama serve >/tmp/docuintelligence-ollama.log 2>&1 &
  sleep 2
fi

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cleanup() {
  echo "Stopping backend (PID $BACKEND_PID)..."
  kill "$BACKEND_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

sleep 2
echo "Starting Streamlit frontend on http://127.0.0.1:8501 ..."
.venv/bin/streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1

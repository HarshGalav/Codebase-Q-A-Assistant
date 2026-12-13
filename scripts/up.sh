#!/usr/bin/env bash
# One command to run the app: check Ollama, pull missing models, start the containers.
set -euo pipefail

OLLAMA="${CODEQA_OLLAMA_URL:-http://localhost:11434}"
MODELS=(qwen2.5-coder:3b nomic-embed-text)

if [[ "$OLLAMA" == *"ollama:11434"* ]]; then
  echo "Using the containerised Ollama (compose profile 'ollama')."
  docker compose --profile ollama up -d ollama
  for m in "${MODELS[@]}"; do docker compose exec ollama ollama pull "$m"; done
  exec docker compose --profile ollama up --build
fi

if ! curl -sf "$OLLAMA/api/version" > /dev/null; then
  echo "Ollama is not running at $OLLAMA."
  echo "Install it from https://ollama.com and start it (open the app, or run 'ollama serve')."
  exit 1
fi
for m in "${MODELS[@]}"; do
  if ! curl -sf "$OLLAMA/api/tags" | grep -q "\"$m"; then
    echo "Pulling $m ..."
    ollama pull "$m"
  fi
done
echo "Starting API on http://localhost:8000 and UI on http://localhost:8501"
exec docker compose up --build

#!/usr/bin/env bash
# Start Ollama, wait until it answers, then serve the app on :7860 (the Space's app_port).
set -euo pipefail
mkdir -p "${CACHE_DIR:-/tmp/assembler-cache}"
ollama serve > /tmp/ollama.log 2>&1 &
python - <<'PY'
import time, urllib.request
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=1)
        break
    except OSError:
        time.sleep(1)
PY
exec python -m streamlit run ui/app.py --server.port 7860 --server.address 0.0.0.0 \
  --server.headless true

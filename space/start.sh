#!/usr/bin/env bash
# Start the API in the background, wait until it answers, then run Streamlit in front.
set -euo pipefail
uvicorn app.main:app --host 127.0.0.1 --port 8000 &
for i in $(seq 1 60); do
  curl -fs http://127.0.0.1:8000/health >/dev/null && break
  sleep 1
done
exec streamlit run demo/streamlit_app.py \
  --server.port 7860 --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false

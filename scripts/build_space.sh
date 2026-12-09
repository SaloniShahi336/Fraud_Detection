#!/usr/bin/env bash
# Assemble the folder that gets uploaded to the Hugging Face Space.
# Usage: bash scripts/build_space.sh [output_dir]   (default: build/space)
set -euo pipefail
OUT="${1:-build/space}"
rm -rf "$OUT"
mkdir -p "$OUT/models"
cp -r src app demo samples "$OUT/"
cp models/fraud_model.joblib "$OUT/models/"
cp requirements-api.txt requirements-demo.txt "$OUT/"
cp space/Dockerfile space/start.sh space/README.md "$OUT/"
find "$OUT" -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "Space folder ready at $OUT:"
find "$OUT" -type f | sort

#!/usr/bin/env bash
# Smoke test a running API. Used by CI against the Docker container.
# Usage: bash scripts/smoke_test.sh http://localhost:8000
set -euo pipefail
URL="${1:-http://localhost:8000}"
PY="${PYTHON:-python3}"
SAMPLES="samples/sample_transactions.json"

request_for() {  # print the /predict body for one demo sample id
  "$PY" -c "import json,sys; s=json.load(open('$SAMPLES')); print(json.dumps(next(t['request'] for t in s['transactions'] if t['id']==sys.argv[1])))" "$1"
}

predict() {
  curl -fsS -X POST "$URL/predict" -H "Content-Type: application/json" -d "$1"
}

echo "== everyday purchase (demo-01) should be legit"
out=$(predict "$(request_for demo-01)"); echo "$out"
echo "$out" | "$PY" -c "import json,sys; r=json.load(sys.stdin); assert 0<=r['fraud_score']<=1 and r['label']=='legit', r"

echo "== rapid repeats across many cards (demo-07) should be flagged"
out=$(predict "$(request_for demo-07)"); echo "$out"
echo "$out" | "$PY" -c "import json,sys; r=json.load(sys.stdin); assert r['label']=='fraud', r"

echo "== negative amount should be rejected with 422"
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/predict" \
  -H "Content-Type: application/json" -d '{"TransactionAmt": -5}')
echo "status $code"; test "$code" = "422"

echo "All smoke tests passed"

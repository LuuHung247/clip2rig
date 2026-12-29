#!/usr/bin/env bash
# Run tracking again on an already prepared job and wait.
# Usage: track_job.sh <job> <mode> <anchors-json> [anchorsVersion] [by]
# by: "agent" (default) or "user", only for a person who runs this, or a replay
# of stored anchors, which keeps who said each.
set -euo pipefail
job="$1"; mode="$2"; anchors="${3:-[]}"; version="${4:-}"; by="${5:-agent}"; base="${RIG_API:-http://127.0.0.1:5173}"
start=$(date +%s)
# A version says "I have read these anchors and mean to change them", which only the
# caller can say. Without one the server refuses a run that would drop an anchor.
reply=$(curl -s -w '\n%{http_code}' -X POST "$base/api/videos/$job/track" -H "Content-Type: application/json" \
  -d "{\"mode\":\"$mode\",\"by\":\"$by\",\"anchors\":$anchors${version:+,\"anchorsVersion\":\"$version\"}}") || true
code=${reply##*$'\n'}
if [ "$code" != 202 ]; then
  why=$(printf '%s' "${reply%$'\n'*}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["error"])' 2>/dev/null) || why="${reply%$'\n'*}"
  echo "failed: track refused ($code): $why" >&2
  exit 1
fi
while :; do
  state=$(curl -sf "$base/api/videos/$job" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["status"], d.get("error") or "")')
  case "$state" in complete*) break;; ready*) echo "failed: $state"; exit 1;; esac
  sleep 5
done
echo "tracked in $(( $(date +%s)-start ))s"

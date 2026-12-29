#!/usr/bin/env bash
# Upload a source video through the normal API, run tracking and wait.
# Usage: run_job.sh <video> <name> <anchors-json|""> [mode=subject] [by=agent]
# by: "user" only for a person who runs this, or a replay of stored anchors.
set -euo pipefail
video="$1"; name="$2"; anchors="${3:-[]}"; mode="${4:-subject}"; by="${5:-agent}"; base="${RIG_API:-http://127.0.0.1:5173}"
start=$(date +%s)
job=$(curl -sf -X POST "$base/api/videos" -H "Content-Type: video/mp4" -H "X-Video-Name: $name" --data-binary @"$video" | python3 -c 'import json,sys;print(json.load(sys.stdin)["id"])')
echo "job $job"
while :; do
  status=$(curl -sf "$base/api/videos/$job" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["status"], d.get("error") or "")')
  case "$status" in ready*) break;; error*) echo "prepare failed: $status"; exit 1;; esac
  sleep 5
done
prepared=$(date +%s); echo "prepared in $((prepared-start))s"
curl -sf -X POST "$base/api/videos/$job/track" -H "Content-Type: application/json" -d "{\"mode\":\"$mode\",\"by\":\"$by\",\"anchors\":$anchors}" >/dev/null
while :; do
  state=$(curl -sf "$base/api/videos/$job" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["status"], d.get("error") or "")')
  case "$state" in complete*) break;; ready*) echo "failed: $state"; exit 1;; esac
  sleep 5
done
echo "tracked in $(( $(date +%s)-prepared ))s"
echo "$job"

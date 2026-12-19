#!/bin/bash
# Sequential single-GPU campaigns. Keep the raw observations even when an answer fails.
set -eu
cd "$(dirname "$(realpath "$0")")"
run() {
  mode=$1
  label="$mode${TAG:-}"
  [[ ! -e results/$label.jsonl ]] || { echo "Already measured $label"; return 1; }
  ./start.sh "$mode" >"results/$label.log" 2>&1 &
  server=$!
  trap 'if kill -0 "$server" 2>/dev/null; then ./stop.sh; fi' EXIT
  for i in {1..240}; do
    if ! kill -0 "$server" 2>/dev/null; then tail -20 "results/$label.log"; return 1; fi
    if ./health.sh >/dev/null 2>&1; then break; fi
    sleep 1
  done
  ./health.sh
  ./benchmark.sh "$label" --suite "${SUITE:-all}" --contexts "${CONTEXTS:-4096,16384,32768,65536,131072}" --max-tokens "${MAX_TOKENS:-1024}"
  ./stop.sh
  wait "$server" || true
  trap - EXIT
}
for v in "$@"; do run "$v"; done

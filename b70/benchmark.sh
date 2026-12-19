#!/bin/bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
port=${PORT:-8099}
./health.sh
read -r pid birth <"${XDG_RUNTIME_DIR:-/tmp/glimmer-$UID}/glimmer-b70/$port.pid"
child=$(pgrep -P "$pid" -x glimmer-worker || true)
label=${1:?Run benchmark.sh LABEL [options]}
shift
python3 -B bench/benchmark.py --base-url "http://127.0.0.1:$port/v1" --model glimmer-b70 --label "$label" --pid "${child:-$pid}" --reasoning low --timeout 1800 --output "results/$label.jsonl" "$@"
python3 -B bench/report.py "results/$label.jsonl"

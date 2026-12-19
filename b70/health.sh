#!/bin/bash
set -eo pipefail
url=http://127.0.0.1:${PORT:-8099}
curl -fsS --max-time 4 "$url/health"
curl -fsS --max-time 4 "$url/v1/models" | python3 -c 'import json,sys; m=json.load(sys.stdin)["data"]; assert any(x["id"]=="glimmer-b70" for x in m); print(" glimmer-b70 ready")'

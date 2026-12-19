#!/bin/bash
set -eu
port=${PORT:-8099}
read -r pid birth <"${XDG_RUNTIME_DIR:-/tmp/glimmer-$UID}/glimmer-b70/$port.pid"
[[ $(awk '{print $22}' "/proc/$pid/stat") == "$birth" ]]
grep -zqxF "GLIMMER_INSTANCE=glimmer-b70-$port" "/proc/$pid/environ"
kill -TERM "$pid"
for i in {1..150}; do if ! kill -0 "$pid" 2>/dev/null; then exit 0; fi; sleep .2; done
echo "Still shutting down" >&2; exit 1

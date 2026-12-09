#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# serve-hypercache.sh - Single-card Arc Pro B70 3-tier KV cache preset (VRAM pool + pinned RAM prefix cache + disk spill).
#
# Usage (from the repository root):
#   CARD=0 MODEL=$HOME/models/qwen4-35b-a3b-w4 DRAFTER=$HOME/models-src/Qwen4-35B-A3B-Dflash2 \
#     XEN_KV_SPILL_DIR=/path/to/fast-ssd/kv-spill scripts/b70/serve-hypercache.sh [extra server flags]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

export XEN_SLOTS=${XEN_SLOTS:-16}
export XEN_CONTEXT=${XEN_CONTEXT:-262144}
export XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-262144}
export XEN_PREFIX_CACHE_GIB=${XEN_PREFIX_CACHE_GIB:-2}
export XEN_KV_SPILL_DIR=${XEN_KV_SPILL_DIR:-$HOME/.cache/xenithium/kv-spill}
export XEN_KV_SPILL_GIB=${XEN_KV_SPILL_GIB:-200}
export XEN_RESERVE=${XEN_RESERVE:-2.6}
export XEN_UNCOMPRESSED=${XEN_UNCOMPRESSED:-peer}

# Auto-select resident PLE when >=33 GiB MemAvailable is free; otherwise fall back to page-cache pread.
if [[ -z "${XEN_PLE_RESIDENT:-}" ]]; then
  avail_mib=$(awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
  if (( avail_mib >= 33000 )); then
    export XEN_PLE_RESIDENT=1
  else
    export XEN_PLE_RESIDENT=0
  fi
fi

mkdir -p "$XEN_KV_SPILL_DIR"
exec "$HERE/serve-1card.sh" "$@"

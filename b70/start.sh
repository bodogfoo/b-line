#!/bin/bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
data=${GLIMMER_DATA:-$(realpath ../../../work)}
ctx=${CTX:-135168}
port=${PORT:-8099}
mode=${1:-native}
run=${XDG_RUNTIME_DIR:-/tmp/glimmer-$UID}/glimmer-b70
mkdir -p -m700 "$run"
exec 9>"$run/$port.lock"
flock -n 9 || { echo "Glimmer already running"; exit 1; }
if ss -Hlt "sport = :$port"|grep -q .; then echo "Port $port in use, leaving owner untouched"; exit 1; fi
export GLIMMER_INSTANCE="glimmer-b70-$port"
echo "$$ $(awk '{print $22}' /proc/$$/stat)" >"$run/$port.pid"
ulimit -c 0
echo "Starting $mode on loopback port $port, context $ctx"
case "$mode" in
v150)
  v150_bin="$(realpath ../../b-line-v150/build/bline-server)"
  v140_data="$data/bline-v140"
  v150_data="$data/bline-v150"
  qat_dir="$v140_data/QAT-g256-abliterated"
  [[ -f "$qat_dir/layer-000.bin" ]] || qat_dir="$v140_data/QAT-g256/qat"
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  export XEN_MUSE_QAT_DIR="$qat_dir"
  export XEN_MUSE_QAT_ONEDNN=1 XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1
  export XEN_MUSE_LOC_SPLIT=1 XEN_MUSE_GRAPHS=1
  export XEN_DS41_ENGRAM_CACHE_PREFAULT=1
  exec "$v150_bin" \
    --model "$v140_data/W4-g32" \
    --served-model-name glimmer-b70 \
    --host 127.0.0.1 --port "$port" \
    --tp 1 --slots "${SLOTS:-4}" --context "${CTX:-131072}" --kv int4 \
    --drafter 1 --drafter-model "$v150_data/DBlaze-P8" \
    --drafter-wide 15 --drafter-cut 0 --drafter-tree 7 --drafter-tree-wide 15 \
    --draft-vocab 0 --drafter-int4 1 --copy-lookup 1 \
    --vision 1 --vision-model "$v140_data/Vision-Q8" \
    --engram-graft "$v150_data/Engram-L1-Graft-V3/muse_engram_l1_graft_v3.safetensors" \
    --engram-tables "$v150_data/ds41-engram-l1" ;;
v140)
  v140_bin="$(realpath ../../b-line-v140/build/xenithium-server)"
  v140_data="$data/bline-v140"
  qat_dir="$v140_data/QAT-g256-abliterated"
  [[ -f "$qat_dir/layer-000.bin" ]] || qat_dir="$v140_data/QAT-g256/qat"
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  export XEN_MUSE_QAT_DIR="$qat_dir"
  export XEN_MUSE_QAT_ONEDNN=1 XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1
  export XEN_MUSE_LOC_SPLIT=1 XEN_MUSE_GRAPHS=1
  exec "$v140_bin" \
    --model "$v140_data/W4-g32" \
    --served-model-name glimmer-b70 \
    --host 127.0.0.1 --port "$port" \
    --tp 1 --slots "${SLOTS:-4}" --context "${CTX:-131072}" --kv int4 \
    --drafter-model "$v140_data/DBlaze-P7" \
    --drafter-wide 15 --drafter-cut 0 --drafter-tree 7 --drafter-tree-wide 23 \
    --draft-vocab 0 --drafter-int4 1 --copy-lookup 1 \
    --vision 1 --vision-model "$v140_data/Vision-Q8" ;;
native|adapted|spec|adapted-spec)
  unset XEN_MUSE_DRAFT
  if [[ $mode == *spec ]]; then export XEN_MUSE_DRAFT="$data/draft" DEPTH=${DEPTH:-7}; fi
  export XEN_MUSE_PREFILL=${XEN_MUSE_PREFILL:-512}
  unset MUSE_ADAPTER
  if [[ $mode == adapted* ]]; then export MUSE_ADAPTER="$data/weights/adapter.bin"; fi
  source /opt/intel/oneapi/setvars.sh >/dev/null
  export XEN_MUSE_SYCL=1 ONEAPI_DEVICE_SELECTOR=level_zero:gpu
  exec python3 -u api.py ../build/glimmer-worker "$data/int4" "$ctx" "$port" ;;
A|B|C|D)
  b=${LLAMA_BIN:-$HOME/llama.cpp/build-sycl-quin/bin}
  source /opt/intel/oneapi/setvars.sh >/dev/null; export LD_LIBRARY_PATH="$b:$LD_LIBRARY_PATH"
  export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1 UR_L0_USE_IMMEDIATE_COMMANDLISTS=1
  base_model=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
  model="$base_model"
  extra=()
  if [[ $mode == B || $mode == D ]]; then
    if [[ -f "$data/weights/Muse-Glimmer-1.5-30B-INT4-Q4_K-abliterated.gguf" ]]; then
      model=Muse-Glimmer-1.5-30B-INT4-Q4_K-abliterated.gguf
    else
      extra+=(--lora "$data/weights/abliteration-lora.gguf")
    fi
  fi
  if [[ $mode == C || $mode == D ]]; then extra+=(--spec-type draft-dflash2 -md "$data/weights/dflash-$base_model" -ngld 999 --spec-draft-n-max "${DEPTH:-15}"); fi
  if [[ -f "$data/weights/mmproj-Muse-Glimmer-1.5-30B-INT4-compat.gguf" ]]; then extra+=(--mmproj "$data/weights/mmproj-Muse-Glimmer-1.5-30B-INT4-compat.gguf"); fi
  exec "$b/llama-server" -m "$data/weights/$model" --host 127.0.0.1 --port "$port" --alias glimmer-b70 -ngl 999 --device SYCL0 -c "$ctx" -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --metrics --jinja --no-warmup --cache-ram 1024 "${extra[@]}" ;;
*) echo "Expected native, adapted, spec, adapted-spec, A, B, C or D"; exit 2;;
esac

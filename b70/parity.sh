#!/bin/bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
data=${GLIMMER_DATA:-$(realpath ../../work)}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir "$dir"/{ref,gpu}
L=${LLAMA_ROOT:-$HOME/llama.cpp}
b=$L/build-sycl-quin/bin
(
 source /opt/intel/oneapi/setvars.sh >/dev/null; export LD_LIBRARY_PATH="$b:$LD_LIBRARY_PATH"
 g++ -O3 -std=c++17 -I"$L/include" -I"$L/ggml/include" tools/muse-forward/llama_dump.cpp -L"$b" -lllama -lggml -lggml-base -o "$dir/llama_dump"
 "$dir/llama_dump" --model "$data/weights/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --batch b70/batch.tsv --max-new 4 --threads 8 --out-dir "$dir/ref" --ngl 0
)
unset SETVARS_COMPLETED
source /opt/intel/oneapi/setvars.sh >/dev/null
XEN_MUSE_SYCL=1 ONEAPI_DEVICE_SELECTOR=level_zero:gpu build/xenithium-muse-sycl --model "$data/int4" --batch b70/batch.tsv --ref-dir "$dir/ref" --out-dir "$dir/gpu" --quiet
python3 b70/compare.py "$dir/ref" "$dir/gpu"

#!/usr/bin/env bash
# Build one opt-in Intel GPU worker without rebuilding the main server.
set -eo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
out="${1:-$root/build/xenithium-muse-sycl}"
compiler="${ONEAPI_COMPILER_ROOT:-/opt/intel/oneapi/compiler/latest}"
icpx="$compiler/bin/icpx"
dnnl="${DNNLROOT:-/opt/intel/oneapi/dnnl/latest}"
mkdir -p "$(dirname "$out")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-O3 -std=c++20 -Iinclude -DXEN_MUSE_HAVE_SYCL -pthread)
src=(src/arch/muse/{config,weights,model}.cpp src/model/{checkpoint,config}.cpp src/util/json.cpp
     src/text/{tokenizer,unicode,jinja}.cpp "${MUSE_MAIN:-tools/muse-forward/main.cpp}")
# Only the device TU goes through DPC++. Keep the CPU path compiled as in build-standalone.
for i in "${!src[@]}"; do
  "${CXX:-g++}" "${flags[@]}" -march=native -c "${src[i]}" -o "$tmp/$i.o" &
  if (( i % 3 == 2 || i + 1 == ${#src[@]} )); then wait; fi
done
for i in "${!src[@]}"; do test -f "$tmp/$i.o"; done
"$icpx" "${flags[@]}" -fsycl -fp-model=precise src/arch/muse/sycl_model.cpp "$tmp"/*.o \
  -I"$dnnl/include" -L"$dnnl/lib" -ldnnl -Wl,-rpath,"$compiler/lib:$dnnl/lib" -o "$out"
echo "Built $out. Source /opt/intel/oneapi/setvars.sh and set XEN_MUSE_SYCL=1 to use the GPU."

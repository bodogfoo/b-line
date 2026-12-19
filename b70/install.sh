#!/bin/bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
data=${GLIMMER_DATA:-$(realpath -m ../../work)}
mkdir -p "$data"
python3 b70/acquire.py "$data" native --download
MUSE_MAIN=b70/worker.cpp tools/muse-forward/build-sycl.sh build/glimmer-worker
tools/muse-forward/build-sycl.sh
b70/launcher.sh

#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
: "${DNNL_ROOT:?Set DNNL_ROOT to the oneDNN prefix}"
cmake -G "Unix Makefiles" -S work/llama -B work/build \
    -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DDNNL_DIR="$DNNL_ROOT/lib/cmake/dnnl" \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON
cmake --build work/build --target llama-server -j "${JOBS:-8}"

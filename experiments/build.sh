#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
ENGINE="$ENGINE_ROOT"
set +u
source "$ENGINE/native-env-indexer.sh"
set -u
mkdir -p "$ROOT/build"
icpx -std=c++17 -O2 "$ROOT/src/state_probe.cpp" -o "$ROOT/build/state-probe" \
 -I"$ENGINE/llama-indexer/include" -I"$ENGINE/llama-indexer/common" \
 -I"$ENGINE/llama-indexer/ggml/include" -I"$ENGINE/llama-indexer/vendor" \
 -L"$ENGINE/build-indexer/bin" -Wl,-rpath,"$ENGINE/build-indexer/bin" \
 -lllama-common -lllama -lggml -lggml-base
if [[ -z ${SKIP_LIB:-} ]]; then python3 private.py; fi

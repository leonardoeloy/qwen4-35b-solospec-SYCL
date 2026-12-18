#!/bin/bash
set -e
cd "$(dirname "$0")"
if [[ -n ${FAST:-} ]]; then export ISOLATE="${ISOLATE:-1}"; fi
source ../qwen4-35b-a3b/native-env-indexer.sh
if [[ -n ${FAST:-} ]]; then export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"; fi
exec build/state-probe -m ../qwen4-35b-a3b/models/UD-Q6_K_XL/*00001*.gguf -ngl 0 --device none --override-tensor per_layer_token_embd=CPU -t 10 --fit off "$@"

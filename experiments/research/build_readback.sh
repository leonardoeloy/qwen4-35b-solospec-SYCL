#!/bin/bash
set -eu
cd "$(dirname "$0")"
s=../../qwen4-35b-a3b/llama-indexer
g++ -O3 -shared -fPIC -I"$s/include" -I"$s/ggml/include" readback.cpp -o build/readback.tmp -ldl
mv build/readback.tmp build/readback.so

#!/bin/bash
set -eu
cd "$(dirname "$0")"
s=../../qwen4-35b-a3b/llama-indexer
g++ -O3 -shared -fPIC -I"$s/include" -I"$s/ggml/include" stop_trace.cpp -o build/stop_trace.tmp -ldl
mv build/stop_trace.tmp build/stop_trace.so

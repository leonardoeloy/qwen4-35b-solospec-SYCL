#!/bin/bash
set -e
cd "$(dirname "$0")"
root=../../qwen4-35b-a3b/llama-indexer
g++ -O2 -fPIC -shared -I"$root/include" -I"$root/src" -I"$root/ggml/include" submit_probe.cpp -o build/submit.so -ldl

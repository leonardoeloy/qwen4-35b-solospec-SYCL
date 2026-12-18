#!/bin/bash
set -eu
cd "$(dirname "$0")"
gcc -O2 -Wall -Werror -shared -fPIC -I../../qwen4-35b-a3b/oneapi-packages/extracted/opt/intel/oneapi/dnnl/2026.1/include deterministic.c -o build/deterministic.so -ldl -pthread

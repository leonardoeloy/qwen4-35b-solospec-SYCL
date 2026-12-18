#!/bin/bash
set -e
cd "$(dirname "$0")"
root=../../qwen4-35b-a3b/llama-indexer
pti=$(realpath ../../qwen38-vllm/.venv/lib)
inc=build/pti-gpu-pti-0.17.0/sdk/include
mkdir -p build
ln -sf "$pti/libpti.so" build/libpti.so
if ! test -f "$inc/pti/pti_view.h"; then
 curl -fsSL https://codeload.github.com/intel/pti-gpu/tar.gz/refs/tags/pti-0.17.0 | tar -C build -xz --wildcards '*/sdk/include/*'
fi
echo '#define PTI_EXPORT' > "$inc/pti/pti_export.h"
sed -e 's/@PROJECT_VERSION_MAJOR@/0/g;s/@PROJECT_VERSION_MINOR@/17/g;s/@PROJECT_VERSION_PATCH@/0/g;s/@PTI_VERSION@/0.17.0/g;s/@PTI_COMMIT_HASH@/release/g' "$inc/pti/pti_version.h.in" >"$inc/pti/pti_version.h"
g++ -O2 -shared -fPIC -I"$inc" -I"$root/include" -I"$root/src" -I"$root/ggml/include" profile_gpu.cpp -o build/profile.so -L"$pti" -Wl,-rpath,"$pti" -lpti_view -ldl

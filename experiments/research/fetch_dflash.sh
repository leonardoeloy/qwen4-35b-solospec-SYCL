#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/dflash
cd build/dflash
sha=9b965dbb40e84a3482828b1bce06fa93d1b37ecfd1134c69293167986f63c96d
rev=c059957a837d456421846433706668ddda63a79e
check() { printf '%s  %s\n' "$sha" "$1" | sha256sum -c -; }
if [[ -f q8.gguf ]]; then check q8.gguf; exit; fi
tmp=$(mktemp .downloading.XXXXXX)
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 3 -o "$tmp" "https://huggingface.co/mxxm-t/Qwen4-35B-A3B-DFlash2-GGUF/resolve/$rev/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
check "$tmp"
mv "$tmp" q8.gguf

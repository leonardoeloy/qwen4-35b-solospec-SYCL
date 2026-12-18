#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=$(cat runtime/upstream.commit)
mkdir -p work
src=$PWD/work/llama
if [[ -e $src || -e work/overlay ]]; then
    echo "Use a fresh work directory. The existing tree was left intact." >&2
    exit 1
fi
git init -q "$src"
git -C "$src" fetch --depth=1 "${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}" "$rev"
git -C "$src" checkout -q --detach FETCH_HEAD
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
git -C "$src" apply --whitespace=nowarn "$PWD/runtime/patches/base.patch"
mkdir work/overlay
for part in common server sycl; do
    patch=$PWD/runtime/patches/$part.patch
    while read -r path; do
        mkdir -p "work/overlay/$(dirname "$path")"
        cp "$src/$path" "work/overlay/$path"
    done < <(sed -n 's|^--- a/||p' "$patch")
    (cd work/overlay && patch --batch --fuzz=0 -p1 < "$patch")
done

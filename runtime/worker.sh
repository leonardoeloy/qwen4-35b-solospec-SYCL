#!/bin/bash
set -eu
export LD_PRELOAD=$OUT/deterministic.so:$OUT/vocab.so:$OUT/headshort.so:$OUT/q8short.so:$OUT/q8direct.so:$OUT/libggml-sycl.so.1:$OUT/libllama-server-impl.so:$OUT/libllama-common.so.1
export Q4_SURVIVAL=0.98
export Q4_STREAK=2
export Q4_EARLY=0.1
export Q4_BURST=0.99995
export Q4_SUFFIX=3
export Q4_SECOND=0.97
export Q4_SHORT_EXPERT=1
export Q4_SHARED_GATE=3
export Q4_LONG_FUSION=3
export Q4_PEER=80
export Q4_LAYOUT_MODE=2
export Q4_ORDER=$OUT/order.bin
export Q4_SHARE=50
export Q4_HEAD_ROWS=93120
export Q4_VOCAB=98304
export GGML_SYCL_XMX_MAX_COLS=80
export GGML_SYCL_MMID_SCHED=1
export GGML_SYCL_ENABLE_GRAPH=0
export GGML_SYCL_MMVQ_WIDE=1
export GGML_SYCL_FUSE_CONV_WINDOW=1
exec "$BUILD/bin/llama-server" "$@"

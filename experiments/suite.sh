#!/bin/bash
set -e
cd "$EXPERIMENTS_ROOT"
export FAST=1 ROWS=/dev/null
for mode in ${MODES:-ar adapted carry sampled-ar sampled}; do
 unset AR_ONLY DRAFT_LORA SEED CARRY
 case "$mode" in
 *ar) export AR_ONLY=1;;
 *) export DRAFT_LORA=results/new.gguf;;
 esac
 if [[ $mode == sampled* ]]; then export SEED=731; fi
 if [[ $mode == carry ]]; then export CARRY=1; fi
 timeout -k 5 90 bash run.sh "$@" <test.txt >results/${TAG:-v2}-$mode.jsonl 2>results/${TAG:-v2}-$mode.log
done

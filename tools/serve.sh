#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-optimized}
export BUILD=$(cat work/base-path)
export OUT=$PWD/work/release
export ZE_AFFINITY_MASK=0,1 GGML_SYCL_SPARSE_FA=1 GGML_SYCL_LIGHTNING_INDEXER=1
export LD_LIBRARY_PATH="${DNNL_ROOT:?}/lib:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD Q4_WORKER_BIN Q4_WORKER_NAME
case "$mode" in
    baseline) template=baseline ;;
    optimized)
        template=model
        test -r "$OUT/draft-head-q4.gguf"
        export Q4_WORKER_NAME=qwen4-35b-a3b-q6-sycl-128k
        export Q4_WORKER_BIN="$PWD/runtime/worker.sh"
        ;;
    *) echo 'Expected baseline or optimized' >&2; exit 2 ;;
esac
python3 - "$template" <<'PY'
import os, sys
from pathlib import Path
models = Path(os.environ['MODELS']).resolve()
out = Path(os.environ['OUT'])
if any(c in str(out)+str(models) for c in ' \t\r\n:'):
    raise SystemExit('Paths must contain no whitespace or colons')
text = Path('runtime/'+sys.argv[1]+'.ini.in').read_text()
text = text.replace('@MODELS@',str(models)).replace('@OUT@',str(out))
for line in text.splitlines():
    if line.startswith(('model = ', 'spec-draft-model = ')):
        file = Path(line.split(' = ',1)[1])
        if not file.is_file():raise FileNotFoundError(file)
(out/(sys.argv[1]+'.ini')).write_text(text)
PY
if [[ $mode == optimized ]]; then export LD_PRELOAD="$OUT/router.so"; fi
exec "$BUILD/bin/llama-server" --host 127.0.0.1 --port "${PORT:-18081}" \
    --models-preset "$OUT/$template.ini" --models-max 1 --models-autoload --timeout 600

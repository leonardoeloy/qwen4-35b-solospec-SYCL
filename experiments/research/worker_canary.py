"""Stage per-model workers for the local router and exercise real streaming HTTP."""
from q4bench import P,model,json,urllib,infer
from pathlib import Path
import hashlib,shlex,shutil,time

shim=P/'build/worker-router/libllama-server-impl.so'
prod=P.parents[1]/'cyber-frost/models.ini'
server=P.parents[1]/'qwen4-35b-a3b/build-indexer/bin/llama-server'

def digest():
    return hashlib.sha256(shim.read_bytes()+Path(__file__).read_bytes()+prod.read_bytes()).hexdigest()

def stage(d,extra,cfg,a):
    out=d/'release'
    out.mkdir(mode=0o700)
    def pin(path,name=None):
        path=Path(path)
        return Path(shutil.copy(path,out/(name or path.name)))
    libs=[pin(f) for f in extra['LD_PRELOAD'].split(':')]
    assert len(set(libs))==len(libs)
    worker=out/'qwen-worker'
    env=dict(extra,LD_PRELOAD=':'.join(map(str,libs)),Q4_ORDER=str(pin(extra['Q4_ORDER'])),
             GGML_SYCL_XMX_MAX_COLS=str(a.get('xmx',80)),GGML_SYCL_MMID_SCHED=str(a.get('sched',1)),
             GGML_SYCL_ENABLE_GRAPH=str(a.get('graph',0)),GGML_SYCL_MMVQ_WIDE=str(a['wide']),
             GGML_SYCL_FUSE_CONV_WINDOW=str(a['conv']))
    env.pop('Q4_TRACE_ACCEPT',None)
    worker.write_text('#!/bin/bash\nset -eu\n'+''.join('export '+k+'='+shlex.quote(v)+'\n' for k,v in env.items())+
                      'exec '+str(server)+' "$@"\n')
    worker.chmod(0o700)
    draft=P/'build/draft-head-q4.gguf'
    assert str(draft) in cfg
    cfg=cfg.replace(str(draft),str(pin(draft)))
    original=prod.read_text()
    cyber=original[original.index('[cyber-frost'):]
    preset=out/'models.ini'
    preset.write_text(cfg.rstrip()+'\n\n'+cyber)
    alt=out/'separate.ini'
    alt.write_text(original.rstrip()+'\n\n'+cfg[cfg.index('['+model+']'):].replace('['+model+']','['+model+'-fast]'))
    router=pin(shim,'router.so')
    run=out/'start'
    run.write_text(f'''#!/bin/bash
set -eo pipefail
source {P.parents[1]}/qwen4-35b-a3b/native-env-indexer.sh
export ZE_AFFINITY_MASK=0,1
exec 8>{P.parents[1]}/product/state/inference-device-locks/gpu-0.lock
flock -n 8 || exit 73
exec 9>{P.parents[1]}/product/state/inference-device-locks/gpu-1.lock
flock -n 9 || exit 73
cd {out}
sha256sum --quiet -c SHA256SUMS
case "$1" in
 default) export Q4_WORKER_NAME={model}; preset=models.ini ;;
 separate) export Q4_WORKER_NAME={model}-fast; preset=separate.ini ;;
 *) exit 64 ;;
esac
export Q4_WORKER_BIN={worker}
export LD_PRELOAD={router}
exec {server} --host 127.0.0.1 --port 18080 --models-preset "{out}/$preset" --models-max 1 --models-autoload --timeout 600
''')
    run.chmod(0o700)
    with (out/'SHA256SUMS').open('x') as f:
        for path in sorted(out.iterdir()):
            if path.name!='SHA256SUMS':
                with path.open('rb') as stream:
                    print(hashlib.file_digest(stream,'sha256').hexdigest(),path.name,sep='  ',file=f)
    return dict(LD_PRELOAD=str(router),Q4_WORKER_NAME=model,Q4_WORKER_BIN=str(worker)),preset.read_text()


def stream(port,task,target=model):
    body=dict(model=target,messages=[dict(role='user',content=task)],max_tokens=96,
              stream=True,chat_template_kwargs=dict(enable_thinking=False),cache_prompt=True)
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(body).encode(),
                               {'Content-Type':'application/json'})
    start=time.monotonic()
    first=None
    done=False
    chunks=[]
    with urllib.request.urlopen(req,timeout=180) as f:
        for raw in f:
            if not raw.startswith(b'data: '):continue
            msg=raw[6:].strip()
            if msg==b'[DONE]':
                done=True
                break
            for choice in json.loads(msg)['choices']:
                piece=choice.get('delta',{}).get('content')
                if piece:
                    if first is None:first=time.monotonic()-start
                    chunks.append(piece)
    if not done or not chunks:raise RuntimeError('incomplete streaming response')
    return dict(first_ms=round(first*1000,1),wall_ms=round((time.monotonic()-start)*1000,1),
                chunks=len(chunks),text=''.join(chunks))


def capture(port,d,proc):
    import agentbench
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models') as f:
        ids=[m['id'] for m in json.load(f)['data']]
    if sorted(ids)!=sorted([model,'cyber-frost-35b-q6-128k']):raise RuntimeError(f'bad inventory {ids}')
    checks=[stream(port,'Reply with only the number. What is 19 plus 23?') for _ in range(3)]
    tools={name:agentbench.run_one(port,name)['ok'] for name in agentbench.cases}
    children=set(pid for f in Path(f'/proc/{proc.pid}/task').glob('*/children') for pid in f.read_text().split())
    maps=''.join(Path(f'/proc/{pid}/maps').read_text() for pid in children)
    pinned=all(str(d/'release'/lib) in maps for lib in ('libggml-sycl.so.1','libllama-common.so.1','libllama-server-impl.so'))
    cyber=stream(port,'Reply with only the number. What is 19 plus 23?',target='cyber-frost-35b-q6-128k')
    children=set(pid for f in Path(f'/proc/{proc.pid}/task').glob('*/children') for pid in f.read_text().split())
    maps=''.join(Path(f'/proc/{pid}/maps').read_text() for pid in children)
    isolated=str(d/'release') not in maps and 'libggml-sycl.so' in maps
    back=stream(port,'Reply with only the number. What is 19 plus 23?')
    return dict(ids=ids,stream=checks,tools=tools,pinned=pinned,cyber=cyber,isolated=isolated,back=back,
                ok=all(x['text'].strip()=='42' for x in checks) and all(tools.values()) and pinned
                and isolated and back['text'].strip()=='42' and '42' in cyber['text'])

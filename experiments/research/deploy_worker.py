if __name__=="__main__": raise SystemExit("Archived host deployment example")
"""Install an isolated default Qwen worker with failure rollback on the local gateway."""
from search import P,router,unit,warm_router,idle,key,model,confirmed_floor
from worker_canary import stream,prod
import agentbench
from pathlib import Path
import fcntl,subprocess,hashlib,json,time,shutil,sys

drop=Path.home()/'.config/systemd/user'/f'{router}.d/zz-qwen-worker.conf'
base=P.parents[1]/'qwen4-35b-a3b/releases'

def activate(ref):
    canary=P/'trials'/ref
    evidence=json.loads((canary/'result.json').read_text())
    assert evidence['worker_canary']['ok'] and evidence['worker_canary']['isolated']
    cfg=evidence['config'].copy()
    del cfg['worker_canary']
    seen={f.parent.name:json.loads(f.read_text()) for f in (P/'trials').glob('*/result.json')}
    floor=confirmed_floor(seen,cfg)
    assert floor>1 and key(cfg)=='cc2733dcd4a0'
    src=canary/'release'
    dest=base/ref
    if drop.exists():raise RuntimeError('override already present')
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=src,check=True)
    assert (src/'separate.ini').read_text().startswith(prod.read_text().rstrip()+'\n')
    dest.parent.mkdir(exist_ok=True)
    shutil.copytree(src,dest)
    for name in ('start','models.ini','separate.ini','qwen-worker'):
        f=dest/name
        f.write_text(f.read_text().replace(str(src),str(dest)))
    with (dest/'SHA256SUMS').open('w') as output:
        for f in sorted(dest.iterdir()):
            if f.name=='SHA256SUMS':continue
            with f.open('rb') as stream_file:
                print(hashlib.file_digest(stream_file,'sha256').hexdigest(),f.name,sep='  ',file=output)
    for _ in range(2):
        if not idle():raise RuntimeError('router busy')
        time.sleep(2)
    if not idle():raise RuntimeError('router busy')
    conf=f'[Service]\nExecStart=\nExecStart={dest}/start default\n'
    with drop.open('x') as f:f.write(conf)
    try:
        subprocess.run(['systemctl','--user','daemon-reload'],check=True)
        unit('restart')
        warm_router()
        s=stream(18080,'Reply with only the number. What is 19 plus 23?')
        tools={name:agentbench.run_one(18080,name)['ok'] for name in agentbench.cases}
        pid=subprocess.check_output(['systemctl','--user','show',router,'-p','MainPID','--value'],text=True).strip()
        children=set(x for f in Path(f'/proc/{pid}/task').glob('*/children') for x in f.read_text().split())
        maps=''.join(Path(f'/proc/{c}/maps').read_text() for c in children)
        assert all(str(dest/f) in maps for f in ('libggml-sycl.so.1','libllama-common.so.1','libllama-server-impl.so'))
        assert all(tools.values()) and s['text'].strip()=='42' and idle()
    except BaseException:
        if drop.read_text()==conf:drop.unlink()
        subprocess.run(['systemctl','--user','daemon-reload'],check=True)
        unit('restart')
        warm_router()
        raise
    report=dict(config=dict(deployment=ref),model=model,trial=key(cfg),confirmed=floor,release=str(dest),
                override=str(drop),stream=s,tools=tools,active=True,slot=131072)
    d=P/'deployments'/key(report['config'])
    d.mkdir(parents=True)
    (d/'result.json').write_text(json.dumps(report,indent=2))
    print(d,report,flush=True)

if __name__=='__main__':
    with (P/'.trial.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        activate(sys.argv[1])

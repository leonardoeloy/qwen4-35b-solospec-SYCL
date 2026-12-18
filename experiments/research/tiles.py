from search import P,idle,key
import os,subprocess,hashlib,json,tempfile,sys
def run(variant='skinny'):
    rotate='--rotate' in sys.argv
    cfg=dict(tiles=True,reference='reuse',variant=variant,rev=4 if rotate else 3)
    d=P/'trials'/key(cfg)
    assert idle() and not d.exists()
    stats={}
    hashes={}
    binaries={}
    with tempfile.TemporaryDirectory(dir=P/'build') as tmp:
        samples={'reuse':[],variant:[]}
        for name in ('reuse',variant,variant,'reuse'):
            lib=P/'build'/name/'libggml-sycl.so.1'
            with lib.open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            if binaries.setdefault(name,digest)!=digest:raise RuntimeError('kernel changed during comparison')
            if not idle(): raise RuntimeError('router busy')
            data=tmp+'/'+name
            text=subprocess.check_output([P/'build/tilebench',data],env=dict(os.environ,
                LD_PRELOAD=str(lib),ZE_AFFINITY_MASK='1',**({'Q4_ROTATE':'1'} if rotate else {})),text=True,timeout=130)
            stats[name]=[line.split() for line in text.splitlines() if len(line.split())==5 and line[0].isdigit()]
            assert len(stats[name])==10
            digest=hashlib.sha256(open(data,'rb').read()).hexdigest()
            if name in hashes:assert hashes[name]==digest
            hashes[name]=digest
            samples[name].append(stats[name])
    for name,(one,two) in samples.items():
        assert [r[:4] for r in one]==[r[:4] for r in two]
        stats[name]=[a[:4]+[(float(a[4])+float(b[4]))/2] for a,b in zip(one,two)]
    comparisons=[]
    for a,b in zip(stats['reuse'],stats[variant]):
        assert a[:4]==b[:4]
        comparisons.append(dict(M=int(a[0]),K=int(a[1]),columns=int(a[2]),outputs=int(a[3]),
            control_us=float(a[4]),trial_us=float(b[4]),ratio=round(float(a[4])/float(b[4]),3)))
    result=dict(config=cfg,samples=samples,binaries=binaries,passed=False,tiles=comparisons,sha256=hashes,exact=len(set(hashes.values()))==1)
    print(d,result,flush=True)
    d.mkdir()
    (d/'config.json').write_text(json.dumps(cfg))
    (d/'result.json').write_text(json.dumps(result,indent=2))
    (d/'restored').touch()
    subprocess.run([sys.executable,P/'share.py',d.name],check=True)
if __name__=='__main__':
    if '--pf' in sys.argv:
        lead=int(sys.argv[sys.argv.index('--pf')+1])
        assert lead in (1,2,4)
        run('pf'+str(lead))
    else:run('skinny_gate' if '--gate' in sys.argv else 'skinny')

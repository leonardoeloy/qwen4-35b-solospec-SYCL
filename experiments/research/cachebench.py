from agentbench import *
def paired(port,path):
    with path.open('x') as f:
        for i in range(3):
            for j,k in enumerate(cases):
                for reuse in ([False,True] if (i+j)%2==0 else [True,False]):
                    if port==18080:
                        import search
                        if not search.idle():raise RuntimeError('Production busy')
                    r=run_one(port,k,reuse=reuse,final=True)
                    print(json.dumps(dict(r=i,reuse=reuse,**r)),file=f,flush=True)
if __name__=='__main__':paired(18080,P/'agent-paired.jsonl')

def summarize(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    assert len(rows)==18 and {(r['case'],r['r'],r['reuse']) for r in rows}=={(n,i,b) for n in cases for i in range(3) for b in (False,True)}
    out={}
    for k in cases:
        modes={}
        for reuse in (False,True):
            rr=[r for r in rows if r['case']==k and r['reuse']==reuse]
            count=sum(r['ok'] for r in rr)
            if not all('second' in r for r in rr):
                modes[str(reuse)]=dict(correct=count)
                continue
            def med(fn):return round(statistics.median(fn(r) for r in rr),3)
            assert all(r['first']['timings']['cache_n']==0 for r in rr)
            cache=[r['second']['timings']['cache_n'] for r in rr]
            assert all((n>0)==reuse for n in cache)
            modes[str(reuse)]=dict(correct=count,cache_n=cache,wall_ms=med(lambda r:r['wall']*1000),
                second_ms=med(lambda r:r['second']['wall']*1000),
                second_prompt_ms=med(lambda r:r['second']['timings']['prompt_ms']),
                first_ms=med(lambda r:r['first']['wall']*1000),
                tps=med(lambda r:1000*sum(r[x]['timings']['predicted_n'] for x in ('first','second'))/sum(r[x]['timings']['predicted_ms'] for x in ('first','second'))))
        out[k]=modes
    return out

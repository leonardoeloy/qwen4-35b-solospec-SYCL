"""Repeated two-turn tests. No real tools or external actions."""
from agentbench import run_one, cases, json, statistics
from q4bench import P, infer
import random

def run(port,path,reps=5):
    infer(port,'List the first ten primes.',32)
    with path.open('x') as f:
        for i in range(reps):
            pairs=[(name,fixed) for name in cases for fixed in (False,True)]
            random.Random(718+i).shuffle(pairs)
            for name,fixed in pairs:
                result=run_one(port,name,stable_id=fixed)
                print(json.dumps(dict(result,r=i,fixed=fixed)),file=f,flush=True)

def report(path,reps=5):
    rows=list(map(json.loads,path.read_text().splitlines()))
    assert len(rows)==len(cases)*reps*2
    assert {(x['case'],x['fixed'],x['r']) for x in rows}=={(k,f,i) for k in cases for f in (True,False) for i in range(reps)}
    out={}
    for fixed in (False,True):
        arm=[x for x in rows if x['fixed']==fixed]
        scores={}
        for name in cases:
            group=[x for x in arm if x['case']==name]
            lengths=[x['second']['timings']['prompt_n'] for x in group if 'second' in x]
            scores[name]=dict(passed=sum(x['ok'] for x in group),
                extra_calls=sum(x.get('second',{}).get('reason')=='tool_calls' for x in group),
                prompt_lengths=sorted(set(lengths)),
                median_wall_ms=round(1000*statistics.median(x['wall'] for x in group),1) if all(x['ok'] for x in group) else None)
        out['fixed' if fixed else 'original']=dict(passed=sum(x['ok'] for x in arm),n=len(arm),cases=scores)
    return out

if __name__=='__main__':
    from search import idle
    assert idle()
    path=P/'stability-base.jsonl'
    run(18080,path)
    print(report(path))

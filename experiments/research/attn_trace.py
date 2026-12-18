"""Compare only the common prefix of two serial, synchronized GPU traces."""
import re,json
def parse(trace):
    events=[list(v) for v in re.findall(r'q4_attn (\d+) (\d+) (\d+) ([a-f0-9]+) ([a-f0-9]+) ([a-f0-9]+)',trace)]
    if len(events)<10:raise RuntimeError('missing attention trace')
    return events

def compare(left,right):
    fields=('device','tokens','cells','mask','query','output')
    for i,(a,b) in enumerate(zip(left,right)):
        if a!=b:
            return dict(equal=i,fields=[name for name,x,y in zip(fields,a,b) if x!=y],control=a,trial=b)
    return dict(equal=min(len(left),len(right)),fields=['length'] if len(left)!=len(right) else [])

def capture(port,d,reference):
    from q4bench import P,infer,prompts
    from agentbench import run as agent_run
    infer(port,'List the first ten primes.',32,timeout=175)
    agent_run(port,d/'agent.jsonl')
    infer(port,'List the first ten primes.',32)
    infer(port,prompts(False)['code'])
    (d/'armed').touch()
    r=infer(port,prompts(False)['prose'],48,timeout=170)
    events=parse((d/'server.log').read_text())
    (d/'attention.json').write_text(json.dumps(events))
    baseline=next(x for x in map(json.loads,(P/'base.jsonl').read_text().splitlines()) if x['case']=='prose')
    out=dict(events=len(events),tokens=r['ids'],exact=r['ids']==baseline['ids'][:48])
    norms=re.findall(r'q4_norm (\S+) (\d+) (\d+) ([a-f0-9]+) ([a-f0-9]+)',(d/'server.log').read_text())
    (d/'norms.json').write_text(json.dumps(norms))
    out['norms']=len(norms)
    if reference:
        other=P/'trials'/reference
        prev=json.loads((other/'norms.json').read_text())
        out['first_norm_diff']=next(((i,a,b) for i,(a,b) in enumerate(zip(prev,norms)) if a!=list(b)),None)
        out['diff']=compare(json.loads((other/'attention.json').read_text()),events)
        ids=json.loads((other/'result.json').read_text())['attention']['tokens']
        out['token_diff']=next((i for i,(x,y) in enumerate(zip(ids,r['ids']),1) if x!=y),None)
    return out

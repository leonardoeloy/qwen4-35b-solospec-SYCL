"""Localize prefill instability in identical uncached requests."""
from q4bench import P,infer,json,urllib,model
from collections import Counter

def compare(samples):
    if len(samples)<2 or min(map(len,samples))<500:raise ValueError('missing prefill nodes')
    for i,rows in enumerate(zip(*samples)):
        parts=[line.split(maxsplit=5) for line in rows]
        if len({tuple(x[:4]) for x in parts})!=1:raise ValueError(f'graph mismatch {i}')
        if len({x[4] for x in parts})>1:
            return dict(first=i,op=parts[0][1],node=rows[0],hashes=[x[4] for x in parts],
                        previous=samples[0][max(0,i-5):i])
    if len(set(map(len,samples)))!=1:raise ValueError('graph lengths differ')
    return dict(first=None)

def capture(port,d):
    lines=(P/'trials/d9668165749a/inputs.tsv').read_text().splitlines()
    prompts={tuple(map(int,l.split())) for l in lines if len(l.split())==455}
    assert len(prompts)==1
    ids=list(prompts.pop())
    infer(port,'List the first ten primes.',32,timeout=175)
    body=dict(model=model,prompt=ids,n_predict=1,temperature=0,min_p=.05,cache_prompt=False,return_tokens=True,seed=731)
    req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
    samples=[]
    with (d/'nodes.tsv').open() as trace,(d/'stop.tsv').open() as scores:
        scores.seek(0,2)
        (d/'trace_on').touch()
        logits=[]
        for i in range(3):
            with urllib.request.urlopen(req,timeout=60) as res:r=json.load(res)
            assert r['timings']['cache_n']==0 and r['timings']['prompt_n']==len(ids)
            samples.append([l.strip() for l in trace.readlines() if not l.startswith('graph ')])
            logits.append(scores.readlines()[0].split()[3])
    return dict(nodes=list(map(len,samples)),logits=logits,**compare(samples))

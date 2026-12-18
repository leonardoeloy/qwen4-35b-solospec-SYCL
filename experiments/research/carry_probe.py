"""Synthetic-only crossed predecessor, reset and draft-policy diagnostic."""
from q4bench import infer,prompts,P,json
from hashlib import sha256
import re
from draft_calibration import blocks

def config():
    def digest(*files):return sha256(b''.join((P/f).read_bytes() for f in files)).hexdigest()
    return dict(json.loads((P/'trials/cc2733dcd4a0/config.json').read_text()),
                carry_probe=digest('carry_probe.py'),ladder=digest('build/carry/libllama-common.so.1'),
                stop_probe=digest('build/stop_trace.so','stop_trace.py'))

def mismatch(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)

def capture(port,d):
    mode=d/'mode'
    tasks=prompts(False)
    gold={r['case']:r['ids'] for r in map(json.loads,(P/'base.jsonl').read_text().splitlines())}
    rows=[]
    def request(task,flags,n):
        mode.write_text(str(flags))
        logs=[d/f for f in ('server.log','ranks.txt','stop.tsv')]
        starts=[p.stat().st_size for p in logs]
        r=infer(port,tasks[task],n)
        trace,ranks,logits=[p.read_bytes()[s:].decode() for p,s in zip(logs,starts)]
        prior=re.findall(r'q4_carry mode=(\d+) prior=(\d+)',trace)
        if len(prior)!=1 or int(prior[0][0])!=flags or r['timings'].get('cache_n',0):
            raise ValueError('missing fresh request marker '+str(prior))
        ids=r['ids']
        rounds=list(blocks(ranks.splitlines(),ids))
        samples=[line.split() for line in logits.splitlines()]
        if [int(x[1]) for x in samples[:len(ids)]]!=ids:raise ValueError('sampler misalignment')
        focus=12 if task=='prose' else 117
        first=mismatch(ids,gold[task])
        return dict(flags=flags,prior=prior[0][1],draft=rounds[0][2][0][0],first=first,
            rounds=len(rounds),early=[len(x[2]) for x in rounds[:7]],
            target=samples[focus][1:5],opening=samples[0][1:5],n=len(ids))
    for rep in range(2):
        for test in (range(8) if rep==0 else reversed(range(8))):
            mode.write_text('2')
            infer(port,'List the first ten primes.',32)
            code=request('code',2+(test>>2),256)
            prose=request('prose',test%4,48)
            rows.append(dict(rep=rep,test=test,code=code,prose=prose))
            with (d/'pairs.jsonl').open('a') as f:print(json.dumps(rows[-1]),file=f)
    return rows

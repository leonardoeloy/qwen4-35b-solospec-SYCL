"""Estimate value of extending a 3-token draft to 7. Fixed-prefix diagnostic only."""
import json,math,sys
from pathlib import Path
from fit_rerank import fit

def features(rows):
    if len(rows)<3:raise ValueError('need three proposals')
    x=[1.]
    for opts in rows[:3]:
        t,p=opts[0]
        q=opts[1][1] if len(opts)>1 else 0.
        if not 0<=q<=p<=1:raise ValueError('invalid probability')
        x.extend([p,p-q,min(9.,math.log(max(p,1e-8)/max(q,1e-8))),float(t<256),float(t<4096)])
    return x+[math.prod(opts[0][1] for opts in rows[:3])]

def expectation(x,w):
    return sum(1/(1+math.exp(-sum(a*b for a,b in zip(x,v)))) for v in w)

def evaluate(data,w,cost):
    def score(chosen):
        short=sum(min(a,3)+1 for x,a in data)
        more=sum(max(0,a-3) for (x,a),yes in zip(data,chosen) if yes)
        time=1+(cost-1)*sum(chosen)/len(data)
        return dict(extended=sum(chosen),extra=more,relative_rate=round((1+more/short)/time,5))
    per_round=sum(min(3,a)+1 for _,a in data)/len(data)
    return dict(rounds=len(data),tokens_per_short=round(per_round,4),
        fixed=score([True]*len(data)),oracle=score([a>3 for _,a in data]),
        policies={str(cut):score([expectation(x,w)>cut for x,a in data])
                  for cut in (0.5,1,1.5,2,2.5,3,3.5)})

def run(d):
    raw=json.loads((d/'result.json').read_text())['opportunity']
    times=raw['round_ms']
    data=list(map(json.loads,(d/'extensions.ndjson').read_text().splitlines()))
    if [x['split'] for x in data]!=['train']*16+['validation']*8:raise ValueError('bad split')
    rows={s:[(features(opts),a) for t in data if t['split']==s for _,a,opts in t['rounds']]
        for s in ('train','validation')}
    for s,items in rows.items():
        if [sum(a==i for _,a in items) for i in range(8)]!=raw['histograms'][s]:raise ValueError('wrong counts')
    w=[fit((x,1 if a>=n else -1) for x,a in rows['train']) for n in range(4,8)]
    out=dict(weights=w)
    for s,items in rows.items():out[s]=evaluate(items,w,times['8']/times['4'])
    cut=max(out['train']['policies'],key=lambda k:out['train']['policies'][k]['relative_rate'])
    out['training_cut']=cut
    out['held_out']=out['validation']['policies'][cut]
    return out
if __name__=='__main__':
    d=Path(sys.argv[1])
    print(json.dumps(run(d),indent=2))

"""Fit a request-local top-two MTP correction on independent synthetic examples."""
import json,math,sys
from pathlib import Path

def features(prefix,options,step,prior):
    def token(t):
        matches=[i for i,v in enumerate(prefix) if v==t]
        longest=0
        for i in matches:
            k=0
            while k<min(i,5) and prefix[i-1-k]==prefix[-1-k]:k+=1
            longest=max(longest,k)
        return [t<256,t<1024,t<4096,t<16384,t<65536,
                min(4,len(matches)),bool(matches),bool(matches and matches[-1]>=len(prefix)-16),
                longest>0,longest>1,longest>2,
                int(bool(matches and matches[-1]==len(prefix)-1)),prior.get(t,0)]
    (a,p),(b,q)=options[:2]
    margin=min(6,math.log(max(p,1e-8)/max(q,1e-8)))
    return [1,margin,step==0,step==1,p+q,options[2][1] if len(options)>2 else 0,
            *[x-y for x,y in zip(token(a),token(b))]]

def samples(data):
    for sample in data:
        ids=sample['ids']
        for pos,accepted,rows in sample['rounds']:
            prior={}
            for step,opts in enumerate(rows[:accepted+1]):
                if len(opts)>=2:
                    t=ids[pos+step+1]
                    yield features(ids[:pos+step+1][-128:],opts,step,prior),(
                        1 if t==opts[0][0] else -1 if t==opts[1][0] else 0)
                prior=dict(opts)

def fit(rows):
    import numpy as np
    x,y=zip(*[(x,y>0) for x,y in rows if y])
    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)
    w=np.zeros(x.shape[1])
    for _ in range(16):
        prob=1/(1+np.exp(-x@w))
        h=x.T@(x*(prob*(1-prob))[:,None])+8*np.eye(len(w))
        w-=np.linalg.solve(h,x.T@(prob-y)+8*w)
    return w.tolist()

def score(data,w):
    rows=list(samples(data))
    swapped=[y for x,y in rows if sum(a*b for a,b in zip(x,w))<0]
    return dict(positions=len(rows),top_one=sum(y==1 for _,y in rows),
                second=sum(y==-1 for _,y in rows),changes=len(swapped),
                gained=swapped.count(-1),lost=swapped.count(1),net=-sum(swapped))

def train(d):
    data=list(map(json.loads,(d/'calibration.ndjson').read_text().splitlines()))
    train=[r for r in data if r['split']=='train']
    validation=[r for r in data if r['split']=='validation']
    if (len(train),len(validation))!=(16,8):raise ValueError('incomplete calibration')
    weights=fit(samples(train))
    result=dict(weights=weights,train=score(train,weights),validation=score(validation,weights),
                per_prompt=[score([x],weights)['net'] for x in validation])
    (d/'rerank.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':print(train(Path(sys.argv[1])))

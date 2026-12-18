"""Predict a useful next MTP step. Fit only on independent synthetic calibration."""
from pathlib import Path
import json, math
from fit_rerank import fit

P=Path(__file__).resolve().parent

def features(rows,n):
    options=rows[n-1]
    t,p=options[0]
    q=options[1][1] if len(options)>1 else 0.
    return [1,p,math.prod(opts[0][1] for opts in rows[:n]),p-q,p+q,
            min(6.,math.log(max(p,1e-8)/max(q,1e-8))),t<256,t<1024,t<4096,t<16384,t<65536]

def estimate(w,rows,n):
    logit=sum(x*y for x,y in zip(features(rows,n),w[n-1]))
    return 1/(1+math.exp(-logit))

def simulate(w,data,threshold):
    stops=[0,0]
    lost=saved=0
    for _,a,rows in data:
        for n in (2,):
            if len(rows)>n and estimate(w,rows,n)<threshold:
                stops[n-1]+=1
                lost+=max(0,a-n)
                saved+=len(rows)-n
                break
    return dict(stops=stops,lost=lost,saved=saved)

def train():
    data=list(map(json.loads,(P/'trials/b7c23655b962/calibration.ndjson').read_text().splitlines()))
    if [sum(x['split']==s for x in data) for s in ('train','validation')]!=[16,8]:
        raise ValueError('incomplete independent data')
    def rounds(s):
        return [r for x in data if x['split']==s for r in x['rounds']]
    train,valid=map(rounds,('train','validation'))
    w=[fit((features(rows,n),1 if a>n else -1) for _,a,rows in train if len(rows)>n)
       for n in (1,2)]
    return dict(weights=w,training=len(train),validation=len(valid),
                replay={str(t):simulate(w,valid,t) for t in (.08,.10,.12,.14,.16,.18,.20,.25)})

def apply(patch,out):
    model=train()
    (out/'stop.json').write_text(json.dumps(model,indent=2))
    weights=json.dumps(model['weights']).replace('[','{').replace(']','}')
    patch('                    if (length < 3 && survival[seq_id]<early) stop = true;',r"""
                    if (length == 2) {
                        static constexpr double w[2][11]=WEIGHTS;
                        const double p=probability,q=cur_p->size>1?cur_p->data[1].p:0.;
                        const int t=cur_p->data[0].id;
                        const double f[]={1,p,survival[seq_id],p-q,p+q,
                            std::min(6.,std::log(std::max(p,1e-8)/std::max(q,1e-8))),
                            double(t<256),double(t<1024),double(t<4096),double(t<16384),double(t<65536)};
                        double z=0;
                        for(int k=0;k<11;k++)z+=w[length-1][k]*f[k];
                        if(1./(1.+std::exp(-z))<early)stop=true;
                        static bool observed=false;
                        if(!observed){std::fprintf(stderr,"q4_learned_stop threshold=%.3f\n",early);observed=true;}
                    }""".replace('WEIGHTS',weights))

if __name__=='__main__':print(train()['replay'])


def observed(d):
    """Align the final 15 generation requests with the repeat manifest."""
    import re
    from statistics import median
    rows=list(map(json.loads,(d/'repeat.jsonl').read_text().splitlines()))
    sections=(d/'server.log').read_text().split('launch_slot_:')[1:]
    if len(rows)!=15 or len(sections)<len(rows):
        raise ValueError('incomplete repeat')
    out={}
    for r,section in zip(rows,sections[-len(rows):]):
        rounds=[(int(i),int(j)) for i,j in re.findall(r'q4_verified (\d+) (\d+)',section)]
        if not rounds or any(i<j for i,j in rounds):
            raise ValueError('invalid round')
        out.setdefault(r['case'],[]).append(dict(
            rounds=len(rounds),short=sum(i==2 for i,j in rounds),
            discarded=sum(i-j for i,j in rounds),accepted=sum(j for i,j in rounds)))
    if len(out)!=5 or any(len(v)!=3 for v in out.values()):raise ValueError('missing requests')
    return {k:{metric:median(t[metric] for t in v) for metric in v[0]} for k,v in out.items()}

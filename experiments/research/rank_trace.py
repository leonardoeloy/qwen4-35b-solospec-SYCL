"""Conditional draft rank at first mismatch. Never run on live traffic."""
from collections import Counter
from q4bench import infer,prompts,P
import json

def analyze(lines,ids):
    groups=[]
    for line in lines:
        a,b,k,*choices=line.split()
        pos,id_last,step=int(a),int(b),int(k)
        if step==1: groups.append((pos,id_last,[]))
        if not groups or groups[-1][:2]!=(pos,id_last) or step!=len(groups[-1][2])+1:
            raise ValueError('incomplete rank trace')
        groups[-1][2].append([int(x.split(':')[0]) for x in choices])
    if len(groups)<2:raise ValueError('too few draft blocks')
    origin=groups[0][0]
    ranks=Counter()
    positions=Counter()
    hits=Counter()
    full=0
    for (p,seed,choices),(q,correction,_) in zip(groups,groups[1:]):
        i=p-origin
        n=q-p-1
        if not 0<=n<=len(choices) or ids[i]!=seed or ids[q-origin]!=correction:
            raise ValueError('trace alignment')
        if ids[i+1:i+n+1]!=[c[0] for c in choices[:n]]:
            raise ValueError('accepted prefix mismatch')
        if n==len(choices):
            full+=1
            continue
        row=choices[n]
        rank=row.index(correction)+1 if correction in row else 0
        if rank==1:raise ValueError('greedy mismatch at rank 1')
        ranks[rank]+=1
        positions[n+1]+=1
        for width in (2,4,8):
            if 1<rank<=width:hits[width]+=1
    rounds=len(groups)-1
    emitted=groups[-1][0]-origin
    return dict(rounds=rounds,emitted=emitted,full=full,rejected=rounds-full,
                rank=dict(ranks),position=dict(positions),hits=dict(hits),
                observed=round(emitted/rounds,3),
                single_leaf_credit={w:round((emitted+hits[w])/rounds,3) for w in (2,4,8)})

def capture(port,d):
    path=d/'ranks.txt'
    infer(port,'List the first ten primes.',32)
    base={r['case']:r['ids'] for r in map(json.loads,(P/'base.jsonl').read_text().splitlines()) if r['r']==0}
    results={}
    with path.open() as trace:
        trace.seek(0,2)
        for name,task in prompts(False).items():
            out=infer(port,task)
            rows=trace.readlines()
            results[name]=dict(analyze(rows,out['ids']),exact=out['ids']==base[name])
    return results

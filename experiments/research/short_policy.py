"""One-round counterfactual. No speed extrapolation or rollout across changed histories."""
import json, math
from q4bench import P

def summarize(groups,cutoff):
    stops=saved=lost=0
    for (a,probs),(b,_) in zip(groups,groups[1:]):
        accepted=b-a-1
        if not 0<=accepted<=len(probs):
            raise ValueError('bad draft alignment')
        for n in range(1,min(3,len(probs))):
            if math.prod(probs[:n])<cutoff:
                stops+=1
                saved+=len(probs)-n
                lost+=max(0,accepted-n)
                break
    return dict(stops=stops,saved=saved,lost=lost)

def replay(cutoff):
    d=P/'trials/eb57ee5e36b7'
    sizes=json.loads((d/'result.json').read_text())['draft_ranks']
    groups=[]
    for line in (d/'ranks.txt').read_text().splitlines():
        pos,_,step,p,*_=line.split()
        if step=='1':groups.append((int(pos),[]))
        if groups[-1][0]!=int(pos) or len(groups[-1][1])+1!=int(step):
            raise ValueError('bad draft step')
        groups[-1][1].append(float(p.split(':')[1]))
    # The warmup precedes all scored requests. Exclude it and all final rounds.
    out={}
    for name,row in reversed(list(sizes.items())):
        length=row['rounds']+1
        sample=groups[-length:]
        if len(sample)!=length or sample[-1][0]-sample[0][0]!=row['emitted']:
            raise ValueError('bad request boundary')
        out[name]=summarize(sample,cutoff)
        del groups[-length:]
    return out
if __name__=='__main__':
    for c in (.25,.30,.35,.45,.55):print(c,replay(c))

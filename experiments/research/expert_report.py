from collections import defaultdict
from statistics import median
import hashlib,json
from q4bench import P,infer,prompts

def digest():
    return hashlib.sha256((P/'expert_report.py').read_bytes()).hexdigest()

def summarize(lines):
    groups=defaultdict(list)
    block=[]
    for line in lines:
        quota,width,layer,local,join=map(int,line.split())
        if layer!=len(block) or (block and pair!=(quota,width)) or min(local,join)<0:
            raise ValueError('invalid hardware interval block')
        pair=quota,width
        block.append((local,join))
        if len(block)==40:
            groups[pair].append(block)
            block=[]
    if block:raise ValueError('truncated block')
    result={}
    for (quota,width),blocks in groups.items():
        if len(blocks)<4:continue
        components=[round(median(sum(row[i] for row in b) for b in blocks)/1e6,4) for i in range(2)]
        waits=[round(median(b[i][1] for b in blocks)/1e3,2) for i in range(40)]
        result.setdefault(quota,{})[width]=dict(rounds=len(blocks),primary_ms=components[0],
            barrier_ms=components[1],by_layer_us=waits)
    return result

def capture(port,d):
    tasks=prompts(False)
    ref={x['case']:x['ids'] for x in map(json.loads,(P/'trials/f656a21a105e/screen.jsonl').read_text().splitlines())}
    control=d/'share.txt'
    quotas=[40,45,50,55,60]
    runs={q:defaultdict(list) for q in quotas}
    mismatches=[]
    def compare(q,name,r,n,traced):
        actual=r['ids']
        expected=ref[name][:n]
        if actual!=expected:
            k=next((k for k,(a,b) in enumerate(zip(actual,expected)) if a!=b),min(len(actual),len(expected)))
            mismatches.append(dict(quota=q,case=name,traced=traced,index=k,
                                   expected=expected[k:k+1],actual=actual[k:k+1]))
            return False
        return True
    for q in quotas:
        control.write_text(str(q))
        for name in ('prose','copy'):
            r=infer(port,tasks[name],96)
            compare(q,name,r,96,True)
    for q in quotas+quotas[::-1]:
        # Negative sign selects the same quota with no timestamp submissions.
        control.write_text(str(-q))
        for name in ('prose','code','copy'):
            r=infer(port,tasks[name],128)
            if not compare(q,name,r,128,False):continue
            runs[q][name].append(round(r['timings']['predicted_per_second'],3))
    telemetry=summarize((d/'waits.tsv').read_text().splitlines())
    if any(4 not in telemetry.get(q,{}) for q in quotas):raise ValueError('missing four-row intervals')
    bad={m['quota'] for m in mismatches}
    return dict(timing={q:v for q,v in runs.items() if q not in bad},telemetry=telemetry,
                exact=not mismatches,mismatches=mismatches)

"""Attribute host intervals between successive llama_process entries without synchronizing."""
from collections import Counter
from statistics import median
from q4bench import infer,prompts,json,P

def analyze(rows):
    if not rows or any(rc or end<start for ctx,n,start,end,rc in rows):
        raise ValueError('missing or failed llama_process call')
    draft_ids={ctx for ctx,count in Counter(ctx for ctx,n,*_ in rows if n==1).items() if count>=5}
    if len(draft_ids)!=1:raise ValueError('ambiguous draft context')
    draft=draft_ids.pop()
    targets=[i for i,(ctx,n,*_) in enumerate(rows) if ctx!=draft and 2<=n<=12]
    samples=[]
    for i,j in zip(targets,targets[1:]):
        calls=rows[i:j]
        if len(calls)<2 or any(c[0]!=draft for c in calls[1:]):continue
        stages=Counter()
        for k,(ctx,n,a,b,rc) in enumerate(calls,i):
            if rows[k+1][2]<b:raise ValueError('overlapping calls')
            name='target' if ctx!=draft else 'draft' if n==1 else 'state'
            stages[name]+=(rows[k+1][2]-a)/1e6
            stages[name+'_inside']+=(b-a)/1e6
        stages['round']=(rows[j][2]-rows[i][2])/1e6
        stages['width']=calls[0][1]
        samples.append(stages)
    if len(samples)<5:raise ValueError('too few complete rounds')
    by_width={}
    for width in sorted({s['width'] for s in samples}):
        group=[s for s in samples if s['width']==width]
        by_width[width]=dict(rounds=len(group),median_ms={
            stage:round(median(s[stage] for s in group),4)
            for stage in ('target','draft','state','round')})
    return dict(rounds=len(samples),by_width=by_width,mean_ms={key:round(sum(s[key] for s in samples)/len(samples),4)
        for key in ('target','draft','state','round','target_inside','draft_inside','state_inside')})

def capture(port,d):
    infer(port,'List the first ten primes.',32,timeout=175)
    path=d/'process.tsv'
    baseline={r['case']:r for r in map(json.loads,(P/'base.jsonl').read_text().splitlines()) if r['r']==0}
    result={}
    for name,prompt in prompts(False).items():
        offset=path.stat().st_size
        r=infer(port,prompt)
        with path.open() as f:
            f.seek(offset)
            rows=[list(map(int,l.split())) for l in f]
        result[name]=dict(offset=offset,calls=len(rows),same=r['ids']==baseline[name]['ids'],
                          tps=r['timings']['predicted_per_second'],**analyze(rows))
    return result

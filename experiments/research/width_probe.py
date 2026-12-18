"""Measure call-to-call verifier budgets. No sample is eligible for ranking."""
from q4bench import infer,prompts,P
import json,statistics

def intervals(rows,n):
    if any(row[-1] for row in rows):raise ValueError('failed forward pass')
    # Drop prompt and first verify call, and any clipped final width.
    return [(b[2]-a[2])/1e6 for a,b in zip(rows[2:],rows[3:])
            if a[:2]==b[:2]==[0,n]]

def capture(port,d):
    infer(port,'List the first ten primes.',24,timeout=175)
    path=d/'process.tsv'
    ref=list(map(json.loads,(P/'base.jsonl').read_text().splitlines()))
    out={}
    for span in (3,11,7,15,31):
        stats={}
        for i,(name,prompt) in enumerate(prompts(False).items()):
            base=[x for x in ref if x['case']==name]
            tokens=base[0]['ids']
            (d/'proposal').write_text(' '.join(map(str,[span*10+i,span,*tokens])))
            start=path.stat().st_size
            response=infer(port,prompt,min(128,len(tokens)))
            with path.open() as f:
                f.seek(start)
                rows=[list(map(int,l.split())) for l in f]
            samples=intervals(rows,span+1)
            t=response['timings']
            stats[name]=dict(samples=len(samples),accepted=t.get('draft_n_accepted',0),
                drafted=t.get('draft_n',0),same=tokens[:len(response['ids'])]==response['ids'])
            if samples:
                ms=statistics.median(samples)
                target=4*statistics.median(x['timings']['predicted_per_second'] for x in base)
                stats[name].update(median_ms=round(ms,3),ideal_tps=round((span+1)*1000/ms,2),
                    needed_tokens=round(target*ms/1000,2),target_tps=round(target,2))
        out[span+1]=stats
    if not any(v['samples']>=3 for v in out[4].values()):raise RuntimeError('no width-4 verifier sample')
    return out

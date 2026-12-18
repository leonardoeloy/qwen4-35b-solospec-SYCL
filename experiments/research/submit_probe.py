"""Measure sensitivity to extra CPU work without GPU barriers."""
from hashlib import sha256
from statistics import median
from q4bench import P,infer,prompts,json


def config():
    return dict(json.loads((P/'trials/cc2733dcd4a0/config.json').read_text()),
                submit_probe=sha256((P/'build/submit.so').read_bytes()+(P/'submit_probe.py').read_bytes()).hexdigest())


def analyze(rows,us):
    from clock_report import analyze as timeline
    timeline([r[:5] for r in rows])
    draft=next(r[0] for r in rows if r[1]==1 and sum(x[0]==r[0] and x[1]==1 for x in rows)>=5)
    if any(r[7] for r in rows if r[0]==draft):raise ValueError('draft delay detected')
    targets=[i for i,r in enumerate(rows) if r[1]==4 and r[0]!=draft]
    samples=[]
    for i in targets:
        ctx,n,start,end,rc,cpu,hits,spent=rows[i]
        if hits!=40 or spent<us*40000 or (not us and spent) or spent>end-start:
            raise ValueError(f'invalid dispatch injection {hits} {spent} {us}')
        if i+1<len(rows) and rows[i+1][0]!=ctx:
            samples.append(((rows[i+1][2]-start)/1e6,cpu/1e6,spent/1e6))
    if len(samples)<8:raise ValueError(f'insufficient four-row samples {len(samples)}')
    return dict(rounds=len(samples),**{k:round(median(v),5) for k,v in
                zip(('target_ms','thread_ms','spin_ms'),zip(*samples))})


def summarize(samples):
    by_delay={us:[s for s in samples if s['us']==us] for us in (0,25,50,100)}
    stats={}
    for us,group in by_delay.items():
        if len(group)<2:raise ValueError('missing repeat')
        stats[us]={k:round(median(s[k] for s in group),5)
                   for k in ('target_ms','thread_ms','spin_ms','wall_ms')}
        if us:
            stats[us]['exposed_fraction']=round((stats[us]['target_ms']-stats[0]['target_ms'])/stats[us]['spin_ms'],3)
    return dict(stats=stats,exact=all(s['exact'] for s in samples),samples=samples)


def capture(port,d):
    from agentbench import run,evaluate
    run(port,d/'agent.jsonl')
    agent=evaluate(P/'agent-base.jsonl',d/'agent.jsonl')
    gold={x['case']:x['ids'] for x in map(json.loads,(P/'base.jsonl').read_text().splitlines())}
    for kind in ('code','prose'):infer(port,prompts(False)[kind],128)
    if 'q4_draft 2 ' not in (d/'server.log').read_text():
        from draft_calibration import validation
        infer(port,validation[0],256)
    path=d/'cpu.tsv'
    delay=d/'delay'
    data={'code':[],'prose':[]}
    try:
        for us in (0,25,50,100,0,100,50,25,0):
            delay.write_text(str(us))
            for kind,group in data.items():
                begin=path.stat().st_size
                r=infer(port,prompts(False)[kind],128)
                rows=[list(map(int,l.split())) for l in path.read_bytes()[begin:].splitlines()]
                group.append(dict(us=us,wall_ms=round(r['wall']*1000,3),
                                  exact=r['ids']==gold[kind][:128],**analyze(rows,us)))
    finally:delay.unlink(missing_ok=True)
    return dict(agent_ok=agent['ok'],**{k:summarize(v) for k,v in data.items()})

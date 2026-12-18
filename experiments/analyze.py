import json, pathlib,statistics
def read(mode):
    base=pathlib.Path('results/v2-'+mode)
    rows=list(map(json.loads,base.with_suffix('.jsonl').read_text().splitlines()))
    ids=[[t for r in rows if r['sample']==i for t in r['ids']] for i in range(4)]
    times=[float(l.split()[-1]) for l in base.with_suffix('.log').read_text().splitlines() if l.startswith('DECODE ')]
    assert len(times)==4 and all(len(s)==8 for s in ids)
    return ids,dict(rounds=len(rows),committed=32/len(rows),ms=times,warm_median_ms=statistics.median(times[1:]))
for mode in ['ar','adapted','carry','sampled-ar','sampled']:
    ids,stats=read(mode)
    ref=read('sampled-ar' if mode.startswith('sampled') else 'ar')[0]
    stats['matches']=[sum(a==b for a,b in zip(x,y)) for x,y in zip(ids,ref)]
    print(json.dumps(dict(mode=mode,**stats)))

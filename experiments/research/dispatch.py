"""Collect command list counts in private, instrumented single-stream workers."""
from q4bench import infer, prompts, P, json
from collections import Counter
import statistics

def capture(port,d):
    infer(port,'List the first ten primes.',32,timeout=90)
    path=d/'dispatch.tsv'
    offset=path.stat().st_size
    response=infer(port,prompts(False)['prose'],64)
    with path.open() as f:
        f.seek(offset)
        rows=[tuple(map(int,line.split())) for line in f]
    byctx=Counter(r[0] for r in rows if r[1]==1)
    if not byctx:raise ValueError('missing draft context')
    draft=byctx.most_common(1)[0][0]
    targets=[r[2:] for r in rows if r[0]!=draft and r[1]==4]
    if len(targets)<5:raise ValueError('insufficient verifier calls')
    names=['regular','immediate','copies_regular0','copies_immediate0','copies_regular_other',
           'copies_immediate_other','submitted_lists']
    med=dict(zip(names,map(statistics.median,zip(*targets))))
    if med['immediate']+med['regular']<100 and med['submitted_lists']==0:
        raise ValueError('no measurable Level Zero launches')
    base=next(r for r in map(json.loads,(P/'base.jsonl').read_text().splitlines()) if r['case']=='prose')
    return dict(calls=len(targets),median=med,exact=response['ids']==base['ids'][:64])

def compare(a,d,execute):
    report=dict(config=a,passed=False,dispatch={})
    modes=('default',) if a.get('route_pack') else ('default','deferred','compute_copy')
    for mode in modes:
        path=d/mode
        path.mkdir()
        cfg=dict(a,dispatch_arm=mode)
        if mode!='default':cfg['submission']=mode
        try:
            report['dispatch'][mode]=execute(cfg,path)['counts']
            if a.get('graph_inputs'):report['inputs']=shared_inputs(path/'inputs.txt')
        except Exception as exc:
            report['error']=mode+' '+str(exc)
            break
    return report

def shared_inputs(path):
    if not path.exists():return dict(error='No four-row target graph captured')
    rows=[line.split(maxsplit=8) for line in path.read_text().splitlines()]
    eligible=[r for r in rows if r[1]=='MUL_MAT' and r[6]=='4' and r[7].lower().startswith(('q','iq')) and r[4]!='0']
    groups=Counter(r[4] for r in eligible)
    adjacent=sum(a[4]==b[4] and int(b[0])==int(a[0])+1 for a,b in zip(eligible,eligible[1:]))
    return dict(nodes=len(rows),quantized_matmuls=len(eligible),shared_groups=sum(k>1 for k in groups.values()),
                extra_uses=sum(k-1 for k in groups.values()),adjacent=adjacent)

"""Recompute acceptance and matched warm ratios from raw trial records."""
from q4bench import P,score,json,sys
from draft_stats import report
d=P/'trials'/sys.argv[1]
r=json.loads((d/'result.json').read_text())
a=r['config']
assert a.get('survival') and a.get('head_q4') and a.get('compact')
assert r['context']==131072 and r['compact_active']
for phase in ('screen','repeat','hold'):
    if (d/(phase+'.jsonl')).exists():
        stats=score(P/('hold.jsonl' if phase=='hold' else 'base.jsonl'),d/(phase+'.jsonl'),1 if phase=='screen' else 3)
        assert stats==r['score' if phase=='screen' else phase]
        print(phase,'exact',stats['parity'],'minimum',round(stats['floor'],4),'geometric decode',round(stats['geomean'],4))
if 'repeat' in r:
    for name,path in [('restart','a57c96b6b3e7'),('fixed','b41e09c2c8a7')]:
        s=score(P/'trials'/path/'repeat.jsonl',d/'repeat.jsonl')
        print(name,'exact',s['parity'],'minimum',round(s['floor'],4),'geometric decode',round(s['geomean'],4))
        for k,v in s['cases'].items():
            print(k,*[round(v[x],3) for x in ('tps','decode','wall')])
records=report(d)
assert len(records)==5+5*int((d/'reference.jsonl').exists())+15*('repeat' in r)+15*('hold' in r)
minimum=1 if a.get('early') else min(3,a['depth'])
assert all(minimum<=n<=a['depth'] for x in records for n in x['lengths'])

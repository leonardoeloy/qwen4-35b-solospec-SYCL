"""Compare each greedy response to the matching production sample."""
import json
from collections import defaultdict
from itertools import zip_longest

def compare(base,trial):
    baseline={(x['case'],x['r']):x for x in map(json.loads,base.read_text().splitlines())}
    rows=defaultdict(list)
    for phase in ('screen','repeat'):
        for line in (trial/(phase+'.jsonl')).read_text().splitlines():
            x=json.loads(line)
            k=x['case']
            ref=baseline[k,x['r']]
            pos=next((j for j,(a,b) in enumerate(zip_longest(x['ids'],ref['ids']),1) if a!=b),None)
            rows[k].append(pos if pos else (0 if x['text']==ref['text'] else -1))
    assert set(rows)=={k for k,r in baseline} and all(len(v)==4 for v in rows.values())
    return dict(first_difference=dict(rows),exact=sum(v.count(0) for v in rows.values()))

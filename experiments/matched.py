import json
from pathlib import Path
def group(name):
    rows=[json.loads(l) for l in Path('results/'+name+'.jsonl').read_text().splitlines()]
    return [[t for r in rows if r['sample']==i for t in r['ids']] for i in range(4)]
for a,b in [('matched-ar','v2-adapted'),('matched-ar','v2-carry'),('matched-sampled-ar','v2-sampled')]:
    x,y=group(a),group(b)
    assert all(len(s)==8 for s in x+y)
    print(a,b,[sum(i==j for i,j in zip(m,n)) for m,n in zip(x,y)])

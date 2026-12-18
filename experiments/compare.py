import json
def read(name):
    rows=[json.loads(line) for line in open('results/'+name+'.jsonl')]
    groups=[[t for r in rows if r['sample']==i for t in r['ids']] for i in range(4)]
    assert all(len(g)==8 for g in groups)
    return groups,len(rows)
ref,_=read('ar')
for name in ('base','adapted'):
    ids,n=read(name)
    print(name,n,32/n, [sum(a==b for a,b in zip(x,y)) for x,y in zip(ids,ref)])
    for a,b in zip(ids,ref):
        if a!=b: print(a,b)

"""Compare matching tensors by role, inferring token axis from paired shapes."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np

def read(path,width):
    items={}
    count=Counter()
    with path.open('rb') as f:
        while line:=f.readline():
            p=line.decode().split()
            if int(p[0])!=width or len(p)<17:raise ValueError(line[:200])
            role=(int(p[1]),p[4],' '.join(p[5:-10]),int(p[3]))
            dtype={'f32':'f4','f16':'f2','i32':'i4'}[p[-10]]
            shape=tuple(map(int,p[-9:-5]))
            strides=tuple(map(int,p[-5:-1]))
            data=f.read(int(p[-1]))
            if len(data)!=int(p[-1]):raise ValueError('truncated row')
            key=role+(count[role],)
            count[role]+=1
            items[key]=np.ndarray(shape,dtype,buffer=data,strides=strides)
    if {k[0] for k in items}!=set(range(5)):raise ValueError('missing layers')
    return items

def compare(a,b):
    axes=[i for i in range(4) if a.shape[i]!=b.shape[i]]
    if len(axes)!=1 or a.dtype!=b.dtype:return None
    axis=axes[0]
    if (a.shape[axis],b.shape[axis])!=(4,8):return None
    x,y=[np.take(t,0,axis=axis) for t in (a,b)]
    # Matching masked -inf values are equal. Avoid subtracting infinities.
    if np.isnan(x).any() or np.isnan(y).any():return None
    diff=x!=y
    if np.any(diff & (~np.isfinite(x)|~np.isfinite(y))):return None
    delta=np.zeros(x.shape,dtype='float64')
    delta[diff]=np.abs(x[diff].astype('float64')-y[diff].astype('float64'))
    return dict(shape=a.shape,axis=axis,count=x.size,changed=int(np.count_nonzero(delta)),
        max_abs=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2))))

def report(d):
    tokens=json.loads((d/'tokens.json').read_text())
    rows=[read(d/f'row-{i}.bin',w) for i,w in enumerate([4,8,8,4])]
    if tokens[0]['scores']!=tokens[3]['scores'] or tokens[1]['scores']!=tokens[2]['scores']:
        raise ValueError('score variation within width')
    matches=[]
    for key,x in rows[0].items():
        if not all(key in r for r in rows):continue
        result=compare(x,rows[1][key])
        if result is None:continue
        repeat=compare(rows[3][key],rows[2][key])
        axis=result['axis']
        stable=all(np.array_equal(np.take(rows[i][key],0,axis),np.take(rows[j][key],0,axis)) for i,j in [(0,3),(1,2)])
        matches.append(dict(role=key,stable=stable and result==repeat,**result))
    (d/'comparisons.json').write_text(json.dumps(matches,indent=2))
    diffs=[x for x in matches if x['stable'] and x['changed']]
    if not matches:raise ValueError('no comparable inputs')
    return dict(inputs=[len(r) for r in rows],compared=len(matches),stable=sum(x['stable'] for x in matches),
                changed=len(diffs),first=diffs[:3],scores=[x['scores'] for x in tokens[:2]])
if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1]))))

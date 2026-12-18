"""Summarize crossed synthetic request pairs without publishing raw traces."""
def report(rows):
    data={(r['rep'],r['test']):r for r in rows}
    if len(data)!=len(rows) or set(data)!={(i,j) for i in range(2) for j in range(8)}:
        raise ValueError('incomplete crossover')
    for (_,j),row in data.items():
        if row['prose']['flags']!=j%4 or row['code']['flags']!=2+(j>>2):
            raise ValueError('incorrect crossover')
    out={}
    for reset in (0,2):
        pairs=[(data[i,j]['prose'],data[i,j+4]['prose']) for i in range(2) for j in (reset,reset+1)]
        out['reset' if reset else 'carry']={k:sum(a[k]!=b[k] for a,b in pairs)
            for k in ('prior','opening','draft','early','target','first')}
    out['replay_changes']={name:sum(any(data[0,j][name][k]!=data[1,j][name][k]
       for k in ('opening','draft','early','target','first')) for j in range(8)) for name in ('code','prose')}
    out['divergences']={name:[data[0,j][name]['first'] for j in range(8)] for name in ('code','prose')}
    return out

def first_scores(rows,lines):
    """Compare reset controls with reset extension, from aligned sampler traces."""
    samples=[line.split() for line in lines]
    out={}
    for name in ('code','prose'):
        offsets=[i for i,s in enumerate(samples) if s[1:5]==rows[0][name]['opening']]
        if len(offsets)!=16:raise ValueError('ambiguous sampler trace')
        selected={}
        for row,i in zip(rows,offsets):
            focus=12 if name=='prose' else 117
            if samples[i+focus][1:5]!=row[name]['target']:raise ValueError('unaligned trace')
            selected[row['rep'],row['test']]=samples[i:i+row[name]['n']]
        idx=(2,3) if name=='prose' else (0,4)
        def compare(rep):
            left,right=[selected[rep,j] for j in idx]
            return next((dict(index=j,control=a[:5],extension=b[:5])
                         for j,(a,b) in enumerate(zip(left,right)) if a[1:5]!=b[1:5]),None)
        out[name]=compare(0)
        if compare(1)!=out[name]:raise ValueError('unreproduced divergence')
    return out

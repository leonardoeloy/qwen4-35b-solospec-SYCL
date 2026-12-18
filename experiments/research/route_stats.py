from collections import defaultdict
import statistics as stats
def analyze(path):
    groups=defaultdict(list)
    for line in path.read_text().splitlines():
        n,*r=map(int,line.split())
        assert len(r)==8*n and all(-1<=v<256 for v in r)
        local={v for v in r if 0<=v<128}
        peer={v for v in r if v>=128}
        if not local and not peer:continue
        groups[n].append((len(local),len(peer)))
    result={}
    for n,pairs in groups.items():
        load=sorted(max(a,b)/(a+b) for a,b in pairs)
        result[n]=dict(samples=len(load),mean_active=round(stats.mean(a+b for a,b in pairs),2),
              median_heavy=round(stats.median(load),4),p90_heavy=round(load[int(len(load)*.9)],4))
    if 4 not in result:raise ValueError('No four-token routes captured')
    return result

def balanced(path):
    rows={}
    for line in path.read_text().splitlines():
        n,size,s,lo,hi,d,dlo,dhi=map(float,line.split())
        rows[int(n)]=dict(outputs=int(size),one_us=s,two_us=d,ratio=round(s/d,3),one_range=[lo,hi],two_range=[dlo,dhi])
    assert set(rows)=={4,8,12,32,128}
    return rows

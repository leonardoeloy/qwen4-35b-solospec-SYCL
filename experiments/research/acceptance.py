import re,sys,statistics
from pathlib import Path
from collections import defaultdict
def breakdown(d):
    data=defaultdict(list)
    for line in (d/'server.log').read_text().splitlines():
        m=re.search(r'q4_verified (\d+) (\d+)',line)
        if m:
            size,accepted=map(int,m.groups())
            if size:data[size].append(accepted)
    return {n:dict(blocks=len(v),accepted=sum(v),proposed=len(v)*n,
                   full=round(v.count(n)/len(v),3),none=round(v.count(0)/len(v),3)) for n,v in sorted(data.items())}
if __name__=='__main__':print(breakdown(Path(sys.argv[1])))

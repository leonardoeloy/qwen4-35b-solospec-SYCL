from collections import defaultdict
import statistics,re
def summarize(d):
    groups=defaultdict(list)
    for line in (d/'server.log').read_text().splitlines():
        m=re.search('q4_phase ([01]) (\\d+) (\\d+) (\\d+)',line)
        if m:
            mode,n,verify,catch=map(int,m.groups())
            groups[mode,n].append((verify,catch))
    return {f"{mode}-{n}":dict(count=len(rows),verify_us=statistics.median(v for v,c in rows),
             process_us=statistics.median(c for v,c in rows)) for (mode,n),rows in groups.items()}

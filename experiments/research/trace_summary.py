from collections import defaultdict,Counter
def summarize(path):
    calls=defaultdict(dict)
    kernels=defaultdict(Counter)
    counts=defaultdict(Counter)
    for row in path.read_text().splitlines():
        i,c,n,wall,count,ns,pci,name=row.split('\t',7)
        if int(i)<12:continue
        key=f'ctx{c}-n{n}'
        calls[key][i]=int(wall)
        kernels[key][pci+' '+name[:160]]+=int(ns)
        counts[key][pci]+=int(count)
    if not kernels:raise RuntimeError('No steady GPU samples')
    return {key:dict(calls=len(v),avg_profiled_us=round(sum(v.values())/len(v)/1000,1),
        gpu_sum_us_per_call=round(sum(kernels[key].values())/len(v)/1000,1),
        launches_per_call={k:round(x/len(v),1) for k,x in counts[key].items()},
        top_us={k:round(x/len(v)/1000,1) for k,x in kernels[key].most_common(12)}) for key,v in calls.items()}

def breakdown(path):
    """Summed GPU time by device and kernel family, excluding warmup calls."""
    calls=defaultdict(set)
    work=defaultdict(Counter)
    for row in path.read_text().splitlines():
        i,c,n,wall,count,ns,pci,name=row.split('\t',7)
        if int(i)<12:continue
        key=f'ctx{c}-n{n}'
        calls[key].add(i)
        family=next((label for marker,label in (
            ('grouped_gemm_esimd_kernel<block_q6_K','Q6 grouped'),
            ('grouped_gemm_esimd_kernel','other grouped'),
            ('fg_grouped','pack'),('build_mmid_schedule','routing'),
            ('xmx_mul_mat','XMX'),('gemm','GEMM'),('mul_mat_vec','matvec'),
            ('dequantize','dequant'),('quantize','quantize'),
            ('zeCommandListAppendMemoryCopy','transfer'),('flash_attn','attention'),
            ('gated_delta','delta')) if marker in name),'other')
        work[key][pci+' '+family]+=int(ns)
    return {k:{cat:round(ns/1000/len(calls[k]),2) for cat,ns in v.most_common()} for k,v in work.items()}

def overlap(path):
    """Union hardware activity intervals before intersecting devices. PTI ns."""
    events=defaultdict(list)
    with path.open() as f:
        for line in f:
            i,c,n,pci,start,end,*_=line.strip().split('\t')
            if int(i)<12 or int(end)<=int(start):continue
            events[f'ctx{c}-n{n}',int(i)].extend(((int(start),pci,1),(int(end),pci,-1)))
    groups=defaultdict(Counter)
    for (group,i),ev in events.items():
        ev.sort()
        times=groups[group]
        times['calls']+=1
        active=Counter()
        prev=ev[0][0]
        for ts,device,inc in ev:
            dt=ts-prev
            busy=[k for k,v in active.items() if v]
            times['span']+=dt
            for k in busy:times[k]+=dt
            times['both' if len(busy)>1 else 'single' if busy else 'gap']+=dt
            active[device]+=inc
            prev=ts
    return {g:{k:round(v/(1000*t['calls']),2) if k!='calls' else v for k,v in t.items()}
            for g,t in groups.items()}

def exclusive(path):
    """Partition elapsed engine span into gaps, concurrency and solo kernels."""
    events=defaultdict(list)
    for line in path.read_text().splitlines():
        i,c,n,pci,start,end,name=line.split('\t',6)
        if int(i)<12 or int(end)<=int(start):continue
        events[f'ctx{c}-n{n}',int(i)].extend(((int(start),pci,name,1),(int(end),pci,name,-1)))
    sums=defaultdict(Counter)
    for (group,i),ev in events.items():
        active=Counter()
        ev.sort()
        t=ev[0][0]
        sums[group]['calls']+=1
        for ts,pci,name,inc in ev:
            if ts>t:
                label='idle' if not active else 'overlap' if len(active)>1 else ' '.join(next(iter(active)))
                sums[group][label]+=ts-t
            active[pci,name]+=inc
            if not active[pci,name]:del active[pci,name]
            t=ts
    return {group:{k:round(ns/counts['calls']/1000,3) for k,ns in counts.most_common() if k!='calls'}
            for group,counts in sums.items()}

"""Counterfactual planning only. Preserve per-request overhead and token counts."""
from statistics import median
import json
from q4bench import P


def phase(row, part):
    stages = [row] if part == 'text' else [row['first']]
    if part == 'both':
        stages.append(row['second'])
    def total(k):
        return sum(x['timings'][k] for x in stages)
    return (1000*(row['first'] if part == 'first' else row)['wall'],
            total('prompt_ms'), total('predicted_ms'), total('predicted_n'))


def required(rows, wall_limit, decode):
    def estimate(prompt):
        return median(w - p - d + p/prompt + d/decode for w,p,d,_ in rows)
    if estimate(1) <= wall_limit:
        return 1.
    if estimate(float('inf')) >= wall_limit:
        return None
    low, high = 0., 1.
    for _ in range(45):
        mid = (low+high)/2
        if estimate(1/mid) <= wall_limit:
            low = mid
        else:
            high = mid
    return round(1/low, 4) if low else None


def report(d):
    out = {}
    for base,trial,parts in [('base','repeat',['text']),('agent-base','agent',['both','first'])]:
        def load(path):
            return list(map(json.loads,path.read_text().splitlines()))
        control = load(P/(base+'.jsonl'))
        measured = load(d/(trial+'.jsonl'))
        for name in sorted({r['case'] for r in control}):
            for part in parts:
                def group(data):
                    return [phase(r,part) for r in data if r['case']==name]
                a,b = group(control),group(measured)
                limit = median(w for w,*_ in a)/4
                def rate(rows):
                    return median(n/t for _,_,t,n in rows)
                out[name+('.first' if part=='first' else '')] = dict(
                    target_ms=round(limit,2),prompt_ms=round(median(x[1] for x in b),2),
                    decode_factor=None if part=='first' else round(4*rate(a)/rate(b),4),
                    prompt_factor={str(k):required(b,limit,k) for k in (2,2.5,3,4,float('inf'))})
    return out


if __name__=='__main__':
    import sys
    print(json.dumps(report(P/'trials'/sys.argv[1]),indent=2))

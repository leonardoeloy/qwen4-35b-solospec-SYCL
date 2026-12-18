"""Per-workflow costs of prompt processing and complete requests, milliseconds."""
from q4bench import json,statistics,P
def costs(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    out={}
    for case in sorted(set(row['case'] for row in rows)):
        sample=[row for row in rows if row['case']==case]
        if len(sample)!=3 or not all(row.get('ok') for row in sample):
            out[case]=None
            continue
        out[case]={}
        for metric,fn in [('prompt',lambda x:sum(x[k]['timings']['prompt_ms'] for k in ('first','second'))),
                         ('wall',lambda x:1000*x['wall'])]:
            out[case][metric]=round(statistics.median(fn(x) for x in sample),1)
    return out

def compare(d):
    return {name:costs(path) for name,path in [
        ('production',P/'agent-base.jsonl'),('adaptive',P/'trials/c1a3c641c9e3/agent.jsonl'),('candidate',d/'agent.jsonl')]}
if __name__=='__main__':
    import sys
    print(json.dumps(compare(P/'trials'/sys.argv[1]),indent=2))

def budgets(d):
    """Independent medians. A phase exceeding the whole budget must be shortened."""
    ref=costs(P/'agent-base.jsonl')
    rows=list(map(json.loads,(d/'agent.jsonl').read_text().splitlines()))
    table={}
    for name,base in ref.items():
        same=[x for x in rows if x['case']==name]
        if len(same)!=3 or not all(x['ok'] for x in same):continue
        target=base['wall']/4
        record={'target_ms':round(target,1)}
        for metric in ('prompt_ms','predicted_ms'):
            total=statistics.median(sum(x[k]['timings'][metric] for k in ('first','second')) for x in same)
            record[metric]=round(total,1)
            record[metric+'_over_budget']=round(total/target,3)
        table[name]=record
    return table

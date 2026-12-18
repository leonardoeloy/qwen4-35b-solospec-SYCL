"""Draft efficiency across paired tool requests, including both turns."""
import json,statistics
from q4bench import P
def summarize(path):
    cases={}
    for row in map(json.loads,path.read_text().splitlines()):
        if not row['ok']:return None
        parts=[row[key]['timings'] for key in ('first','second')]
        def total(k):return sum(x[k] for x in parts)
        cases.setdefault(row['case'],[]).append((total('draft_n'),total('draft_n_accepted'),total('predicted_n'),total('predicted_ms')))
    result={}
    for name,rows in cases.items():
        n,hit,tokens,ms=zip(*rows)
        result[name]=dict(drafted=sum(n),accepted=sum(hit),generated=sum(tokens),
                          hit_fraction=round(sum(hit)/max(1,sum(n)),3),
                          median_decode_ms=round(statistics.median(ms),1))
    return result
def compare(directory):
    return {key:summarize(path) for key,path in [
        ('production',P/'agent-base.jsonl'),('parent',P/'trials/58d3dae5ca7f/agent.jsonl'),('trial',directory/'agent.jsonl')]}
if __name__=='__main__':
    import sys
    print(json.dumps(compare(P/'trials'/sys.argv[1]),indent=2))

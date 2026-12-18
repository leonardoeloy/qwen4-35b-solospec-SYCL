"""Estimate the work per verification round required for 4x at observed acceptance."""
from q4bench import P,json,statistics
from draft_stats import report

def budgets(d):
    if not (d/'repeat.jsonl').exists():return {}
    rows=report(d)
    if len(rows)<15:return {}
    rows=rows[-15:]
    def group(path):
        out={}
        for row in map(json.loads,path.read_text().splitlines()):
            out[(row['case'],row['r'])]=row
        return out
    base=group(P/'base.jsonl')
    test=group(d/'repeat.jsonl')
    estimates={}
    for k in sorted(set(x['case'] for x in rows)):
        group_rows=[x for x in rows if x['case']==k]
        assert len(group_rows)==3
        sample=[]
        for x in group_rows:
            i=k,x['r']
            t=test[i]['timings']
            b=base[i]['timings']
            rounds=sum(x['lengths'].values())
            cost=t['predicted_ms']/rounds
            overhead=test[i]['wall']*1000-t['predicted_ms']
            decode_limit=250*t['predicted_n']/b['predicted_per_second']
            wall_limit=250*base[i]['wall']-overhead
            sample.append(dict(rounds=rounds,ms_per_round=cost,tokens_per_round=t['predicted_n']/rounds,
                               target_round_ms=min(decode_limit,wall_limit)/rounds))
        estimates[k]={metric:round(statistics.median(r[metric] for r in sample),3) for metric in sample[0]}
    return estimates
if __name__=='__main__':
    import sys
    print(json.dumps(budgets(P/'trials'/sys.argv[1]),indent=2))

def acceptance_limits(d):
    """Counterfactual only. Hold per-round cost, proposal widths and overhead fixed."""
    rows=report(d)
    if len(rows)<15:raise ValueError('no complete warm trials')
    warm=rows[-15:]
    data=budgets(d)
    result={}
    for case,measured in data.items():
        trials=[x for x in warm if x['case']==case]
        widths=[sum(n*c for n,c in t['lengths'].items())/sum(t['lengths'].values()) for t in trials]
        per=measured['tokens_per_round']
        capacity=1+statistics.median(widths)
        target=measured['target_round_ms']
        if target<=0:
            result[case]=dict(overhead_exhausted=True)
            continue
        needed=per*measured['ms_per_round']/target
        result[case]=dict(tokens_per_round=per,perfect_at_observed_width=round(capacity,2),
            needed_at_current_cost=round(needed,2),remaining_round_speedup_if_perfect=round(needed/capacity,3))
    return result

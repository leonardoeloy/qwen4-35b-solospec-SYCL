from q4bench import P,infer,prompts,score
import json
def probe(port,d):
    ref={x['case']:x for x in map(json.loads,(P/'base.jsonl').read_text().splitlines()) if x['r']==0}
    infer(port,'List the first ten primes.',32)
    metrics={}
    for span in (16,64,4,32):
        out=d/f'probe-{span}.jsonl'
        with out.open('x') as f:
            for i,(case,task) in enumerate(prompts(False).items()):
                (d/'proposal').write_text(' '.join(map(str,[span*10+i,span,*ref[case]['ids']])))
                response=infer(port,task)
                print(json.dumps(dict(case=case,r=0,**response)),file=f,flush=True)
        stats=score(P/'base.jsonl',out,1)
        for row in map(json.loads,out.read_text().splitlines()):
            t=row['timings']
            stats['cases'][row['case']].update(accepted=t.get('draft_n_accepted',0),drafted=t.get('draft_n',0),n=t['predicted_n'])
        metrics[span]=stats
    return metrics

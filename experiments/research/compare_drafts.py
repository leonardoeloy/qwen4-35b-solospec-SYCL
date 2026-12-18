from q4bench import P,score,prompts,json
import sys
def compare(d):
    name='repeat.jsonl' if (d/'repeat.jsonl').exists() else 'screen.jsonl'
    ref=P/'trials/37e7920459d4'/name
    test=d/name
    result=score(ref,test,3 if name=='repeat.jsonl' else 1)
    def rates(path):
        rows=list(map(json.loads,path.read_text().splitlines()))
        for k in prompts(False):
            stats=[r['timings'] for r in rows if r['case']==k]
            yield round(sum(t['draft_n_accepted'] for t in stats)/sum(t['draft_n'] for t in stats),4)
    for k,b,c in zip(prompts(False),rates(ref),rates(test)):
        result['cases'][k].update(control_accept=b,candidate_accept=c)
    return result
if __name__=='__main__':
    print(json.dumps(compare(P/'trials'/sys.argv[1]),indent=2))

import json,time,urllib.request,statistics,math,sys,pathlib,random
P=pathlib.Path(__file__).resolve().parent
model="qwen4-35b-a3b-q6-sycl-128k"
def prompts(hold):
    keys=('zone vendor category product amount tax total delivery status customer address payment' if hold else 'title date owner room due priority notes active location address guests alarm').split()
    source=''.join(f'def read_{k}(record):\n    return record.get("{k}", None)\n\n' for k in keys)
    lines='\n'.join(f'On day {i+1}, inspect the {k} field for missing values and record any errors.' for i,k in enumerate(keys[:8]))
    return dict(prose='Explain '+('how tides change throughout a month' if hold else 'why seasons differ between hemispheres')+' to a curious teenager. Use examples.',
        code='Write Python code with tests implementing '+('a thread-safe LRU cache' if hold else 'a stable priority queue with cancellation')+'.',
        agent='Output only a JSON array with one object per task, with keys task, order (1-based) and room. Maintain order. Room is '+('garage' if hold else 'kitchen')+'. Tasks: '+('sort, stack, label, lock, sweep' if hold else 'wash, chop, season, cook, serve'),
        edit=f'Rename read_{keys[2]} to read_result. Keep dictionary keys unchanged. Return the whole file without fences.\n'+source,
        copy='Repeat this text exactly, without commentary.\n'+lines)
def infer(port,task,n=256,timeout=90):
    prompt='<|im_start|>user\n'+task+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    body=dict(model=model,prompt=prompt,n_predict=n,temperature=0,min_p=.05,cache_prompt=False,return_tokens=True,seed=731)
    req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=timeout) as f:d=json.load(f)
    assert d['tokens'] and d['timings']['predicted_n']>0
    return dict(wall=time.monotonic()-start,ids=d['tokens'],text=d['content'],timings=d['timings'])
def run(port,path,hold=False,reps=3):
    tasks=prompts(hold)
    infer(port,'List the first ten primes.',32)
    with open(path,'x') as f:
        for r in range(reps):
            order=list(tasks)
            random.Random(910+r).shuffle(order)
            for k in order:
                print(json.dumps(dict(case=k,r=r,**infer(port,tasks[k]))),file=f,flush=True)
def score(base,candidate,reps=3):
    def rows(path):
        data=list(map(json.loads,open(path)))
        out={(x['case'],x['r']):x for x in data}
        assert len(out)==len(data)
        return out
    b,c=rows(base),rows(candidate)
    assert set(c)=={(k,r) for k in prompts(False) for r in range(reps)}
    ratios={}
    for k in prompts(False):
        ix=[(k,r) for r in range(reps)]
        def med(data,key):
            return statistics.median(data[i]['wall'] if key=='wall' else data[i]['timings'][key] for i in ix)
        t='predicted_per_second'
        ratios[k]=dict(decode=med(c,t)/med(b,t),wall=med(b,'wall')/med(c,'wall'),tps=med(c,t),identical=all(c[i]['ids']==b[i]['ids'] and c[i]['text']==b[i]['text'] for i in ix))
    return dict(cases=ratios,geomean=statistics.geometric_mean(v['decode'] for v in ratios.values()),floor=min(min(v['decode'],v['wall']) for v in ratios.values()),parity=all(v['identical'] for v in ratios.values()))
if __name__=='__main__':
    for hold in (False,True):
        run(18080,P/('hold.jsonl' if hold else 'base.jsonl'),hold)

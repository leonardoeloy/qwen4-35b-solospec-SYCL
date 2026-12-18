"""Compare the actual chat prefill to byte-identical native token replay."""
import hashlib,collections
from stop_trace import *

def capture(port,d):
    infer(port,'List the first ten primes.',32,timeout=175)
    q,f,args,data,_=cases['chores']
    initial=[dict(role='system',content='Use one provided tool to answer the question. After receiving the result give a concise sentence. Never invent data.'),dict(role='user',content=q)]
    order=[False,True]*16
    random.Random(321).shuffle(order)
    rows=[]
    with (d/'stop.tsv').open() as trace,(d/'inputs.tsv').open() as batches,(d/'replays.jsonl').open('x') as output:
        def inputs():
            lines=batches.readlines()
            if len(lines)!=1:raise ValueError(f'expected one complete prefill, got {len(lines)}')
            return list(map(int,lines[0].split()))
        def scores():
            return [[float(v) if k in (3,4) else int(v) for k,v in enumerate(line.split())] for line in trace.readlines()]
        for fixed in order:
            first,_=chat(port,initial)
            calls=first['tool_calls']
            assert len(calls)==1 and calls[0]['function']['name']==f and json.loads(calls[0]['function']['arguments'])==args
            if fixed:calls[0]['id']='call_test0000000001'
            msgs=initial+[dict(role='assistant',content=first.get('content') or '',tool_calls=calls),
                          dict(role='tool',tool_call_id=calls[0]['id'],content=json.dumps(data))]
            trace.seek(0,2)
            batches.seek(0,2)
            _,info=chat(port,msgs)
            ids=inputs()
            assert len(ids)==info['timings']['prompt_n']
            row=dict(fixed=fixed,hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),reason=info['reason'],cache_n=info['timings']['cache_n'],trace=scores())
            body=dict(model=model,prompt=ids,n_predict=64,temperature=0,min_p=.05,cache_prompt=False,return_tokens=True,seed=731)
            req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=60) as res:raw=json.load(res)
            assert inputs()==ids and raw['timings']['cache_n']==0
            row.update(replay=scores())
            print(json.dumps(row),file=output,flush=True)
            rows.append(row)
    report=summarize(rows)
    for arm in ('trace','replay'):
        report[arm]=dict(first_scores=len({r[arm][0][3] for r in rows}),
                         endings=dict(collections.Counter(r[arm][30][1] for r in rows if len(r[arm])>=31)))
    report['same_first_score']=sum(r['trace'][0][3]==r['replay'][0][3] for r in rows)
    return report

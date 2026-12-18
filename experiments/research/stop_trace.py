"""Repeat uncached synthetic workflows with paired IDs, retaining pre-sampler logits."""
from agentbench import chat,cases,tools,model,json,urllib
from q4bench import infer
import random,hashlib,collections

def render(port,msgs):
    body=dict(model=model,messages=msgs,tools=tools,chat_template_kwargs={'enable_thinking':False})
    req=urllib.request.Request(f'http://127.0.0.1:{port}/apply-template',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=10) as f:return json.load(f)['prompt']

def summarize(rows):
    group=collections.Counter(r['hash'] for r in rows)
    counts=collections.Counter((r['fixed'],r['reason']) for r in rows)
    end=[r for r in rows if r['reason']=='stop']
    if not end:return dict(samples=len(rows),prompts=len(group),error='no stop')
    ref=collections.Counter(tuple(t[1] for t in r['trace']) for r in end).most_common(1)[0][0]
    common=[r for r in rows if tuple(t[1] for t in r['trace'][:len(ref)-1])==ref[:-1] and len(r['trace'])>=len(ref)]
    boundary=[r['trace'][len(ref)-1] for r in common]
    return dict(samples=len(rows),prompts=len(group),counts={str(k):v for k,v in counts.items()},
                stop_position=len(ref),same_prefix=len(common),
                ids=dict(collections.Counter(t[1] for t in boundary)),
                eog_pair=sum(t[5]+t[6]==1 for t in boundary),
                margins=[round((t[3]-t[4])*(1 if t[5] else -1),5) for t in boundary if t[5]+t[6]==1],
                non_argmax=sum(t[3]<t[4] for t in boundary),
                cached=sum(r['cache_n'] for r in rows))

def capture(port,d):
    infer(port,'List the first ten primes.',32,timeout=175)
    q,f,args,data,_=cases['chores']
    initial=[dict(role='system',content='Use one provided tool to answer the question. After receiving the result give a concise sentence. Never invent data.'),dict(role='user',content=q)]
    order=[False,True]*20
    random.Random(321).shuffle(order)
    rows=[]
    with (d/'stop.tsv').open() as trace,(d/'stops.jsonl').open('x') as output:
        for fixed in order:
            a,_=chat(port,initial)
            calls=a['tool_calls']
            assert len(calls)==1 and calls[0]['function']['name']==f and json.loads(calls[0]['function']['arguments'])==args
            if fixed:calls[0]['id']='call_test0000000001'
            msgs=initial+[dict(role='assistant',content=a.get('content') or '',tool_calls=calls),
                          dict(role='tool',tool_call_id=calls[0]['id'],content=json.dumps(data))]
            digest=hashlib.sha256(render(port,msgs).encode()).hexdigest()
            trace.seek(0,2)
            b,info=chat(port,msgs)
            scores=[[float(v) if k in (3,4) else int(v) for k,v in enumerate(line.split())] for line in trace.readlines()]
            if not scores:raise ValueError('missing sampler trace')
            row=dict(hash=digest,fixed=fixed,reason=info['reason'],cache_n=info['timings']['cache_n'],
                     tokens=info['tokens'],extra=[c['function']['name'] for c in b.get('tool_calls') or []],trace=scores)
            print(json.dumps(row),file=output,flush=True)
            rows.append(row)
    return summarize(rows)

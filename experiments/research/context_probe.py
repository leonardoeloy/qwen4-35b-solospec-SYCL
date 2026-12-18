"""Private, single-request 128K capacity probe. Never scored for global speed."""
from q4bench import model,infer
import urllib.request,json,hashlib,random,time

def probe(port):
    def post(route,body,timeout=60):
        req=urllib.request.Request(f'http://127.0.0.1:{port}/'+route,
            json.dumps(dict(model=model,**body)).encode(),{'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=timeout) as f:return json.load(f)
    def tokenize(text):
        return post('tokenize',dict(content=text,add_special=False,parse_special=True))['tokens']
    # Initialize all mirrors before the capacity measurement.
    infer(port,'List the first ten primes.',32,timeout=175)
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/slots?model={model}',timeout=10) as f:
        slots=json.load(f)
    if len(slots)!=1 or slots[0]['n_ctx']!=131072:raise ValueError('wrong slot capacity')
    start=tokenize('<|im_start|>user\nHere is an inventory archive. The archive retrieval key is ORCHID-6824. Keep that key for the final question.\n')
    end=tokenize('\nEnd of inventory. What was the archive retrieval key stated before the inventory? Reply with the key only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    rng=random.Random(29031)
    lines=[f'Lot {i:06d}, shelf {rng.randrange(100)}, part {rng.randrange(1000000)}, stock {rng.randrange(500)} units.\n' for i in range(8200)]
    middle=tokenize(''.join(lines))
    prompt=start+middle[:131008-len(start)-len(end)]+end
    assert len(prompt)==131008 and all(isinstance(t,int) and t>=0 for t in prompt)
    t=time.monotonic()
    r=post('completion',dict(prompt=prompt,n_predict=48,temperature=0,min_p=.05,cache_prompt=False,
        return_tokens=True,seed=731),timeout=600)
    elapsed=time.monotonic()-t
    timings=r['timings']
    return dict(slot=slots[0]['n_ctx'],sent=len(prompt),prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        wall_s=round(elapsed,3),timings=timings,truncated=r.get('truncated'),response=r['content'][:160],
        capacity_ok=timings['prompt_n']==len(prompt) and timings['predicted_n']>0 and r.get('truncated') is False,
        retrieved=r['content'].strip()=='ORCHID-6824')

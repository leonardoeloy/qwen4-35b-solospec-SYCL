import urllib.request,json,time
for line in open("test.txt"):
    body=dict(model="qwen4-35b-a3b-q6-sycl-128k",prompt=line.strip(),n_predict=8,temperature=0,min_p=.05,cache_prompt=False,return_tokens=True)
    t=time.monotonic()
    req=urllib.request.Request('http://127.0.0.1:18080/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=100) as f: d=json.load(f)
    print(json.dumps(dict(seconds=time.monotonic()-t,ids=d.get('tokens'),timings=d['timings'])),flush=True)

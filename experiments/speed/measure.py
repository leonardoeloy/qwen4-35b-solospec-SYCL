import time,json,urllib.request,sys
model='qwen4-35b-a3b-q6-sycl-128k'
code=''.join(f'def read_{key}(record):\n    return record.get("{key}", None)\n\n' for key in 'title date owner room due priority notes active location address guests alarm'.split())
text=''.join(f'{name} is responsible for checking the {room} each morning before everyone leaves for school.\n' for name,room in zip('Sam John Eli Rosa Laura James Henry Maya Frank'.split(),['kitchen','pantry','garage','hall','porch','utility room','stairs','office','garden']))
cases={'rename':'Replace the function name read_owner with read_assignee. Preserve the key and all other code. Return the entire Python file without fences.\n'+code,'edit':'Replace only the last "alarm" with "alert". Return the entire Python file without fences.\n'+code,'copy':'Reproduce this checklist exactly without commentary.\n'+text,'prose':'Explain how a family could manage conflicting appointments and travel time in a calendar. Give practical examples.','code':'Implement a Python priority queue with cancellation and tests. Show only Python code.'}
for r in [-1,0,1,2]:
 for kind,task in cases.items():
    if r==-1 and kind!='edit':continue
    if len(sys.argv)>2 and kind!=sys.argv[2]:continue
    prompt='<|im_start|>user\n'+task+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    body=dict(model=model,prompt=prompt,n_predict=300 if kind=='rename' else 160,temperature=0,min_p=.05,cache_prompt=False,return_tokens=True,seed=731)
    req=urllib.request.Request('http://127.0.0.1:'+sys.argv[1]+'/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
    t=time.monotonic()
    with urllib.request.urlopen(req,timeout=150) as f:d=json.load(f)
    print(json.dumps(dict(case=kind,r=r,wall=time.monotonic()-t,ids=d['tokens'],text=d['content'],timings=d['timings'])),flush=True)

"""Local synthetic read-only tool loop. No actual household or external APIs."""
from q4bench import model,P,json,time,urllib,statistics,sys
def tool(name,field,description):
    return dict(type='function',function=dict(name=name,description=description,parameters=dict(
        type='object',properties={field:dict(type='string')},required=[field],additionalProperties=False)))
tools=[tool('list_events','date','Get family events for a YYYY-MM-DD date.'),
       tool('list_tasks','room','List tasks for a named room.'),
       tool('lookup_order','order_id','Look up the status and ETA of an order.')]
cases={
 'schedule':('Where and when is the appointment on 2027-02-03? Include the room code and start time in HH:MM.',
 'list_events',dict(date='2027-02-03'),[dict(title='Appointment',room='Orchid-317',start='14:35')],['orchid-317','14:35']),
 'chores':('What unfinished task is due in the Pantry? Include its ID and deadline in HH:MM.',
 'list_tasks',dict(room='Pantry'),[dict(id='K-88',task='rotate stocks',done=True,due='11:15'),dict(id='K-72',task='refill jars',done=False,due='16:25')],['k-72','16:25']),
 'delivery':('What is the status of order RZ-471? Include the delivery code and ETA in HH:MM.',
 'lookup_order',dict(order_id='RZ-471'),dict(status='dispatched',delivery_code='LX-619',eta='17:49'),['lx-619','17:49','dispatched'])}
def chat(port,messages,reuse=False,final=False):
    body=dict(model=model,messages=messages,tools=tools,temperature=0,min_p=.05,seed=731,
              max_tokens=160,cache_prompt=reuse,chat_template_kwargs={'enable_thinking':False})
    if final:body['tool_choice']='none'
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=60) as f:d=json.load(f)
    elapsed=time.monotonic()-start
    choice=d['choices'][0]
    return choice['message'],dict(wall=elapsed,tokens=d['usage']['completion_tokens'],timings=d.get('timings'),reason=choice['finish_reason'])
def run_one(port,name,reuse=False,final=False,stable_id=False):
    query,fn,args,data,expected=cases[name]
    msgs=[dict(role='system',content='Use one provided tool to answer the question. After receiving the result give a concise sentence. Never invent data.'),dict(role='user',content=query)]
    start=time.monotonic()
    first,a=chat(port,msgs)
    calls=first.get('tool_calls') or []
    r=dict(case=name,ok=False,first=a,tool=None)
    if len(calls)!=1:return r
    c=calls[0]
    r['tool']=c['function']['name']
    try:r['args']=json.loads(c['function']['arguments'])
    except ValueError:return r
    if r['tool']!=fn or r['args']!=args:return r
    if stable_id:
        # Tool call IDs are opaque references. Keep both sides in sync.
        c['id']='call_test0000000001'
    msgs.extend([dict(role='assistant',content=first.get('content') or '',tool_calls=calls),
                 dict(role='tool',tool_call_id=c['id'],content=json.dumps(data))])
    last,b=chat(port,msgs,reuse,final)
    text=last.get('content') or ''
    r.update(wall=time.monotonic()-start,second=b,text=text,
             ok=not last.get('tool_calls') and b['reason']=='stop' and all(v in text.lower() for v in expected))
    return r
def run(port,path,reps=3,reuse=False,final=False):
    with path.open('x') as f:
        for i in range(reps):
            for name in cases:
                r=run_one(port,name,reuse,final)
                print(json.dumps(dict(r=i,**r)),file=f,flush=True)
if __name__=='__main__':run(18080,P/'agent-base.jsonl')

def evaluate(base,path):
    def load(p):
        rows=list(map(json.loads,p.read_text().splitlines()))
        assert len(rows)==9 and {(x['case'],x['r']) for x in rows}=={(n,i) for n in cases for i in range(3)}
        return rows
    a,b=load(base),load(path)
    def metrics(rows,name):
        group=[r for r in rows if r['case']==name]
        if not all(r['ok'] for r in group):return None
        def tps(r):
            phases=[r['first']['timings'],r['second']['timings']]
            return 1000*sum(v['predicted_n'] for v in phases)/sum(v['predicted_ms'] for v in phases)
        return dict(wall=statistics.median(r['wall'] for r in group),
                    first=statistics.median(r['first']['wall'] for r in group),
                    decode=statistics.median(tps(r) for r in group))
    scores={}
    for name in cases:
        x,y=metrics(a,name),metrics(b,name)
        if not x or not y:return dict(ok=False,case=name,floor=0)
        scores[name]=dict(wall=x['wall']/y['wall'],first=x['first']/y['first'],decode=y['decode']/x['decode'])
    return dict(ok=True,cases=scores,floor=min(min(r.values()) for r in scores.values()))

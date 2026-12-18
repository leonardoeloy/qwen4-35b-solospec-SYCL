from subprocess import run
import time,os,json
for name,extra in [('ar',dict(AR_ONLY='1')),('base',{}),('adapted',dict(DRAFT_LORA='results/head.gguf'))]:
    with open('test.txt') as f,open('results/'+name+'.jsonl','w') as out,open('results/'+name+'.log','w') as log:
        t=time.monotonic()
        run(['bash','run.sh'],stdin=f,stdout=out,stderr=log,check=True,env=dict(os.environ,ROWS='/dev/null',**extra))
        print(json.dumps(dict(mode=name,seconds=time.monotonic()-t)),flush=True)

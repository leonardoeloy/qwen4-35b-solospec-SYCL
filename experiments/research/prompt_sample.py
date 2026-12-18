"""Time both uncached prompt passes, with controls on either side."""
from statistics import median
from hashlib import sha256
from q4bench import P
from agentbench import run_one

def digest():
    return sha256((P/'prompt_sample.py').read_bytes()).hexdigest()

def summarize(lines,expected):
    data=[]
    for line in lines:
        turn,layer,*marks=map(int,line.split())
        if turn!=(len(data) if layer==0 else len(data)-1) or turn<0:
            raise ValueError('out of order prompt')
        if layer==0:data.append(dict(count=0))
        stages=['attention'] if layer%4==3 else ['linear_input','delta_norm','linear_output']
        stages+=['routing','experts','reduction_shared','residual']
        if (len(marks)!=len(stages)+1 or marks!=sorted(marks) or layer!=data[-1]['count']
                or layer>=40 or turn!=len(data)-1):
            raise ValueError(f'bad prompt tags {turn} {layer} {len(marks)}')
        row=data[-1]
        row['count']+=1
        for name,a,b in zip(stages,marks,marks[1:]):
            row[name]=row.get(name,0)+(b-a)/1e6
    if len(data)!=expected or any(r.pop('count')!=40 for r in data):
        raise ValueError('incomplete prompt coverage')
    return [{k:round(v,4) for k,v in r.items()} for r in data]

def capture(port,d):
    from agentbench import cases
    from q4bench import infer
    arm=d/'stage.arm'
    infer(port,'List the first ten primes.',12)
    results={}
    for enabled in (False,True,False):
        for case in cases:
            if enabled:arm.touch()
            try:r=run_one(port,case)
            finally:arm.unlink(missing_ok=True)
            if not r['ok']:raise RuntimeError('incorrect tool workflow '+case)
            for part in ('first','second'):
                t=r[part]['timings']
                row=results.setdefault(case+'.'+part,dict(control=[],tokens=t['prompt_n']))
                if t['prompt_n']!=row['tokens']:raise RuntimeError('unequal prompts')
                if enabled:row['tagged']=t['prompt_ms']
                else:row['control'].append(t['prompt_ms'])
    for row,stages in zip(results.values(),summarize((d/'stage.tsv').read_text().splitlines(),len(results))):
        row.update(stage_ms=stages,ratio=round(row['tagged']/median(row['control']),4))
    return results

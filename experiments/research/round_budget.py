"""Host-side interval accounting. The calls can enqueue asynchronous device work."""
import hashlib,json
from statistics import median
from q4bench import P,infer,prompts
import agentbench
from clock_report import analyze

def digest():
    return hashlib.sha256(b''.join((P/f).read_bytes() for f in (
        'build/process_clock.so','round_budget.py','clock_report.py','agentbench.py'))).hexdigest()

def budget(r,baseline,tool=False):
    def stages(x):
        return [x['first']['timings'],x['second']['timings']] if tool else [x['timings']]
    def total(x,key):
        return sum(t[key] for t in stages(x))
    prompt=total(r,'prompt_ms')
    decode=total(r,'predicted_ms')
    wall=1000*r['wall']
    n=total(r,'predicted_n')
    limit=250*median(x['wall'] for x in baseline)
    rate=4000*median(total(x,'predicted_n')/total(x,'predicted_ms') for x in baseline)
    slack=limit-(wall-decode)
    return dict(tokens=n,wall_ms=round(wall,2),prompt_ms=round(prompt,2),
                decode_ms=round(decode,2),goal_wall_ms=round(limit,2),
                goal_tps=round(rate,2),decode_budget_ms=round(min(slack,1000*n/rate),2),
                prompt_alone_over_budget=prompt>limit)

def capture(port,d):
    path=d/'process.tsv'
    infer(port,'List the first ten primes.',32,timeout=175)
    text=list(map(json.loads,(P/'base.jsonl').read_text().splitlines()))
    tools=list(map(json.loads,(P/'agent-base.jsonl').read_text().splitlines()))
    report={}
    for name,task in prompts(False).items():
        start=path.stat().st_size
        r=infer(port,task)
        with path.open() as f:
            f.seek(start)
            rows=[list(map(int,line.split())) for line in f]
        base=[b for b in text if b['case']==name]
        report[name]=dict(**budget(r,base),same=all(r['ids']==x['ids'] for x in base),
                          **analyze(rows))
    for name in agentbench.cases:
        r=agentbench.run_one(port,name)
        if not r['ok']:raise ValueError('tool parity failed '+name)
        base=[b for b in tools if b['case']==name]
        report[name]=dict(**budget(r,base,True),tool_ok=True,
            first_prompt_ms=round(r['first']['timings']['prompt_ms'],2),
            first_wall_ms=round(1000*r['first']['wall'],2),
            goal_first_ms=round(250*median(b['first']['wall'] for b in base),2))
    return report

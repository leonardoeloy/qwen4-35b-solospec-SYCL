"""Rotating GPU timeline on the primary, with in-process untagged control."""
from collections import defaultdict
from statistics import median
from q4bench import infer,prompts,P,json
from clock_report import analyze
from hashlib import sha256


def digest():
    return sha256(b''.join((P/name).read_bytes() for name in
        ('stage_sample.py','stage_sample.inc','clock_report.py','build/process_clock.so'))).hexdigest()


def summarize(lines):
    data=defaultdict(lambda:defaultdict(list))
    turns=defaultdict(set)
    for line in lines:
        turn,layer,*marks=map(int,line.split())
        stages=['attention'] if layer%4==3 else ['linear_input','delta_norm','linear_output']
        stages+=['routing','experts','reduction_shared','residual']
        if (len(marks)!=len(stages)+1 or sorted(marks)!=marks or not 0<=layer<40
                or turn%10!=layer%10 or layer in turns[turn]):
            raise ValueError(f'bad tag sequence {turn} {layer} {len(marks)}')
        turns[turn].add(layer)
        for name,a,b in zip(stages,marks,marks[1:]):
            data[name][layer].append((b-a)/1e6)
    if len(turns)<40 or any(len(v)!=4 for v in turns.values()):
        raise ValueError('incomplete rotating layer coverage')
    return dict(rounds=len(turns),stage_ms={name:round(sum(median(xs) for xs in layers.values()),4)
                                           for name,layers in data.items()})


def capture(port,d):
    from agentbench import run,evaluate
    run(port,d/'agent.jsonl')
    agent=evaluate(P/'agent-base.jsonl',d/'agent.jsonl')
    gold={x['case']:x['ids'] for x in map(json.loads,(P/'base.jsonl').read_text().splitlines())}
    path=d/'stage.tsv'
    clock=d/'process.tsv'
    arm=d/'stage.arm'
    output={'agent_ok':agent['ok']}
    # Bracket the tagged pair to expose large instrumentation effects.
    for enabled in (False,True,False):
        for name in ('code','prose'):
            entry=output.setdefault(name,dict(control=[]))
            begin=clock.stat().st_size
            if enabled:arm.touch()
            try:r=infer(port,prompts(False)[name])
            finally:arm.unlink(missing_ok=True)
            timeline=analyze([list(map(int,l.split())) for l in clock.read_bytes()[begin:].splitlines()])
            sample=dict(exact=r['ids']==gold[name],wall_ms=round(r['wall']*1000,3),
                        host_ms=timeline['mean_ms'],rounds=timeline['rounds'])
            if enabled:
                # The next prompt flushes the previous round's outstanding tags.
                infer(port,'List the first ten primes.',8)
                entry['tagged']=sample
                path.rename(d/(name+'-stage.tsv'))
            else:entry['control'].append(sample)
    for name in ('code','prose'):
        entry=output[name]
        lines=(d/(name+'-stage.tsv')).read_text().splitlines()
        entry.update(summarize(lines))
        entry['wall_ratio']=round(entry['tagged']['wall_ms']/median(v['wall_ms'] for v in entry['control']),4)
    return output

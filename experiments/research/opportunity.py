"""Measure continuation value past proposal three on disjoint synthetic prompts."""
from q4bench import P,infer,json
from draft_calibration import validation,train,blocks
from statistics import median
from hashlib import sha256
from clock_report import analyze

def config():
    src=P/'build/opportunity/libllama-common.so.1'
    return dict(json.loads((P/'trials/cc2733dcd4a0/config.json').read_text()),
                ladder=sha256(src.read_bytes()).hexdigest(),process_clock=True,
                opportunity=sha256((P/'opportunity.py').read_bytes()+(P/'draft_calibration.py').read_bytes()).hexdigest())

def capture(port,d):
    ranks=d/'ranks.txt'
    clock=d/'process.tsv'
    arm=d/'explore'
    timings={4:[],8:[]}
    control=[]
    def request(text,width):
        start=clock.stat().st_size
        r=infer(port,text,256)
        samples=analyze([list(map(int,line.split())) for line in clock.read_bytes()[start:].splitlines()])
        if width in samples['by_width']:
            timings[width].append(samples['by_width'][width]['median_ms']['round'])
        return r
    for text in validation:control.append(request(text,4))
    counts={}
    matches=[]
    speeds=[]
    arm.touch()
    try:
        with (d/'extensions.ndjson').open('x') as f:
            for split,requests in [('train',train),('validation',validation)]:
                hist=[0]*8
                for i,text in enumerate(requests):
                    offset=ranks.stat().st_size
                    r=request(text,8)
                    with ranks.open() as data:
                        data.seek(offset)
                        rounds=list(blocks(data,r['ids']))
                    for _,a,opts in rounds:
                        if len(opts)!=7:raise ValueError('unexpected proposal length')
                        hist[a]+=1
                    if split=='validation':
                        matches.append(control[i]['ids']==r['ids'])
                        speeds.append(r['timings']['predicted_per_second']/control[i]['timings']['predicted_per_second'])
                    print(json.dumps(dict(split=split,rounds=rounds)),file=f,flush=True)
                counts[split]=hist
    finally:arm.unlink(missing_ok=True)
    return dict(histograms=counts,round_ms={w:median(v) for w,v in timings.items()},
                parity=matches,median_decode_ratio=median(speeds))

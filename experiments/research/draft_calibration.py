"""Independent synthetic calibration. No scored workload is used for fitting."""
from placement import calibration
from q4bench import infer,P
import hashlib,json
train=calibration+[
    'Write a short story about a weather balloon that lands on a farm. Use sensory details.',
    'Explain why tides occur, and what a spring tide means. Include a concrete example.',
    'Implement a Rust iterator over a binary tree with a stack. Include a test.',
    'Write a TypeScript function that deduplicates contacts by normalized phone number.',
    'Create a JSON list of five fictional trains with station names, departures and capacity.',
    'Describe how to repair a leaky garden hose with a coupling. Include a checklist.',
    'Compare glass and steel water bottles in a short essay using three clear arguments.',
    'Implement a tokenizer in Python for a calculator language with parentheses and decimals.']
validation=[
    'Explain why the sunset can look redder after a dust storm. Use a simple analogy.',
    'Write a bedtime story about two frogs learning to play the violin in a pond.',
    'Implement a thread safe counter in Rust and test it with four threads.',
    'Write a JS function to convert a nested array into a flat list without recursion.',
    'Describe the lifecycle of oak trees from acorn to mature canopy in four paragraphs.',
    'Write Python to run breadth first search in a maze and print a path.',
    'Generate JSON for five book loans with a member name, issue date and due date.',
    'Write a short guide to growing herbs indoors in winter, including watering.']

def digest():
    return hashlib.sha256((P/'draft_calibration.py').read_bytes()+json.dumps(train+validation).encode()).hexdigest()

def blocks(lines,ids):
    groups=[]
    for line in lines:
        a,b,c,*items=line.split()
        pos,seed,step=int(a),int(b),int(c)
        if step==1:groups.append((pos,seed,[]))
        if not groups or groups[-1][:2]!=(pos,seed) or step!=len(groups[-1][2])+1:
            raise ValueError('invalid draft trace')
        groups[-1][2].append([(int(t),float(p)) for t,p in (x.split(':') for x in items)])
    if len(groups)<2:raise ValueError('missing rounds')
    start=groups[0][0]
    for (p,seed,options),(q,correction,_) in zip(groups,groups[1:]):
        accepted=q-p-1
        if not 0<=accepted<=len(options) or ids[p-start]!=seed or ids[q-start]!=correction:
            raise ValueError('bad anchor')
        if [o[0][0] for o in options[:accepted]]!=ids[p-start+1:q-start]:
            raise ValueError('wrong accepted prefix')
        if accepted<len(options) and correction==options[accepted][0][0]:
            raise ValueError('correction matches rejected draft')
        yield (p-start,accepted,options)

def capture(port,d):
    path=d/'ranks.txt'
    counts={}
    with (d/'calibration.ndjson').open('x') as f:
        for split,requests in [('train',train),('validation',validation)]:
            n=0
            for request in requests:
                offset=path.stat().st_size
                r=infer(port,request,256)
                with path.open() as data:
                    data.seek(offset)
                    rounds=list(blocks(data,r['ids']))
                n+=sum(min(k+1,len(opts)) for _,k,opts in rounds)
                print(json.dumps(dict(split=split,ids=r['ids'],rounds=rounds)),file=f,flush=True)
            counts[split]=n
    return counts

"""Prioritize avoiding regressions across requests before optimizing typical throughput."""
from statistics import median
from fit_extension import features,expectation,json

def estimate(cost,rounds,cut):
    if not rounds or cost<=1:raise ValueError('invalid replay')
    selected=[accepted for predicted,accepted in rounds if predicted>cut]
    base=sum(1+min(3,accepted) for _,accepted in rounds)
    more=sum(max(0,a-3) for a in selected)
    return (1+more/base)/(1+(cost-1)*len(selected)/len(rounds))

def choose(curve):
    eligible=[cut for cut,row in curve.items() if row['min']>=.995]
    if not eligible:raise ValueError('no eligible threshold')
    return max(eligible,key=lambda cut:(curve[cut]['median'],curve[cut]['min']))

def select(d,model):
    times=json.loads((d/'result.json').read_text())['opportunity']['round_ms']
    cost=times['8']/times['4']
    samples=list(map(json.loads,(d/'extensions.ndjson').read_text().splitlines()))
    def curve(split):
        groups=[[(expectation(features(o),model['weights']),a) for _,a,o in r['rounds']]
                for r in samples if r['split']==split]
        out={}
        for tenth in range(10,27,2):
            rates=[estimate(cost,g,tenth/10) for g in groups]
            out[tenth/10]=dict(min=min(rates),median=median(rates),requests=len(rates),slower=sum(x<1 for x in rates))
        return out
    training=curve('train')
    cut=choose(training)
    return dict(training=training,cut=cut,validation=curve('validation')[cut])

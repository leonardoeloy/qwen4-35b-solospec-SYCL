"""Fit a peer mirror on independent synthetic routes. Never fit on the benchmark."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from itertools import groupby

calibration=[
    'Explain how a bicycle derailleur works to a curious teenager, including one analogy and a maintenance tip.',
    'Write a small C program to compute the first twenty Fibonacci numbers and print the even ones.',
    'Describe a desert sunrise in the style of a field journal, with some botanical details.',
    'Plan a three-day hike in the mountains with a friend. Give a table of distance, water and meals.',
    'Write a Python class representing a deck of playing cards, with methods for shuffle and draw.',
    'Build an example JSON array of five museum exhibits with a title, room number and year.',
    'Explain the difference between buoyancy and drag. Work through the example of a boat in a river.',
    'List ingredients and preparation steps for homemade focaccia, including proofing times.']

def blocks(path):
    lines=path.read_text().splitlines()
    for width,segment in groupby(lines,key=lambda l:int(l.split(' ',1)[0])):
        rows=list(segment)
        # Target has 40 layers, followed by one MTP layer. Prompt
        # segments may run in separate batches, so skip incomplete groups.
        if width>12 or len(rows)%(41*3):continue
        for i in range(0,len(rows),123):
            for layer in range(40):
                j=i+layer*3
                if rows[j]!=rows[j+1] or rows[j]!=rows[j+2]:raise ValueError('projection mismatch')
                route=list(map(int,rows[j].split()))[1:]
                if len(route)!=width*8 or not all(0<=e<256 for e in route):raise ValueError('invalid route')
                yield width,layer,set(route)

def fit(path):
    counts=[Counter() for _ in range(40)]
    samples=Counter()
    for width,layer,active in blocks(path):
        samples[width]+=1
        counts[layer].update(active)
    if samples[4]<800:raise ValueError('insufficient calibration')
    # Rank by unique appearances per verification round. Each expert
    # is read once in each projection regardless of its number of rows.
    return [sorted(range(256),key=lambda e:(-c[e],e)) for c in counts],dict(samples)

def report(path,order):
    rows=defaultdict(list)
    for width,layer,active in blocks(path):
        if width in (4,12):rows[width].append((layer,active))
    result={}
    for n,items in rows.items():
        values={}
        for size in (40,56,64,72,80):
            for strategy in ('rank','static'):
                sets=[set(o[:size]) if strategy=='rank' else set(range(256-size,256)) for o in order]
                fractions=[len(active & sets[l])/len(active) for l,active in items]
                values[strategy+str(size)]=dict(peer=round(mean(fractions),4),heavy=round(mean(max(f,1-f) for f in fractions),4))
        result[n]=values
    return result

def simulate(path,order,capacity=80,quota=50):
    samples=defaultdict(list)
    slots=[{e:i for i,e in enumerate(layer[:capacity])} for layer in order]
    for n,layer,active in blocks(path):
        eligible=sum(e in slots[layer] for e in active)
        remote=min(eligible,(len(active)*quota+50)//100)
        samples[n].append(max(remote,len(active)-remote)/len(active))
    return {n:round(mean(values),4) for n,values in samples.items()}

def balanced_order(order, groups, capacity=80):
    """Give extra credit for covering a block until half its experts can run remotely."""
    if len(groups)!=len(order) or not all(groups):
        raise ValueError('incomplete calibration')
    rankings=[]
    for base,rows in zip(order,groups):
        # Stable ties retain the original frequency order.
        remaining=base.copy()
        chosen=[]
        hits=[0]*len(rows)
        weights=Counter()
        for active in rows:
            weights.update({e:3+10*(len(active)>=2) for e in active})
        for _ in range(capacity):
            e=max(remaining,key=weights.__getitem__)
            remaining.remove(e)
            chosen.append(e)
            for j,active in enumerate(rows):
                if e in active:
                    hits[j]+=1
                    if hits[j]==len(active)//2:
                        weights.subtract({k:10 for k in active})
        rankings.append(chosen+remaining)
    return rankings

def balanced_fit(path):
    order,_=fit(path)
    groups=[[] for _ in order]
    for width,layer,active in blocks(path):
        if width==4:groups[layer].append(active)
    return balanced_order(order,groups)

"""Check all observed shapes on both GPUs, including partial final blocks."""
import re
from collections import defaultdict

def checks(trace,full=False):
    layers=defaultdict(list)
    for layer,op,width in re.findall(r'q4_q8tile verified blk\.(\d+)\.(attn_qkv_gate|attn_q)\.weight width=(\d+)',trace):
        n=int(width)
        layer=int(layer)
        if (op=='attn_q')!=(layer%4==3) or n not in (2,3,4,*range(8,17)):
            raise ValueError('wrong projection')
        layers[n].append(layer)
    heads=list(map(int,re.findall(r'q4_headtile verified output\.weight width=(\d+)',trace)))
    if len(set(heads))!=len(heads) or not (set(heads)<=set(layers)):
        raise ValueError('unaligned head coverage')
    if any(sorted(v)!=list(range(40)) for v in layers.values()):
        raise ValueError('incomplete scale tile coverage')
    if not ({4} if full else {3,4,8,12})<=set(heads):
        raise ValueError('missing width')
    return dict(heads=sorted(heads),layers=sorted(layers),checks=sum(map(len,layers.values()))+len(heads))

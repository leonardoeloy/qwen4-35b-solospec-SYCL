"""Estimate streaming demand. This models weight sizes, not observed device traffic."""
import json,subprocess,statistics,hashlib
from q4bench import P
from placement import blocks

def inventory():
    from layer_bank import engine,gguf
    parts=sorted((engine/'models/UD-Q6_K_XL').glob('*.gguf'))
    def read(paths):
        return {t.name:int(t.n_bytes) for path in paths for t in gguf.GGUFReader(path).tensors}
    target=read(parts)
    draft=read([P/'build/draft-head-q4.gguf'])
    assert len(parts)==2
    layers=[]
    def layer(weights,i):
        entries={name.split('.',2)[2]:size for name,size in weights.items() if name.startswith(f'blk.{i}.')}
        expert=sum(v for k,v in entries.items() if k.endswith('_exps.weight'))
        assert expert and expert%256==0
        return dict(dense=sum(entries.values())-expert,expert=expert//256,
                    split=sum(entries.get(k,0) for k in ('attn_qkv_gate.weight','attn_q.weight'))//2)
    for i in range(40):
        item=layer(target,i)
        assert item['expert']==3*210*4096 and item['split']>0
        layers.append(item)
    return dict(layers=layers,target_head=target['output.weight'],draft_head=draft['output.weight'],
                draft=layer(draft,40))

def run(d):
    inventory_path=P/'build/workload.json'
    info=json.loads(inventory_path.read_text())
    (d/'workload.json').write_bytes(inventory_path.read_bytes())
    data=subprocess.check_output([P/'build/read_probe'],text=True,timeout=60)
    rows=[list(map(int,line.split())) for line in data.splitlines()]
    assert len(rows)==30 and {(dev,r) for dev,r,_,_ in rows}=={(i,j) for i in range(2) for j in range(15)}
    (d/'stream.json').write_text(json.dumps(rows))
    speed=[statistics.median(size/ns for dev,r,size,ns in rows if dev==i) for i in range(2)]
    order=json.loads((P/'trials/3f13f8f57ba1/ranking.json').read_text())
    times=[]
    for n,i,experts in blocks(P/'trials/64624a2e5590/routes.txt'):
        if n!=4:continue
        if i==0:cost=0;used=0
        L=info['layers'][i]
        mirrored=min(len(experts.intersection(order[i][:80])),(len(experts)+1)//2)
        peer=L['split']+mirrored*L['expert']
        primary=L['dense']-L['split']+(len(experts)-mirrored)*L['expert']
        used+=peer+primary
        cost+=max(peer/speed[0],primary/speed[1])
        if i==39:times.append((used,cost))
    assert times
    draft=info['draft']
    target=statistics.mean(t[1] for t in times)/1e6
    head=info['target_head']/speed[0]/1e6
    mtp=3*(draft['dense']+8*draft['expert']+info['draft_head'])/speed[0]/1e6
    return dict(stream_GBs=[round(v,2) for v in speed],rounds=len(times),
                target_layer_MB=round(statistics.mean(t[0] for t in times)/1e6,1),
                layers_ms=round(target,3),head_ms=round(head,3),three_drafts_ms=round(mtp,3),
                modeled_ms=round(target+head+mtp,3))
if __name__=='__main__':
    print(json.dumps(inventory()))

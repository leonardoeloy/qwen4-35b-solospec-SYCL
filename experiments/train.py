import json, sys, pathlib
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,'../qwen4-35b-a3b/llama-indexer/gguf-py')
import gguf

torch.manual_seed(731)
stem=sys.argv[1] if len(sys.argv)>1 else 'train'
vocab=json.loads(open('results/'+stem+'.jsonl').readline())['vocab']
dtype=np.dtype([('target','i4'),('x','f4',2048),('base','f4',vocab)])
path=pathlib.Path('results/features.bin' if stem=='train' else 'results/'+stem+'.bin')
assert path.stat().st_size % dtype.itemsize == 0
data=np.fromfile(path,dtype)
device='xpu:0'
x,base,y=[torch.tensor(data[k].copy(),device=device) for k in ('x','base','target')]
rank=8
a=(torch.randn(rank,2048,device=device)/2048**0.5).requires_grad_()
b=torch.zeros(vocab,rank,device=device,requires_grad=True)
opt=torch.optim.AdamW([a,b],lr=.003)
for i in range(81):
    scores=base+(x@a.T)@b.T
    loss=F.cross_entropy(scores,y.long())
    if i%10==0:
        print(json.dumps(dict(step=i,rows=len(data),loss=loss.item(),
            hits=int((scores.argmax(1)==y).sum()))),flush=True)
    if i==80: break
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([a,b],1,error_if_nonfinite=True)
    opt.step()
w=gguf.GGUFWriter('results/'+stem+'.gguf','qwen4exp')
w.add_type('adapter')
w.add_string('adapter.type','lora')
w.add_float32('adapter.lora.alpha',float(rank))
for name,t in [('a',a),('b',b)]:
    w.add_tensor('output.weight.lora_'+name,t.detach().cpu().numpy())
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

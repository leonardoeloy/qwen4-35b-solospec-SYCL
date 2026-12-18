"""Extract a local expert bank in per-expert SYCL plane layout. Do not share weights."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
engine=P.parents[1]/'qwen4-35b-a3b'
sys.path.insert(0,str(engine/'llama-indexer/gguf-py'))
import gguf,numpy as np
def main():
    names=['blk.0.ffn_'+s+'_exps.weight' for s in ('gate','up','down')]
    tensors={}
    for f in sorted((engine/'models/UD-Q6_K_XL').glob('*.gguf')):
        reader=gguf.GGUFReader(f)
        for t in reader.tensors:
            if t.name in names:tensors[t.name]=t
        if len(tensors)==3:break
    tmp=P/'build/layer0.partial'
    with tmp.open('wb') as out:
        for name in names:
            t=tensors[name]
            print(name,t.shape,t.tensor_type,flush=True)
            assert t.tensor_type==gguf.GGMLQuantizationType.Q6_K
            x=t.data.view(np.uint8).reshape(256,4096,210)
            for expert in x:
                for begin,end in ((0,128),(128,192),(192,208),(208,210)):
                    out.write(expert[:,begin:end].tobytes())
    assert tmp.stat().st_size==630*1024**2
    tmp.replace(P/'build/layer0.bin')
if __name__=='__main__':main()

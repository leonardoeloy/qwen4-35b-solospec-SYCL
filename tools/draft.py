"""Build a private draft GGUF. Preserve all tensors except the draft output projection."""
import hashlib,sys,os
from pathlib import Path
P=Path(__file__).resolve().parent
engine=P.parent/'work'
sys.path.insert(0,str(engine/'llama/gguf-py'))
import gguf,numpy as np
Q=gguf.GGMLQuantizationType
src=Path(os.environ['MODELS']).resolve()/'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
dst=engine/'release/draft-head-q4.gguf'
tmp=dst.with_suffix('.partial')
assert not dst.exists()
r=gguf.GGUFReader(src)
head=next(t for t in r.tensors if t.name=='output.weight')
assert head.tensor_type==Q.Q8_0 and list(head.shape)==[2048,248320]
delta=head.n_bytes-head.n_elements//32*18
assert delta%r.alignment==0
with tmp.open('xb') as f:
    f.write(r.data[:r.data_offset])
    for t in sorted(r.tensors,key=lambda t:t.data_offset):
        expected=t.data_offset-(delta if t.data_offset>head.data_offset else 0)
        f.seek(expected)
        if t is head:
            for i in range(0,t.data.shape[0],1024):
                x=gguf.dequantize(t.data[i:i+1024],Q.Q8_0)
                f.write(gguf.quantize(x,Q.Q4_0))
            assert f.tell()==expected+t.n_bytes-delta
        else:f.write(t.data)
        dtype,offset=t.field.parts[-2:]
        if t is head:
            f.seek(dtype.ctypes.data-r.data.ctypes.data)
            f.write(np.array([Q.Q4_0],dtype=dtype.dtype))
        if t.data_offset>head.data_offset:
            f.seek(offset.ctypes.data-r.data.ctypes.data)
            f.write(np.array([expected-r.data_offset],dtype=offset.dtype))
s=gguf.GGUFReader(tmp)
assert len(s.tensors)==len(r.tensors)
for a,b in zip(r.tensors,s.tensors):
    assert a.name==b.name and np.array_equal(a.shape,b.shape)
    if a is head:assert b.tensor_type==Q.Q4_0 and b.n_bytes==a.n_bytes-delta
    else:assert a.tensor_type==b.tensor_type and hashlib.sha256(a.data).digest()==hashlib.sha256(b.data).digest()
os.rename(tmp,dst)
print('checked',len(s.tensors),'tensors, saved',delta,'bytes')

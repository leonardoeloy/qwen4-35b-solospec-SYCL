"""Refit Q4 scales and nibbles, then independently decode and validate each block."""
from pathlib import Path
import ctypes,hashlib,json,shutil,subprocess
import numpy as np
from layer_bank import gguf,engine
p=Path(__file__).resolve().parent
b=p/'build'
source=engine/'models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
original=b/'draft-head-q4.gguf'
dest=b/'draft-head-fit.gguf'
tmp=dest.with_suffix('.partial')
assert not dest.exists() and not tmp.exists()
subprocess.run(['gcc','-O3','-march=native','-fno-math-errno','-fopenmp','-shared','-fPIC',p/'fit_head.c','-o',b/'fit_head.so','-lm'],check=True)
fn=ctypes.CDLL(str(b/'fit_head.so')).fit_head
fn.argtypes=[ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p]
fn.restype=None
shutil.copyfile(original,tmp)
ref=gguf.GGUFReader(source)
trial=gguf.GGUFReader(tmp,'r+')
assert len(ref.tensors)==len(trial.tensors)==32
before=after=changed=blocks=0
for a,c in zip(ref.tensors,trial.tensors):
    assert a.name==c.name and np.array_equal(a.shape,c.shape)
    if a.name!='output.weight':
        assert a.tensor_type==c.tensor_type and hashlib.sha256(a.data).digest()==hashlib.sha256(c.data).digest()
        continue
    assert a.tensor_type.name=='Q8_0' and c.tensor_type.name=='Q4_0'
    for j in range(0,248320,1024):
        rows=slice(j,j+1024)
        v=np.ascontiguousarray(gguf.dequantize(a.data[rows],a.tensor_type),dtype=np.float32)
        raw=c.data[rows]
        assert raw.flags.c_contiguous and raw.nbytes==v.size//32*18
        def err():
            e=(gguf.dequantize(raw,c.tensor_type)-v).astype(np.float64)
            return (e*e).reshape(-1,32).sum(axis=1)
        old=err()
        fn(v.size//32,v.ctypes.data,raw.ctypes.data)
        new=err()
        assert np.all(new<=old+1e-12)
        before+=float(old.sum());after+=float(new.sum())
        blocks+=old.size;changed+=int((new<old).sum())
assert blocks==248320*64 and after<before
trial.data.flush()
with tmp.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
report=dict(sha256=digest,blocks=blocks,improved=changed,old_sse=before,new_sse=after,ratio=after/before,unchanged_tensors=31)
(b/'draft-head-fit.json').write_text(json.dumps(report,indent=2))
tmp.rename(dest)
print(report)

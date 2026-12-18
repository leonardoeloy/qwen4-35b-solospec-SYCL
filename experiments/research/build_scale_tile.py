from pathlib import Path
import shlex,subprocess,sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
compiler=shlex.split((cwd/obj/'link.txt').read_text())[0]
bins=tree/'build-indexer/bin'
# Reuse the tested half-scale transposition, this time on the split
# matrices. The local weight stride includes rows retained for fallback.
for kind,base in [('q8tile','q8short'),('headtile','headshort')]:
    out=p/'build'/kind
    s=(p/'build'/(base+'.cpp')).read_text()
    assert '#include "esimd.hpp"' in s
    s=s.replace('#include "esimd.hpp"','#include "q8scale.hpp"')
    s=s.replace('q4_split_esimd','q4_tile_esimd').replace('q4_head_esimd','q4_headtile_esimd')
    for width in [2,3]:
        s=s.replace(f'xmx_mul_mat_launch<T,{width},false>',f'xmx_mul_mat_launch_ks<T,{width},8,false>')
    for n,k in [(4,32),(8,32),(16,16)]:
        s=s.replace(f'<T,{n},{k},false>',f'<T,{n},8,false>')
    assert s.count(',8,false>')==5
    if kind=='q8tile':
        s=s.replace('const unsigned bit=n<4 ? 1u<<n : 1u;','const unsigned bit=1u<<n;')
    anchor='            GGML_ASSERT(!std::memcmp(ref.data(),test.data(),n*hi*4));'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+f'\n            std::fprintf(stderr,"q4_{kind} verified %s width=%ld\\n",w->name,n);')
    out.with_suffix('.cpp').write_text(s)
    subprocess.run([compiler,*flags,'-I',src,'-shared',out.with_suffix('.cpp'),'-L',bins,'-lggml-sycl','-lggml-base','-Wl,-rpath,'+str(bins),'-o',out.with_suffix('.tmp')],cwd=cwd,check=True)
    out.with_suffix('.tmp').replace(out.with_suffix('.so'))

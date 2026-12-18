"""Private four-position output loops for the audited paired and down projections."""
from pathlib import Path
import shlex,subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
out=p/'build/shortexpert'
out.mkdir(exist_ok=True)
s=(p/'build/post-blocksteps/pair.cpp').read_text()
assert s.count('c < NT * NW;')==2
s=s.replace('c < NT * NW;', 'c < LIMIT;')
for name in ('pair','dense'):
    anchor='typename A> struct q4_'+name+'_kernel'
    assert s.count(anchor)==1
    s=s.replace(anchor,'typename A, int LIMIT, bool LINEAR> struct q4_'+name+'_kernel')
s=s.replace('simd<int32_t,16> r1=block_load<int32_t,16>', 'simd<int32_t,LIMIT> r1=block_load<int32_t,LIMIT>')
anchor='if constexpr (A::L2D) {'
a=s.index(anchor,s.index('struct q4_pair_kernel'))
s=s[:a]+'''if constexpr (LINEAR) {
                static_assert(NT==1 && NW==16);
                b[0].template select<128,1>(0)=block_load<uint32_t,128>(bp+kb*256,element_aligned_tag{});
                b[0].template select<128,1>(128)=block_load<uint32_t,128>(bp+kb*256+128,element_aligned_tag{});
            } else '''+s[a:]
for name,fn in [('pair','q4_pair'),('dense','q4_dense_down')]:
    a=s.index('    using kernel=q4_'+name+'_kernel')
    b=s.index('\n}',a)
    body=s[a:b].replace('false,arch>','false,arch,decltype(limit)::value,decltype(linear)::value>')
    choose='''if(mode==2)launch(std::integral_constant<int,4>{},std::true_type{});
        else ''' if name=='pair' else ''
    s=s[:a]+'''    static const int mode=std::atoi(std::getenv("Q4_SHORT_EXPERT"));
    static bool marked=false;
    auto launch=[&](auto limit,auto linear){
'''+body+'''
    };
    if(nt<=32){
        if(!marked){
            std::fprintf(stderr,"q4_short_'''+name+''' mode=%d routes=%d\\n",mode,nt);
            marked=true;
        }
        '''+choose+'''launch(std::integral_constant<int,4>{},std::false_type{});
    }else launch(std::integral_constant<int,16>{},std::false_type{});'''+s[b:]
(out/'pair.cpp').write_text('#include <cstdio>\n#include <cstdlib>\n'+s)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'pair.cpp','-o',out/'pair.o'],cwd=cwd,check=True)
for name,path in [('ggml-sycl.cpp',p/'build/sharedround/ffn.o'),('fused-gemm-esimd.cpp',p/'build/promptdense/kernel.o')]:
    cmd[cmd.index(str(obj/(name+'.o')))]=path
cmd.insert(cmd.index(p/'build/sharedround/ffn.o'),out/'pair.o')
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

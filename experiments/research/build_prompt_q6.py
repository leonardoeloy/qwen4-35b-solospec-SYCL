"""Apply the short verifier's Q6 scale and unroll improvements to reordered prompt GEMMs."""
from pathlib import Path
import shlex,subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
out=p/'build/prompt-q6'

def specialize(code):
    q=code.index('struct grouped_gemm_esimd_a<block_q6_K')
    start=code.index('#pragma unroll',code.index('void load_sb',q))
    end=code.index('        simd<uint16_t, MR> dh',start)
    code=code[:start]+'''        bool transposed=false;
        if constexpr (std::is_same_v<Sl,slice<16,true>>) if (!s.aos && (s.bpr%2)==0 && s.bpr>=2) {
            transposed=true;
            const unsigned pitch=s.bpr*SC.size;
            auto ptr=reinterpret_cast<const uint32_t*>(s.x+size_t(s.nblocks)*SC.pre);
            simd<uint32_t,64> scales=load_2d<uint32_t,4,16,1,true,false>(
                ptr,pitch-1,s.M-1,pitch-1,4*ib,s.m0);
#pragma unroll
            for(int w=0;w<4;w++) sb.sc[w]=scales.template select<16,1>(16*w);
        }
        if(!transposed) {
'''+code[start:end]+'''        }
'''+code[end:]
    assert code.index('if(!transposed)')>code.index('transposed=true')
    old='        for (int kb = 0; kb < nstep; ++kb) {'
    assert code.count(old)==1
    code=code.replace(old,'''        constexpr int steps=std::is_same_v<block_q_t,block_q6_K> && A::L2D && KS==1 && !AOS ? 8 : 1;
        for (int base=0; base<nstep; base+=steps) {
#pragma unroll
            for(int i=0;i<steps;i++){
            const int kb=base+i;''').replace('        (void) split;', '        }\n        (void) split;')
    marker='    if (reordered) {\n        grouped_gemm_esimd_launch'
    assert code.count(marker)==1
    code=code.replace(marker,r'''    if constexpr(std::is_same_v<block_q_t,block_q6_K> && A::L2D && A::MR==16) {
        if(reordered && (K==512 || K==2048) && n_tiles>256){
            static int seen=0;
            int bit=K==512 ? 1 : 2;
            if(!(seen&bit)){
                seen|=bit;
                std::fprintf(stderr,"q4_prompt_q6 K=%d M=%d tiles=%lld\n",K,M,(long long)n_tiles);
            }
        }
    }
'''+marker)
    return '#include <cstdio>\n'+code

def build(dense=False):
    global out
    if dense:out=p/'build/promptdense'

    out.mkdir(exist_ok=True)
    file='fused-gemm-esimd.cpp'
    code=specialize((p/'build/reuse'/file).read_text())
    if dense:
        from dense_prompt import consumer
        code=consumer(code)
    (out/file).write_text(code)
    flags=[]
    for line in (cwd/obj/'flags.make').read_text().splitlines():
        if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
    cmd=shlex.split((cwd/obj/'link.txt').read_text())
    subprocess.run([cmd[0],*flags,'-I',src,'-c',out/file,'-o',out/'kernel.o'],cwd=cwd,check=True)
    if dense:return
    cmd[cmd.index(str(obj/(file+'.o')))]=out/'kernel.o'
    i=cmd.index(str(obj/'ggml-sycl.cpp.o'))
    cmd[i:i+1]=[p/'build/post-blocksteps/pair.o',p/'build/weightedpost/ffn.o']
    cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
    subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
    (out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')
if __name__=='__main__':
    import sys
    build('--dense' in sys.argv)

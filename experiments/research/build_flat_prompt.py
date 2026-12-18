"""Specialize private prompt Q6_K ESIMD output for eight expert routes."""
from pathlib import Path
import shlex,subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
out=p/'build/flatprompt'
out.mkdir(exist_ok=True)
s=(p/'build/promptdense/fused-gemm-esimd.cpp').read_text()
start=s.index('template <typename block_q_t, int KS, typename T, bool AOS, typename A> struct grouped_gemm_esimd_kernel')
end=s.index("// the weights' surfaces:",start)
k=s[start:end].replace('grouped_gemm_esimd_kernel','flat_prompt_kernel')
a=k.index('        simd_mask<BN>')
b=k.index('        // One k step',a)
k=k[:a]+'''        constexpr int C=NT*NW;
        const int32_t *mp=(const int32_t*)(dst_rows.map+tile.n0);
        simd_mask<C> valid=simd<int32_t,C>(0,1)<ncols;
        simd<uint32_t,C> off(0,sizeof(mmid_row_mapping));
        simd<int32_t,C> lane=gather<int32_t,C>(mp,off,valid);
        simd<int32_t,C> row=gather<int32_t,C>(mp+1,off,valid);
        simd<uint32_t,C> target=(row*8+lane)*M+m0;
''' +k[b:]
a=k.index('            const int n = tile.n0 + c;')
b=k.index('\n        }',a)
k=k[:a]+'''            block_store<float,MR>(dst+target[c],col,element_aligned_tag{});'''+k[b:]
k=k.replace('dst_rows.ne1==-8 ? tile.n0 : t * BN','tile.n0')
s=s[:end]+k+s[end:]
anchor='        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, 1, T, AOS, A>{'
assert s.count(anchor)==1
s=s.replace(anchor,'''        if constexpr (std::is_same_v<block_q_t,block_q6_K> && !AOS && A::NW==16 && A::L2D && std::is_same_v<T,sycl::half>){
            if(dst_rows.ne1==-8 && dst_rows.map && dst_rows.base==(char*)dst &&
               dst_rows.nb1==size_t(M)*4 && dst_rows.nb2==size_t(M)*32 &&
               (M==512||M==2048) && Npad<=4128){
                static bool marked[2][2]={};
                bool down=M==2048,large=Npad>2080;
                if(!marked[down][large]){
                    marked[down][large]=true;
                    std::fprintf(stderr,"q4_flat_prompt M=%d large=%d\\n",M,int(large));
                }
                stream->parallel_for(range,flat_prompt_kernel<block_q_t,1,T,AOS,A>{
                    src0_dd,expert_stride,tiles,packed,dst,M,Npad,K,dst_rows});
                return;
            }
        }
'''+anchor)
(out/'kernel.cpp').write_text('#include <cstdio>\n'+s)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'kernel.cpp','-o',out/'kernel.o'],cwd=cwd,check=True)
for name,path in [('ggml-sycl.cpp',p/'build/sharedround/ffn.o'),('fused-gemm-esimd.cpp',out/'kernel.o')]:
    cmd[cmd.index(str(obj/(name+'.o')))]=path
cmd.insert(cmd.index(p/'build/sharedround/ffn.o'),p/'build/shortexpert/pair.o')
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

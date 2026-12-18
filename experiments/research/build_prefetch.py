from pathlib import Path
import shlex, subprocess, sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
file='fused-gemm-esimd.cpp'
code=(p/'build/reuse'/file).read_text()
marker='            F::load(r, sb, sl, kb, j);'
assert code.count(marker)==1
lead=int(sys.argv[1])
assert lead in (1,2,4)
code=code.replace(marker,marker+'''
            // Issue one cache-line hint per output row before the next Q6 group.
            // QH is shared by both groups of four steps in a superblock.
            if constexpr (std::is_same_v<block_q_t,block_q6_K> && !AOS &&
                          A::L2D && MR==16 && KS==1) {
                constexpr int lead = PREFETCH_DISTANCE;
                if (((kb+lead)&3)==0 && kb+lead<nstep) {
                    const int next=(kb+lead)/4;
                    const auto hints=sycl::ext::oneapi::experimental::properties{cache_hint_L1<cache_hint::cached>,cache_hint_L2<cache_hint::cached>};
                    prefetch_2d<uint32_t, 16, MR>((const uint32_t *)sl.x,
                        K/2-1,M-1,K/2-1,next*16,m0,hints);
                    if ((next&1)==0) {
                        prefetch_2d<uint32_t, 16, MR>(
                            (const uint32_t *)(sl.x+(size_t)sl.nblocks*F::QH.pre),
                            K/4-1,M-1,K/4-1,(next/2)*16,m0,hints);
                    }
                }
            }
'''.replace('PREFETCH_DISTANCE',str(lead)))
out=p/'build'/f'pf{lead}'
out.mkdir(exist_ok=True)
(out/file).write_text(code)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/file,'-o',out/'kernel.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/(file+'.o')))]=out/'kernel.o'
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

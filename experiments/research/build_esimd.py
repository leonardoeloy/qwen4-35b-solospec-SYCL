"""Specialize the verified dense verifier's two private Q6 kernels only."""
from pathlib import Path
import argparse,shlex,subprocess

def specialize(code,mode):
    if mode=='jointql':
        code=specialize(code,'blocksteps')
        q=code.index('struct q4_special_a<block_q6_K')
        start=code.index('            sb.lo0 = s.template rows<8>',q)
        end=code.index('        }',start)
        assert 'sb.lo1 = s.template rows<8>' in code[start:end]
        return code[:start]+"""            // One 64-byte row read for the two low-nibble planes.
            simd<uint32_t, MR*16> both=s.template rows<16>(QL,ib,64*h);
            auto rows=both.template bit_cast_view<uint32_t,MR,16>();
            sb.lo0=rows.template select<MR,1,8,1>(0,0).read();
            sb.lo1=rows.template select<MR,1,8,1>(0,8).read();
"""+code[end:]
    if mode=='foldbias':
        code=specialize(code,'blocksteps')
        q=code.index('struct q4_special_a<block_q6_K')
        start=code.index('        simd<float, GROUPED_GEMM_RC> z',q)
        end=code.index('    }\n};',start)
        return code[:start]+"""        constexpr int R=GROUPED_GEMM_RC;
        simd<float,R> d0=r.d0.template select<R,1>(g*R);
        simd<float,R> d1=r.d1.template select<R,1>(g*R);
        return halves_dm(r.q.template select<R*8,1>(g*R*8),
                         d0,d0*32.0f,d1,d1*32.0f);
"""+code[end:]
    if mode=='four':
        from short_q6 import narrow
        return narrow(specialize(code,'blocksteps'))
    code=code.replace('grouped_gemm_esimd_a<','q4_special_a<').replace(
        'struct grouped_gemm_esimd_a ', 'struct q4_special_a ').replace(
        'struct grouped_gemm_esimd_a;', 'struct q4_special_a;')
    if mode in ('blockscale','blocksteps'):
        q=code.index('struct q4_special_a<block_q6_K')
        start=code.index('#pragma unroll',code.index('void load_sb',q))
        end=code.index('        simd<uint16_t, MR> dh',start)
        code=code[:start]+'''        // 16 rows of four scale words in the reordered Q6 plane.
        // Transpose once into four contiguous vectors of row scales.
        static_assert(MR==16);
        const unsigned pitch=s.bpr*SC.size;
        auto ptr=reinterpret_cast<const uint32_t*>(s.x+size_t(s.nblocks)*SC.pre);
        simd<uint32_t,64> scales=load_2d<uint32_t,4,16,1,true,false>(
            ptr,pitch-1,s.M-1,pitch-1,4*ib,s.m0);
#pragma unroll
        for(int w=0;w<4;w++)sb.sc[w]=scales.template select<16,1>(16*w);
'''+code[end:]
    if mode=='ahead':
        q=code.index('struct q4_special_a<block_q6_K')
        start=code.index('#pragma unroll',code.index('void load_sb',q))
        code=code[:start]+Path(__file__).with_name('q6_ahead.inc').read_text()+code[start:]
    if mode=='signed':
        q=code.index('struct q4_special_a<block_q6_K')
        start=code.index('        simd<float, GROUPED_GEMM_RC> z',q)
        end=code.index('    }\n};',start)
        code=code[:start]+Path(__file__).with_name('signed_q6.inc').read_text()+code[end:]
    if mode in ('steps','blocksteps'):
        old='''        for (int kb = 0; kb < nstep; ++kb) {
            const int j = kb % KPB;'''
        assert code.count(old)==2
        code=code.replace(old,'''        static_assert(KPB==8 && KS==1);
        for (int base = 0; base < nstep; base+=8) {
            auto step = [&](auto index) SYCL_ESIMD_FUNCTION {
            constexpr int j=decltype(index)::value;
            const int kb=base+j;''')
        old='        }\n        (void) split;'
        assert code.count(old)==2
        code=code.replace(old,'''            };
            grouped_gemm_esimd::static_for<0,8>::run(step);
        }
        (void) split;''')
    if mode in ('grf128','rows8','rows8wide'):
        # Keep XMX width, K order, packing and accumulation unchanged.
        # An 8-row slice is exactly one DPAS row group per thread.
        if mode!='rows8wide':
            assert code.count('grf_size<256>')==2
            code=code.replace('grf_size<256>', 'grf_size<128>')
        if mode!='grf128':
            for old,new,count in [('grouped_gemm_arch<16,16,true>','grouped_gemm_arch<16,8,true>',2),
                                  ('size_t(nt)*128,1','size_t(nt)*256,1',1),
                                  ('size_t(nt)*32*2,1','size_t(nt)*64*2,1',1)]:
                assert code.count(old)==count,old
                code=code.replace(old,new)
    return code

def build(mode,weightedpost=False):
    p=Path(__file__).resolve().parent
    tree=p.parents[1]/'qwen4-35b-a3b'
    sub=Path('ggml/src/ggml-sycl')
    cwd=tree/'build-indexer'/sub
    src=tree/'llama-indexer'/sub
    obj=Path('CMakeFiles/ggml-sycl.dir')
    out=p/'build'/('post-'+mode if weightedpost else mode)
    out.mkdir(exist_ok=True)
    (out/'pair.cpp').write_text(specialize((p/'build/dense/pair.cpp').read_text(),mode))
    flags=[]
    for line in (cwd/obj/'flags.make').read_text().splitlines():
        if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
    cmd=shlex.split((cwd/obj/'link.txt').read_text())
    subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'pair.cpp','-o',out/'pair.o'],cwd=cwd,check=True)
    cmd[cmd.index(str(obj/'ggml-sycl.cpp.o'))]=p/'build'/('weightedpost' if weightedpost else 'dense')/'ffn.o'
    cmd[cmd.index(str(obj/'fused-gemm-esimd.cpp.o'))]=p/'build/reuse/kernel.o'
    cmd.insert(cmd.index(p/'build'/('weightedpost' if weightedpost else 'dense')/'ffn.o'),out/'pair.o')
    if mode in ('foldbias','jointql'):
        assert weightedpost
        cmd[cmd.index(p/'build/weightedpost/ffn.o')]=p/('build/rollingconv/ffn.o' if mode=='jointql' else 'build/promptdense/ffn.o')
        cmd[cmd.index(p/'build/reuse/kernel.o')]=p/'build/promptdense/kernel.o'
    cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
    subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
    (out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('jointql','foldbias','four','ahead','blockscale','steps','blocksteps','signed','grf128','rows8','rows8wide'))
    ap.add_argument('--weightedpost',action='store_true')
    args=ap.parse_args()
    build(args.mode,args.weightedpost)

from pathlib import Path
import shlex,subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
file='fused-gemm-esimd.cpp'
s=(src/file).read_text()
start=s.index('struct grouped_gemm_esimd_kernel {')
end=s.index('static bool grouped_gemm_esimd_weights_ok',start)
body=s[start:end]
def change(a,b):
    global body
    assert body.count(a)==1,a
    body=body.replace(a,b)
change('            run(it);','''            // Each ESIMD work group has one thread. Check the actual
            // schedule tile, including partial tiles of a longer prompt.
            if constexpr (std::is_same_v<block_q_t, block_q6_K> && A::NW == 16 && A::L2D && KS == 1) {
                const auto tile = tiles[it.get_global_id(0) / (M / A::MR)];
                if (tile.n1 - tile.n0 <= A::NW) {
                    run<1>(it);
                    return;
                }
            }
            run<GGML_SYCL_GROUPED_GEMM_BN / A::NW>(it);''')
change('    ESIMD_INLINE void run(', '    template<int NT> ESIMD_INLINE void run(')
change('        constexpr int NT = BN / NW;', '        static_assert(NT * NW <= BN);')
change('for (int c = 0; c < BN; ++c)', 'for (int c = 0; c < NT * NW; ++c)')
import sys
rows=int(sys.argv[sys.argv.index('--rows')+1]) if '--rows' in sys.argv else 16
if rows not in (8,16,32) or (rows!=16 and not {'--reuse','--quad'}.intersection(sys.argv)):
    raise ValueError('Use --rows 8, 16 or 32 with --reuse or --quad')
if '--quad' in sys.argv:
    # The Q6 shape predicate requires K divisible by 256, so nstep
    # is a multiple of eight and every four-step group is complete.
    change('        for (int kb = 0; kb < nstep; ++kb) {','''        constexpr int steps = std::is_same_v<block_q_t, block_q6_K> && A::L2D && KS == 1 ? 4 : 1;
        for (int base = 0; base < nstep; base += steps) {
#pragma unroll
          for (int lane = 0; lane < steps; ++lane) {
            const int kb = base + lane;''')
    change('        (void) split;', '''        }
        (void) split;''')
if '--reuse' in sys.argv or '--quad' in sys.argv:
    # Q6 stores four 2-bit upper fields per byte. Each load also has
    # two lower nibbles per byte. Retain both planes for four steps.
    s=s[:start]+body+s[end:]
    start=s.index('struct grouped_gemm_esimd_a<block_q6_K, MR>')
    end=s.index('\n};',start)
    body=s[start:end]
    change('    struct sb_t {','''    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> hi, lo0, lo1;''')
    change('''        simd<uint32_t, MR * 8> ql = s.template rows<8>(QL, ib, 64 * h + 32 * (q & 1));
        simd<uint32_t, MR * 8> qh = s.template rows<8>(QH, ib, 32 * h);''','''        if (q == 0) {
            sb.hi = s.template rows<8>(QH, ib, 32 * h);
            sb.lo0 = s.template rows<8>(QL, ib, 64 * h);
            sb.lo1 = s.template rows<8>(QL, ib, 64 * h + 32);
        }
        auto qh = sb.hi;
        auto ql = (q & 1) ? sb.lo1 : sb.lo0;''')
    s=s.replace('return grouped_gemm_esimd_run<block_q_t, T, grouped_gemm_xe2>','using arch = std::conditional_t<std::is_same_v<block_q_t, block_q6_K>, grouped_gemm_arch<16,16,true>, grouped_gemm_xe2>;\n        return grouped_gemm_esimd_run<block_q_t, T, arch>')
    out=p/('build/quad' if '--quad' in sys.argv else 'build/reuse')
    if rows!=16:
        # Apply after splicing so the source offsets remain valid.
        out=out.with_name(out.name+str(rows))
else:
    out=p/'build/narrow'
out.mkdir(exist_ok=True,parents=True)
code=s[:start]+body+s[end:]
if rows!=16:
    marker='grouped_gemm_arch<16,16,true>'
    assert code.count(marker)==1
    code=code.replace(marker,f'grouped_gemm_arch<16,{rows},true>')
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

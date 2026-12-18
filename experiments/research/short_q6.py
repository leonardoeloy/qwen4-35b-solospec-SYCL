"""Specialize the two private projection kernels for up to four tokens."""
def narrow(code):
    start=code.index('template <typename block_q_t, int KS, typename T, bool AOS, typename A> struct q4_pair_kernel')
    end=code.index('// nt is the upper bound',start)
    kernels=code[start:end]
    assert kernels.count('c < NT * NW')==2
    # Top-eight routes are unique per token. Each expert owns at most
    # four slots in each kernel. Keep the DPAS input and K order intact.
    short=kernels.replace('q4_pair_kernel','q4_short_pair_kernel').replace(
        'q4_dense_kernel','q4_short_dense_kernel').replace('c < NT * NW','c < 4')
    short=short.replace('r1 = i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);','r1 = i1;')
    short=short.replace('simd<int32_t,16> r1=block_load<int32_t,16>', 'simd<int32_t,4> r1=block_load<int32_t,4>')
    wrappers=code[end:]
    for kind in ('pair','dense'):
        pos=wrappers.index('    q->parallel_for',wrappers.index('using kernel=q4_'+kind+'_kernel'))
        last=wrappers.index('});',pos)+3
        launch=wrappers[pos:last].replace('kernel{','small{')
        wrappers=wrappers[:pos]+f'''    if(nt<=32){{
        using small=q4_short_{kind}_kernel<block_q6_K,1,sycl::half,false,arch>;
        {launch}
        return;
    }}
'''+wrappers[pos:]
    return code[:end]+short+wrappers

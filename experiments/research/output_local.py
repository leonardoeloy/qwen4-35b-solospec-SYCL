"""Generate the single-GPU output projection from the checked Q8 hook."""
def localize(s,header,reduction):
    start=header.index('    if constexpr (KS > 1) {\n        slm_block_store<float, NC * NT>')
    end=header.index('\n}\n\n// KS_MAX',start)
    reduction=reduction.replace('K=2048, eight','K=4096, sixteen').replace('KS==8','KS==16')
    reduction=reduction.replace('(NC+7)/8','(NC+15)/16').replace('lid+8*b','lid+16*b').replace('j<8;','j<16;')
    assert 'KS==16' in reduction and 'j<16;' in reduction
    header=header[:start]+reduction+header[end:]
    s=s.replace('#include "esimd.hpp"','#include "q8localout.hpp"')
    s=s.replace('q4_output_esimd','q4_localout_esimd')
    s=s[:s.index('namespace q4_localout_esimd')]+s[s.index('void ggml_sycl_op_mul_mat_vec_q'):]
    s=s.replace('padded==4096 &&','padded==4096 && uintptr_t(out)%16==0 &&')
    prefix=s[:s.index('        static sycl::queue *peer')]
    tail=s[s.index('        static std::map<const char*,unsigned> checked;'):]
    body='''        static float *reference=nullptr;
        if(!reference){
            reference=sycl::aligned_alloc_device<float>(64,2048*12,*stream);
            GGML_ASSERT(reference);
        }
        constexpr int pitch=4096/32*sizeof(block_q8_1);
        using namespace q4_localout_esimd;
        using T=xmx_traits_q8_0<false>;
        if(n==4)xmx_mul_mat_launch_ks<T,4,16,false>(a,nullptr,q,out,4096,2048,n,pitch,2048,0,stream);
        else if(n==8)xmx_mul_mat_launch_ks<T,8,16,false>(a,nullptr,q,out,4096,2048,n,pitch,2048,0,stream);
        else xmx_mul_mat_launch_ks<T,16,16,false>(a,nullptr,q,out,4096,2048,n,pitch,2048,0,stream);
'''
    prefix=prefix[:prefix.index('    // Private')]+prefix[prefix.index('    if(ctx.device==1'):]
    return prefix+body+tail,header

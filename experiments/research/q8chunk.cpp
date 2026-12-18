#include "mmvq.hpp"
#include "common.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

// Dispatch two small XMX products in place of 9-16 independent matvecs.
// The host caller has already quantized the whole RHS to padded Q8_1.
void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
 ggml_tensor *y,const char *a,const float *b,const char *q,float *out,int64_t lo,int64_t hi,
 int64_t n,int64_t padded,const dpct::queue_ptr &stream){
    static auto orig=reinterpret_cast<decltype(&ggml_sycl_op_mul_mat_vec_q)>(
        dlsym(RTLD_NEXT,"_Z26ggml_sycl_op_mul_mat_vec_qR25ggml_backend_sycl_contextPK11ggml_tensorS3_PS1_PKcPKfS6_PfllllRKPN4sycl3_V15queueE"));
    GGML_ASSERT(orig);
    auto extra=static_cast<const ggml_tensor_extra_gpu*>(w->extra);
    if(w->type==GGML_TYPE_Q8_0 && n>8 && n<=16 && w->ne[0]<1024 && w->ne[0]%256==0 &&
       q && extra && extra->optimized_feature.reorder && padded%32==0){
        int64_t stride=padded/32*sizeof(block_q8_1);
        int64_t first=(n+1)/2;
        if((uintptr_t(q)%64)==0 && (first*stride)%64==0){
            static thread_local bool seen[17]={};
            if(!seen[n]){
                fprintf(stderr,"q4_short_xmx K=%ld N=%ld split=%ld\n",w->ne[0],n,first);
                seen[n]=true;
            }
            orig(ctx,w,x,y,a,b,q,out,lo,hi,first,padded,stream);
            // The Q8 path reads only the quantized right hand side.
            orig(ctx,w,x,y,a,b,q+first*stride,out+first*y->ne[0],lo,hi,n-first,padded,stream);
            return;
        }
    }
    orig(ctx,w,x,y,a,b,q,out,lo,hi,n,padded,stream);
}

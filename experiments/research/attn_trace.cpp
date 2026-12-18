#include <unistd.h>
#include "common.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <vector>
#include <cstdlib>

// Hash only logical row bytes. Strided Q views can contain unrelated gates.
static unsigned long long fingerprint(sycl::queue &q,const ggml_tensor *t){
    if(!t)return 0;
    const size_t row=ggml_row_size(t->type,t->ne[0]);
    GGML_ASSERT(t->nb[0]==ggml_type_size(t->type));
    std::vector<unsigned char> bytes(ggml_nbytes(t));
    q.memcpy(bytes.data(),t->data,bytes.size()).wait_and_throw();
    unsigned long long hash=14695981039346656037ull;
    for(int i=0;i<t->ne[3];++i)for(int j=0;j<t->ne[2];++j)for(int k=0;k<t->ne[1];++k){
        size_t offset=i*t->nb[3]+j*t->nb[2]+k*t->nb[1];
        GGML_ASSERT(offset+row<=bytes.size());
        for(size_t p=0;p<row;p++)hash=(hash^bytes[offset+p])*1099511628211ull;
    }
    return hash;
}
void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context &ctx,ggml_tensor *dst){
    static auto orig=reinterpret_cast<decltype(&ggml_sycl_flash_attn_ext)>(
        dlsym(RTLD_NEXT,"_Z24ggml_sycl_flash_attn_extR25ggml_backend_sycl_contextP11ggml_tensor"));
    GGML_ASSERT(orig);
    static thread_local int count=0;
    if(!getenv("Q4_ATTN_TRACE")||access(getenv("Q4_ATTN_TRACE"),F_OK)||++count>320){orig(ctx,dst);return;}
    auto &q=*ctx.stream();
    auto x=dst->src[0],m=dst->src[3];
    auto query=fingerprint(q,x),mask=fingerprint(q,m);
    orig(ctx,dst);
    auto output=fingerprint(q,dst);
    fprintf(stderr,"q4_attn %d %ld %ld %llx %llx %llx\n",ctx.device,x->ne[1],m?m->ne[0]:0,mask,query,output);
}

void ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context &ctx,ggml_tensor *dst,ggml_tensor *mul){
    static auto orig=reinterpret_cast<decltype(&ggml_sycl_op_rms_norm_fused)>(
        dlsym(RTLD_NEXT,"_Z27ggml_sycl_op_rms_norm_fusedR25ggml_backend_sycl_contextP11ggml_tensorS2_"));
    static thread_local int calls=0;
    if(ctx.device!=1||!getenv("Q4_ATTN_TRACE")||access(getenv("Q4_ATTN_TRACE"),F_OK)||++calls>100){
        orig(ctx,dst,mul);return;
    }
    auto &q=*ctx.stream();
    auto input=fingerprint(q,dst->src[0]);
    orig(ctx,dst,mul);
    auto output=fingerprint(q,mul);
    fprintf(stderr,"q4_norm %s %ld %ld %llx %llx\n",mul->name,mul->ne[0],mul->ne[1],input,output);
}

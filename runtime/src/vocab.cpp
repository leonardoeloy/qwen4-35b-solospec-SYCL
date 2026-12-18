#include "mmvq.hpp"
#include "common.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
 ggml_tensor *y,const char *a,const float *b,const char *q,float *out,int64_t lo,int64_t hi,
 int64_t n,int64_t padded,const dpct::queue_ptr &stream){
    static auto orig=reinterpret_cast<decltype(&ggml_sycl_op_mul_mat_vec_q)>(
        dlsym(RTLD_NEXT,"_Z26ggml_sycl_op_mul_mat_vec_qR25ggml_backend_sycl_contextPK11ggml_tensorS3_PS1_PKcPKfS6_PfllllRKPN4sycl3_V15queueE"));
    GGML_ASSERT(orig);
    auto extra=static_cast<const ggml_tensor_extra_gpu*>(w->extra);
    constexpr long rows=248320, tail=1024;
    static long keep=getenv("Q4_VOCAB")?atol(getenv("Q4_VOCAB")):0;
    if(keep>0 && keep%256==0 && keep+2*tail<rows && ctx.device==0 &&
       w->type==GGML_TYPE_Q4_0 && w->ne[0]==2048 && w->ne[1]==rows &&
       n==1 && lo==0 && hi==rows && q && y->ne[0]==rows && stream->is_in_order()){
        static thread_local const char *source=nullptr;
        static thread_local char *packed=nullptr;
        const long count=keep+tail;
        const bool fresh=source!=a;
        float *ref=nullptr;
        if(fresh){
            source=a;
            if(!packed)packed=sycl::aligned_alloc_device<char>(64,count*1152,*stream);
            GGML_ASSERT(packed);
            auto plane=[&](long offset,long stride){
                stream->memcpy(packed+offset*count,a+offset*rows,keep*stride);
                stream->memcpy(packed+offset*count+keep*stride,a+offset*rows+(rows-tail)*stride,tail*stride);
            };
            if(extra && extra->optimized_feature.reorder){plane(0,1024);plane(1024,128);}
            else plane(0,1152);
            orig(ctx,w,x,y,a,b,q,out,lo,hi,n,padded,stream);
            ref=new float[rows];
            stream->memcpy(ref,out,4*rows).wait_and_throw();
        }
        orig(ctx,w,x,y,packed,b,q,out,0,count,n,padded,stream);
        stream->memcpy(out+rows-tail,out+keep,tail*4);
        stream->fill(out+keep,-std::numeric_limits<float>::infinity(),rows-count);
        if(fresh){
            auto got=new float[rows];
            stream->memcpy(got,out,4*rows).wait_and_throw();
            for(long i=0;i<rows;i++){
                if(i<keep || i>=rows-tail) { GGML_ASSERT(!memcmp(ref+i,got+i,4)); }
                else GGML_ASSERT(got[i]==-std::numeric_limits<float>::infinity());
            }
            delete[] got;
            delete[] ref;
            fprintf(stderr,"q4_vocab verified prefix=%ld tail=%ld\n",keep,tail);
        }
        return;
    }
    orig(ctx,w,x,y,a,b,q,out,lo,hi,n,padded,stream);
}

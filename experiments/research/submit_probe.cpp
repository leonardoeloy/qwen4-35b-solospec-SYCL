#include "llama.h"
#include "llama-batch.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <dlfcn.h>
#include <immintrin.h>

// Private single-stream server only. Record host submission sensitivity,
// including any overlap with the GPU, without synchronizing device queues.
static thread_local int delay_us, hits;
static thread_local long long spent;
static long long now(clockid_t id=CLOCK_MONOTONIC){
    timespec t;
    clock_gettime(id,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
#define PROJECTION "_Z26ggml_sycl_op_mul_mat_vec_qR25ggml_backend_sycl_contextPK11ggml_tensorS3_PS1_PKcPKfS6_PfllllRKPN4sycl3_V15queueE"
struct ggml_backend_sycl_context;
namespace sycl { inline namespace _V1 { class queue; } }
#define ARGS ggml_backend_sycl_context &ctx,const ggml_tensor *w,const ggml_tensor *x,ggml_tensor *y,const char *a,const float *b,const char *q,float *out,int64_t lo,int64_t hi,int64_t n,int64_t padded,sycl::queue *const &stream
void ggml_sycl_op_mul_mat_vec_q(ARGS){
    static auto fn=reinterpret_cast<decltype(&ggml_sycl_op_mul_mat_vec_q)>(dlsym(RTLD_NEXT,PROJECTION));
    if(n==4 && w->type==GGML_TYPE_Q8_0 && w->ne[0]==2048 && lo==0 &&
       hi==w->ne[1] && (hi==8192 || hi==12288) && padded==2048){
        ++hits;
        if(delay_us){
            auto start=now(),end=start;
            do { _mm_pause(); end=now(); } while(end-start<delay_us*1000);
            spent+=end-start;
        }
    }
    fn(ctx,w,x,y,a,b,q,out,lo,hi,n,padded,stream);
}
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *b){
    static auto fn=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    static auto file=std::fopen(std::getenv("Q4_CPU_LOG"),"a");
    static const llama_context *first=ctx;
    const int n=b->tokens.size();
    hits=0;
    spent=0;
    delay_us=0;
    static const llama_context *target=nullptr;
    if(n==4 && ctx==target){
        if(auto f=std::fopen(std::getenv("Q4_DELAY"),"r")){
            int value=0;
            if(std::fscanf(f,"%d",&value)==1 && value>0 && value<=100) delay_us=value;
            std::fclose(f);
        }
    }
    auto start=now(),cpu=now(CLOCK_THREAD_CPUTIME_ID);
    int rc=fn(ctx,type,b);
    if(n==4 && hits==40)target=ctx;
    cpu=now(CLOCK_THREAD_CPUTIME_ID)-cpu;
    auto end=now();
    if(file){
        std::fprintf(file,"%d %d %lld %lld %d %lld %d %lld\n",ctx!=first,n,start,end,rc,cpu,hits,spent);
        std::fflush(file);
    }
    delay_us=0;
    return rc;
}

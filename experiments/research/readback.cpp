// Diagnostic only. Single server worker, one request at a time.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <dlfcn.h>
static void record(char kind,void *ptr,size_t size) {
    static auto out=fopen(getenv("Q4_READBACK"),"a");
    if(!out) abort();
    auto t=std::chrono::steady_clock::now().time_since_epoch();
    fprintf(out,"%c %p %zu %lld\n",kind,ptr,size,(long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
    fflush(out);
}
extern "C" void ggml_backend_tensor_get_async(ggml_backend_t b,const ggml_tensor*t,void*p,size_t off,size_t n){
    static auto orig=(decltype(&ggml_backend_tensor_get_async))dlsym(RTLD_NEXT,"ggml_backend_tensor_get_async");
    bool raw=t->type==GGML_TYPE_F32 && t->ne[0]==248320;
    if(raw)record('G',p,n);
    orig(b,t,p,off,n);
    if(raw)record('E',p,n);
}
extern "C" float *llama_get_logits_ith(llama_context*c,int32_t i){
    static auto orig=(decltype(&llama_get_logits_ith))dlsym(RTLD_NEXT,"llama_get_logits_ith");
    auto p=orig(c,i);
    if(p)record('R',p,0);
    return p;
}

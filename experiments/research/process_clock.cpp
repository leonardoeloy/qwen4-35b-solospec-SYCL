#include "llama.h"
#include "llama-batch.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

// Single-stream research server. No device barriers, token logging or PTI.
static long long stamp(){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *b){
    static auto fn=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    static auto *file=std::fopen(std::getenv("Q4_PROCESS_CLOCK"),"a");
    static const llama_context *first=ctx;
    const int n=b->tokens.size();
    auto start=stamp();
    int rc=fn(ctx,type,b);
    auto end=stamp();
    if(file){
        std::fprintf(file,"%d %d %lld %lld %d\n",ctx!=first,n,start,end,rc);
        std::fflush(file);
    }
    return rc;
}

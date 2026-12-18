#include "llama-batch.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
// Synthetic short requests only, one worker per process.
extern "C" int32_t llama_process(llama_context *c,llama_process_type type,llama_batch_ext *b){
    static auto orig=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    static auto target=c;
    static FILE *out=std::fopen(std::getenv("Q4_INPUT_TRACE"),"wx");
    if(!out||!orig)std::abort();
    if(c==target && b->tokens.size()>128){
        for(auto &t:b->tokens)std::fprintf(out,"%d ",int(t.id));
        std::fputc(10,out);
        std::fflush(out);
    }
    return orig(c,type,b);
}

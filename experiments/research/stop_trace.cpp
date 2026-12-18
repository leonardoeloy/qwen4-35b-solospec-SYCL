// Single-worker diagnostic. Only synthetic replay requests enable this probe.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
struct common_sampler;
llama_token common_sampler_sample(common_sampler *s,llama_context *c,int i,bool first){
    static auto orig=(decltype(&common_sampler_sample))dlsym(RTLD_NEXT,"_Z21common_sampler_sampleP14common_samplerP13llama_contextib");
    static FILE *out=std::fopen(std::getenv("Q4_STOP_TRACE"),"wx");
    static const auto target=c;
    if(!orig||!out)std::abort();
    auto token=orig(s,c,i,first);
    if(c==target){
        auto vocab=llama_model_get_vocab(llama_get_model(c));
        auto logits=llama_get_logits_ith(c,i);
        int n=llama_vocab_n_tokens(vocab);
        if(!logits||token<0||token>=n)std::abort();
        int other=token==0?1:0;
        for(int k=0;k<n;++k)if(k!=token&&logits[k]>logits[other])other=k;
        std::fprintf(out,"%d %d %d %.8g %.8g %d %d\n",i,token,other,logits[token],logits[other],
                     int(llama_vocab_is_eog(vocab,token)),int(llama_vocab_is_eog(vocab,other)));
        std::fflush(out);
    }
    return token;
}

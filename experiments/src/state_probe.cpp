#include "common.h"
#include "arg.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using Tokens = std::vector<llama_token>;
struct Engine {
    llama_context *ctx;
    int vocab;
    std::vector<float> decode(const Tokens &ids, int pos, bool all = false, int seq=0) {
        common_batch b(ctx);
        for (size_t i=0; i<ids.size(); ++i) b.add(ids[i], pos+i, seq, all || i+1==ids.size());
        if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b.get()) != 0) throw std::runtime_error("decode failed");
        auto *p=llama_get_logits_ith(ctx,-1);
        return {p,p+vocab};
    }
    std::vector<uint8_t> save() {
        std::vector<uint8_t> s(llama_state_get_size(ctx));
        if(llama_state_get_data(ctx,s.data(),s.size())!=s.size()) throw std::runtime_error("snapshot failed");
        return s;
    }
    void restore(const std::vector<uint8_t> &s) {
        if(llama_state_set_data(ctx,s.data(),s.size())!=s.size()) throw std::runtime_error("restore failed");
    }
    std::vector<float> fresh(const Tokens &ids) {
        llama_memory_clear(llama_get_memory(ctx),true);
        return decode(ids,0);
    }
};
static int argmax(const std::vector<float> &x) {return std::max_element(x.begin(),x.end())-x.begin();}
static double difference(const std::vector<float>&a,const std::vector<float>&b) {
    double d=0;
    for(size_t i=0;i<a.size();++i) {
        if(!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite logits");
        d=std::max(d,double(std::abs(a[i]-b[i])));
    }
    return d;
}
#include <iostream>
#include "check.h"
#include "draft.h"
int main(int argc,char **argv) try {
    common_params params;
    params.n_ctx=1024; params.n_batch=512; params.n_ubatch=512;
    params.warmup=false;
    if(getenv("ROWS") && strcmp(getenv("ROWS"),"/dev/null")) params.cb_eval=capture;
    if(!common_params_parse(argc,argv,params,LLAMA_EXAMPLE_COMMON)) return 2;
    if(getenv("FAST")){
        params.n_parallel=2;
        params.kv_unified=true;
        // Request the same bounded recurrent snapshots as MTP.
        params.speculative.types={COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        params.speculative.draft.n_max=3;
    }
    common_init(); llama_backend_init();
    auto init=common_init_from_params(params);
    if(!init || !init->context()) throw std::runtime_error("initialization failed");
    if(!init->lora().empty()) throw std::runtime_error("state probe requires unadapted target");
    auto *ctx=init->context();
    auto *vocab=llama_model_get_vocab(init->model());
    Engine e{ctx,llama_vocab_n_tokens(vocab)};
    if(auto path=getenv("ROWS")) { experiment(e,vocab,init->model(),path,params); return 0; }
    Tokens prefix=common_tokenize(ctx,params.prompt.empty()?"The capital of France is":params.prompt,true);
    if(prefix.size()+32>=llama_n_ctx(ctx)) throw std::runtime_error("prompt too long");
    auto logits=e.fresh(prefix);
    auto snapshot=e.save();
    Tokens reference;
    for(int i=0;i<9;++i) {
        int t=argmax(logits); reference.push_back(t);
        logits=e.decode({t},prefix.size()+i);
    }
    bool passed=true;
    for(int corrupt: {-1,1,3}) {
        e.restore(snapshot);
        Tokens draft(reference.begin(),reference.begin()+6);
        if(corrupt>=0) draft[corrupt]=(draft[corrupt]+1)%e.vocab;
        e.decode(draft,prefix.size(),true);
        size_t accepted=1;
        for(size_t i=1;i<draft.size();++i) {
            const float *row=llama_get_logits_ith(ctx,i-1);
            if(draft[i]!=std::max_element(row,row+e.vocab)-row) break;
            ++accepted;
        }
        // Restore before committing. Truncating KV alone is insufficient for hybrid models.
        e.restore(snapshot);
        Tokens committed(draft.begin(),draft.begin()+accepted);
        auto replay=e.decode(committed,prefix.size());
        Tokens full=prefix; full.insert(full.end(),committed.begin(),committed.end());
        e.fresh(prefix); auto fresh=e.decode(committed,prefix.size());
        double delta=difference(replay,fresh);
        size_t expected=corrupt<0?draft.size():size_t(corrupt);
        bool ok=accepted==expected && argmax(replay)==argmax(fresh) && delta<1e-5;
        passed &=ok;
        printf("{\"case\":\"rejection_%d\",\"accepted\":%zu,\"expected\":%zu,\"max_logit_delta\":%.9g,\"passed\":%s}\n",corrupt,accepted,expected,delta,ok?"true":"false");
        fflush(stdout);
    }
    // Draft-mask smoke test only: no trained adapter means these proposals are not SoloSpec.
    e.restore(snapshot);
    llama_set_causal_attn(ctx,false);
    e.decode(Tokens(reference.begin(),reference.begin()+4),prefix.size(),true);
    llama_set_causal_attn(ctx,true);
    e.restore(snapshot);
    auto after=e.decode({reference[0]},prefix.size());
    Tokens full=prefix; full.push_back(reference[0]);
    e.fresh(prefix); auto fresh=e.decode({reference[0]},prefix.size());
    double delta=difference(after,fresh);
    bool ok=argmax(after)==argmax(fresh) && delta<1e-5;
    passed &=ok;
    printf("{\"case\":\"draft_mask_rollback\",\"snapshot_bytes\":%zu,\"max_logit_delta\":%.9g,\"passed\":%s}\n",snapshot.size(),delta,ok?"true":"false");
    return passed?0:1;
} catch(const std::exception &ex) {fprintf(stderr,"FAIL: %s\n",ex.what());return 1;}

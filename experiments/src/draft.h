#include <fstream>
#include <chrono>
#include <cstring>
static std::vector<float> hidden;
static bool capture(ggml_tensor *t, bool ask, void *) {
    if (ask) return !strcmp(t->name,"result_norm");
    if (t->type!=GGML_TYPE_F32 || t->ne[0]!=2048 || !ggml_is_contiguous(t)) return false;
    hidden.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t,hidden.data(),0,ggml_nbytes(t));
    return true;
}

static void experiment(Engine &e,const llama_vocab *v,llama_model *model,const char *path,const common_params &params) {
    const auto mask=llama_vocab_fim_pad(v);
    if(mask<0) throw std::runtime_error("missing FIM pad");
    const char *file=getenv("DRAFT_LORA");
    llama_adapter_lora_ptr adapter(file?llama_adapter_lora_init(model,file):nullptr);
    if(file && !adapter) throw std::runtime_error("adapter load");
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    std::string line;
    bool fast=getenv("FAST"), train=strcmp(path,"/dev/null")!=0;

    int sample=0;
    while(std::getline(std::cin,line)) {
        if(line.empty()) continue;
        llama_context_ptr isolated;
        if(getenv("ISOLATE") && std::strcmp(getenv("ISOLATE"),"0")){
            isolated.reset(llama_init_from_model(model,common_context_params_to_llama(params)));
            if(!isolated) throw std::runtime_error("context init failed");
            e.ctx=isolated.get();
        }
        auto mem=llama_get_memory(e.ctx);
        Tokens prefix=common_tokenize(e.ctx,line,true);
        int limit=getenv("LIMIT")?std::stoi(getenv("LIMIT")):8;
        if(limit<1 || prefix.empty() || prefix.size()+limit+4>llama_n_ctx(e.ctx)) throw std::runtime_error("invalid prompt or budget");
        llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if(getenv("SEED")){
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(20));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(.95f,1));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_min_p(.05f,1));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_temp(1.f));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(std::stoul(getenv("SEED"))));
        } else llama_sampler_chain_add(sampler.get(),llama_sampler_init_greedy());
        auto pick=[&](int row){ return llama_sampler_sample(sampler.get(),e.ctx,row); };
        e.fresh(prefix);
        int pending=pick(-1);
        if(getenv("CHECK_MASK")) { check_visibility(e,prefix,pending,mask); return; }
        Tokens carry;
        int generated=0;
        auto start=std::chrono::steady_clock::now();
        for(int round=0;generated<limit && !llama_vocab_is_eog(v,pending);++round) {
            std::vector<uint8_t> snapshot;
            if(!fast && !getenv("AR_ONLY")) snapshot=e.save();
            int width=std::min(4,limit-generated);
            if(getenv("AR_ONLY")) {
                printf("{\"sample\":%d,\"ids\":[%d]}\n",sample,pending);
                e.decode({pending},prefix.size());
                prefix.push_back(pending); pending=pick(-1); ++generated; continue;
            }
            Tokens block(width,mask);
            block[0]=pending;
            for(int i=1;i<width && i<=int(carry.size());i++) block[i]=carry[i-1];
            carry.clear();
            float scale=1;
            auto *a=adapter.get();
            if(a) llama_set_adapters_lora(e.ctx,&a,1,&scale);
            llama_set_causal_attn(e.ctx,false);
            hidden.clear();
            if(fast) llama_memory_seq_cp(mem,0,1,0,-1);
            e.decode(block,prefix.size(),true,fast?1:0);
            if(train && hidden.size()!=size_t(width*2048)) throw std::runtime_error("draft hidden shape");
            auto features=hidden;
            std::vector<std::vector<float>> logits(width);
            for(int i=1;i<width;++i){
                auto *p=llama_get_logits_ith(e.ctx,i);
                logits[i].assign(p,p+e.vocab);
                logits[i][mask]=-1e9;
                block[i]=argmax(logits[i]);
            }
            llama_set_causal_attn(e.ctx,true);
            if(a) llama_set_adapters_lora(e.ctx,nullptr,0,nullptr);
            if(fast){
                if(!llama_memory_seq_rm(mem,1,0,-1)) throw std::runtime_error("discard draft");
            } else e.restore(snapshot);
            e.decode(block,prefix.size(),true);
            int keep=1;
            for(;keep<=width;++keep){
                pending=pick(keep-1);
                if(keep==width) break;
                if(train && !a){
                    out.write((char*)&pending,4);
                    out.write((char*)&features[2048*keep],2048*4);
                    out.write((char*)logits[keep].data(),e.vocab*4);
                }
                if(pending!=block[keep] || llama_vocab_is_eog(v,pending)) break;
            }
            if(getenv("CARRY")) for(int i=keep;i<width-1;++i){
                auto *p=llama_get_logits_ith(e.ctx,i);
                carry.push_back(std::max_element(p,p+e.vocab)-p);
            }
            block.resize(keep);
            if(keep<width){
                if(fast){
                    if(!llama_memory_seq_rm(mem,0,prefix.size()+keep,-1)) throw std::runtime_error("rollback failed");
                } else {
                    e.restore(snapshot);
                    e.decode(block,prefix.size());
                }
            }
            prefix.insert(prefix.end(),block.begin(),block.end());
            generated+=keep;
            printf("{\"sample\":%d,\"round\":%d,\"width\":%d,\"keep\":%d,\"vocab\":%d,\"ids\":[",sample,round,width,keep,e.vocab);
            for(int j=0;j<keep;j++) printf("%s%d",j?",":"",block[j]);
            puts("]}"); fflush(stdout);
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        fprintf(stderr,"DECODE %d %d %.4f\n",sample,generated,ms);
        ++sample;
    }
}

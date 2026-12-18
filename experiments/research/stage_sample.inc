#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
// Sample four layers per four-position verifier. Read tags in the next
// verifier, after ordinary model synchronization. No graph data is logged.
struct q4_stage_sample {
    struct record { int layer; std::vector<sycl::event> marks; };
    std::vector<record> done;
    bool active=false, armed=false;
    int layer=-1, turn=-1;
    void mark(ggml_backend_sycl_context &ctx){
        done.back().marks.push_back(sycl::ext::oneapi::experimental::submit_profiling_tag(*ctx.stream()));
    }
    void flush(){
        if(done.empty())return;
        auto file=std::fopen(std::getenv("Q4_STAGE_LOG"),"a");
        GGML_ASSERT(file);
        for(auto &rec:done){
            std::fprintf(file,"%d %d",turn,rec.layer);
            for(auto &e:rec.marks){
                auto t=e.get_profiling_info<sycl::info::event_profiling::command_end>();
                std::fprintf(file," %llu",(unsigned long long)t);
            }
            std::fprintf(file,"\n");
        }
        std::fclose(file);
        done.clear();
    }
    void step(ggml_backend_sycl_context &ctx,ggml_tensor *node){
        if(ctx.device!=1)return;
        if(node->op==GGML_OP_DSV4_HC_PRE){
            int l=-1;
            if(sscanf(node->name,"hc_mixed-%d",&l)!=1||l<0||l>=40)return;
            if(l==layer){
                if(active)mark(ctx);
                return;
            }
            layer=l;
            if(l==0){
                flush();
                auto f=std::fopen(std::getenv("Q4_STAGE_ARM"),"r");
                armed=f!=nullptr;
                if(f)std::fclose(f);
                if(armed&&node->ne[1]==4)++turn;
            }
            active=armed&&node->ne[1]==4&&l%10==turn%10;
            if(active){done.push_back({l,{}});mark(ctx);}
            return;
        }
        if(!active)return;
        if((node->op==GGML_OP_MUL_MAT_ID&&!std::strncmp(node->name,"ffn_moe_gate-",13))||
           (node->op==GGML_OP_MUL&&!std::strncmp(node->name,"ffn_moe_weighted-",17))||
           node->op==GGML_OP_GATED_DELTA_NET||
           (node->op==GGML_OP_MUL_MAT&&!std::strncmp(node->name,"linear_attn_out-",16))||
           (node->op==GGML_OP_UNARY&&!std::strncmp(node->name,"shared_expert_gate_sigmoid-",27)))
            mark(ctx);
    }
    void end(ggml_backend_sycl_context &ctx){
        if(active&&ctx.device==1){mark(ctx);active=false;}
    }
};

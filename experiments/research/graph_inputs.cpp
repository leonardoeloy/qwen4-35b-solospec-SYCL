// Synthetic diagnostics only. Record graph structure, never tensor contents or addresses.
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <atomic>
#include <unordered_map>
extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t backend,ggml_cgraph *g) {
    static auto fn=(decltype(&ggml_backend_sched_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_sched_graph_compute_async");
    static std::atomic<bool> done{false};
    const int n=ggml_graph_n_nodes(g);
    if(n>400 && !done.load()){
        int hits=0;
        for(int i=0;i<n;++i){
            auto *t=ggml_graph_node(g,i);
            if(t->op==GGML_OP_MUL_MAT && t->ne[1]==4 && t->src[1] && t->src[1]->ne[0]==2048) ++hits;
        }
        if(hits>=10 && !done.exchange(true)){
            auto *out=std::fopen(std::getenv("Q4_GRAPH_INPUTS"),"wx");
            if(!out)std::abort();
            std::unordered_map<ggml_tensor*,int> labels;
            auto label=[&](ggml_tensor *p){return p?labels.emplace(p,int(labels.size()+1)).first->second:0;};
            for(int i=0;i<n;++i){
                auto *t=ggml_graph_node(g,i);
                auto *w=t->src[0];
                std::fprintf(out,"%d %s %d %d %d %ld %ld %s %s\n",i,ggml_op_name(t->op),
                    label(t),label(w),label(t->src[1]),long(t->ne[0]),long(t->ne[1]),
                    w?ggml_type_name(w->type):"-",ggml_get_name(t)[0]?ggml_get_name(t):"-");
            }
            std::fclose(out);
        }
    }
    return fn(backend,g);
}

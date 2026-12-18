// Compare early logits after changing only the last input of a speculative block.
static void check_visibility(Engine &e, const Tokens &prefix, llama_token first, llama_token pad) {
    auto mem=llama_get_memory(e.ctx);
    for(int seq: {0,1}){
        auto trial=[&](int tail){
            e.fresh(prefix);
            if(seq) llama_memory_seq_cp(mem,0,1,0,-1);
            llama_set_causal_attn(e.ctx,!seq);
            e.decode({first,pad,pad,tail},prefix.size(),true,seq);
            auto row=llama_get_logits_ith(e.ctx,1);
            std::vector<float> result(row,row+e.vocab);
            llama_set_causal_attn(e.ctx,true);
            return result;
        };
        auto x=trial(pad);
        auto y=trial(first);
        double delta=difference(x,y);
        printf("{\"sequence\":%d,\"future_effect\":%.9g}\n",seq,delta);
        if(seq ? delta<1e-4 : delta>1e-5) throw std::runtime_error("block visibility");
    }
}

"""Private, single-slot experiment. Run only on uncached independent requests."""
def apply(patch):
    patch("    std::vector<int> streak;", """    std::vector<int> streak;
    std::vector<llama_token> deferred;
    int32_t deferred_pos = -1;
    bool in_generation = false;
    bool fuse = false;
    int64_t prev_finish = 0;""")
    patch("        streak[seq_id]=0;", """        streak[seq_id]=0;
        deferred.clear();
        in_generation=false;
        prev_finish=0;
        const char *flag=std::getenv("Q4_FUSE_FLAG");
        fuse=flag && access(flag,F_OK)==0;""")
    patch("        const int32_t n_tokens = batch_in.size();", """        const int32_t n_tokens = batch_in.size();
        const auto process_start=ggml_time_us();
        // A prompt prefill always goes through the original path. Limit
        // deferral to contiguous verifier batches with target state rows.
        const bool combine = fuse && in_generation && dev_rows && n_seq==1 &&
          n_tokens>1 && n_tokens<=params.n_max+1 &&
          std::all_of(batch_in.tokens.begin(),batch_in.tokens.end(),
            [](const common_batch::token & t){return t.output && t.id!=LLAMA_TOKEN_NULL && t.seq_id==0;});
        deferred.clear();
        if (combine) {
            deferred_pos=batch_in.tokens[0].pos[0];
            for(int k=0;k<n_tokens;++k) {
                GGML_ASSERT(batch_in.tokens[k].pos[0]==deferred_pos+k);
                deferred.push_back(batch_in.tokens[k].id);
            }
        }
        in_generation=false;""")
    patch("            for (int head = 0; head < n_mtp_layers; ++head) {","            for (int head = 0; !combine && head < n_mtp_layers; ++head) {")
    patch("        return true;\n    }\n\n    void draft(",r"""        if(prev_finish && std::getenv("Q4_PHASES")) {
            std::fprintf(stderr,"q4_phase %d %d %lld %lld\n",int(combine),n_tokens,(long long)(process_start-prev_finish),(long long)(ggml_time_us()-process_start));
        }
        prev_finish=0;
        return true;
    }

    void draft(""")
    patch("            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);\n            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });", """            in_generation=true;
            const int count=(int)deferred.size();
            if(count) {
                GGML_ASSERT(dp.pos0==deferred_pos+count);
                for(int k=0;k<count;++k) {
                    int j=batch.add(deferred[k],deferred_pos+k,seq_id,false);
                    GGML_ASSERT(batch.set_embd_state_row(j,k? k-1 : n_batch_tgt+seq_id));
                }
            }
            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if(count) {
                GGML_ASSERT(batch.set_embd_state_row(idx,count-1));
                deferred.clear();
            } else {
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
            }""")
    patch("            if (dp.result->size() < (size_t) params.n_min) {", """            prev_finish=ggml_time_us();
            if (dp.result->size() < (size_t) params.n_min) {""")
    patch("        streak[seq_id] = n_accepted", """        if(!deferred.empty()){
            GGML_ASSERT((size_t)n_accepted<deferred.size());
            deferred.resize(n_accepted+1);
        }
        streak[seq_id] = n_accepted""")

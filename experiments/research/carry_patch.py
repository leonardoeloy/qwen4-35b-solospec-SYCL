def apply(patch):
    patch("    std::vector<int> streak;", "    std::vector<int> streak;\n    int probe_mode=0;")
    patch("                            if(benefit>1){","                            if((probe_mode&1) && benefit>1){")
    anchor='        const size_t row_bytes = (size_t) n_embd * sizeof(float);\n\n        // if kv is shared'
    patch(anchor,r'''        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        for (int seq=0;seq<n_seq;++seq){
            int start=i_batch_beg[seq];
            if(start<0 || batch_in.tokens[start].pos[0]!=0)continue;
            probe_mode=0;
            auto file=std::fopen(std::getenv("Q4_PROBE_MODE"),"r");
            if(file){
                if(std::fscanf(file,"%d",&probe_mode)!=1)std::abort();
                std::fclose(file);
            }
            unsigned long long hash=0;
            for(size_t i=0;i<row_bytes;++i)hash=hash*131+((unsigned char*)pending_h[seq].data())[i];
            std::fprintf(stderr,"q4_carry mode=%d prior=%llu\n",probe_mode,hash);
            if(probe_mode&2)std::fill(pending_h[seq].begin(),pending_h[seq].end(),0.f);
        }

        // if kv is shared''')
    import rank_patch
    rank_patch.apply(patch)

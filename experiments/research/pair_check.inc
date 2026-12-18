        pack<false>(nt);
        const bool check=checked.insert(w[0]).second;
        if(check){
            q.memset(gate,0,nt*H*sizeof(float));
            q.memset(up,0,nt*H*sizeof(float));
        }
        q4_pair(w[0],w[1],stride,tiles,packed,gate,up,map,nt,&q);
        if(check){
            const int bytes=nt*H*sizeof(float);
            std::vector<float> ref(2*nt*H),got(2*nt*H);
            q.memcpy(got.data(),gate,bytes);
            q.memcpy(got.data()+nt*H,up,bytes);
            q.memset(gate,0,bytes);q.memset(up,0,bytes);
            gemm(w[0],H,D,gate);gemm(w[1],H,D,up);
            q.memcpy(ref.data(),gate,bytes);
            q.memcpy(ref.data()+nt*H,up,bytes).wait_and_throw();
            GGML_ASSERT(!std::memcmp(got.data(),ref.data(),2*bytes));
            std::fprintf(stderr,"q4_pair verified bank=%zu nt=%d\n",checked.size(),nt);
        }

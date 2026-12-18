        const size_t bytes=size_t(nt)*D*sizeof(float);
        if(check)q.memset(dst,0,bytes);
        pack<true,true>(nt);
        q4_dense_down(w[2],stride,tiles,packed,dst,map,nt,&q);
        if(check){
            std::vector<float> ref(nt*D),got(nt*D);
            q.memcpy(got.data(),dst,bytes);
            q.memset(dst,0,bytes);
            pack<true>(nt);gemm(w[2],D,H,dst);
            q.memcpy(ref.data(),dst,bytes).wait_and_throw();
            GGML_ASSERT(!std::memcmp(got.data(),ref.data(),bytes));
            std::fprintf(stderr,"q4_dense verified bank=%zu nt=%d\n",checked.size(),nt);
        }

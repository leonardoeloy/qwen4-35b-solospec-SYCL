    if(n>12){
        // Reuse the expert schedule across gate, up and down, and reuse
        // the converted gate input for up. Per-queue slots live through
        // the in-order down dispatch. This path is private and single-stream.
        if(n>512||x->ne[2]!=n||x->ne[3]!=1||y->ne[1]!=8||y->ne[2]!=n||y->ne[3]!=1)return false;
        auto q=ctx.stream();
        const int routes=n*8, nt=256+std::max(0,routes-256)/32, pitch=nt*32;
        auto &pool=ctx.pool();
        ggml_sycl_pool_alloc<mmid_row_mapping> map_mem(pool,routes);
        ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> tile_mem(pool,nt);
        ggml_sycl_pool_alloc<uint32_t> offsets(pool,257);
        ggml_sycl_pool_alloc<sycl::half> packed_mem(pool,D*pitch);
        ggml_sycl_pool_alloc<float> gu(pool,2*H*routes);
        auto map=map_mem.get(); auto tiles=tile_mem.get(); auto packed=packed_mem.get();
        float *gate=gu.get(),*up=gate+H*routes;
        if(!ggml_sycl_build_mmid_schedule((int*)id->data,id->nb[1],256,8,n,nt,map,tiles,offsets.get(),q))return false;
        auto input=(const float*)x->data;
        auto pack=[&](bool down){
            int kdim=down?H:D;
            q->parallel_for(sycl::range<2>(kdim/2,pitch),[=](sycl::id<2> ix){
                int col=ix[1],k=ix[0]*2;
                auto tile=tiles[col/32];
                int row=tile.n0+col%32;
                if(row>=tile.n1)return;
                auto m=map[row];
                int src=(down?8*m.i2+m.i1:m.i2)*kdim+k;
                int target=k*pitch+2*col;
#pragma unroll
                for(int j=0;j<2;j++){
                    if(down){
                        float z=gate[src+j];
                        packed[target+j]=sycl::half((z/(1.f+sycl::exp(-z)))*up[src+j]);
                    }else packed[target+j]=sycl::half(input[src+j]);
                }
            });
        };
        auto project=[&](int part,float *dst,int M,int K){
            ggml_sycl_grouped_gemm_rows layout{(char*)dst,map,8,size_t(M*4),size_t(8*M*4)};
            bool ok=ggml_sycl_grouped_gemm_esimd<block_q6_K,sycl::half,16>(
                w[part],stride,tiles,packed,dst,M,pitch,K,layout,true,nt,q);
            GGML_ASSERT(ok);
        };
        pack(false);
        project(0,gate,H,D);
        project(1,up,H,D);
        pack(true);
        static bool verified[2][40]={};
        int bucket=n>256;
        bool check=!verified[bucket][layer];
        const size_t elements=size_t(routes)*D;
        ggml_sycl_pool_alloc<float> tmp(pool,check?elements:1);
        auto dst=check?tmp.get():(float*)y->data;
        q->memset(dst,0,elements*sizeof(float));
        project(2,dst,D,H);
        if(check){
            for(int j=0;j<4;j++)GGML_ASSERT(ggml_sycl_compute_forward(ctx,v[j]));
            std::vector<float> got(elements),ref(elements);
            q->memcpy(got.data(),dst,elements*4);
            q->memcpy(ref.data(),y->data,elements*4).wait_and_throw();
            if(std::memcmp(got.data(),ref.data(),elements*4)){
                std::fprintf(stderr,"q4_prompt_mismatch layer=%d n=%d\n",layer,n);
                GGML_ABORT("prompt FFN mismatch");
            }
            verified[bucket][layer]=true;
            std::fprintf(stderr,"q4_prompt_pack layer=%d n=%d\n",layer,n);
        }
        return true;
    }

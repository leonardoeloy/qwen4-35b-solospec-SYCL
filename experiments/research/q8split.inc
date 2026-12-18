    // Private single-model, single-stream only. Keep the first half of the
    // packed rows on the primary and mirror the other half on the peer.
    if(ctx.device==1 && w->type==GGML_TYPE_Q8_0 && w->ne[0]==2048 &&
       (n==4||n==8||(n>8&&n<=16)) && lo==0 && hi==w->ne[1] && hi==y->ne[0] &&
       (hi==12288 || hi==8192) && w->ne[2]==1 && w->ne[3]==1 &&
       q && extra && extra->optimized_feature.reorder && padded==2048 &&
       uintptr_t(a)%64==0 && uintptr_t(q)%64==0 && ggml_sycl_xmx_enabled(ctx.device)){
        static sycl::queue *peer=nullptr;
        static char *packed=nullptr;
        static float *scratch=nullptr,*reference=nullptr;
        static std::map<const char*,char*> weights;
        constexpr int pitch=2048/32*sizeof(block_q8_1);
        static_assert(pitch%64==0);
        const int half=hi/2;
        if(!peer){
            for(auto d:stream->get_context().get_devices())if(d.is_gpu()&&d!=stream->get_device()){
                peer=new sycl::queue(stream->get_context(),d,sycl::property::queue::in_order{});break;
            }
            GGML_ASSERT(peer);
            packed=sycl::aligned_alloc_device<char>(64,pitch*16,*peer);
            scratch=sycl::aligned_alloc_device<float>(64,6144*16,*peer);
            reference=sycl::aligned_alloc_device<float>(64,12288*16,*stream);
            GGML_ASSERT(packed&&scratch&&reference);
        }
        auto &bank=weights[a];
        bool first=!bank;
        if(first){
            GGML_ASSERT(weights.size()<=40);
            const size_t quants=size_t(half)*2048, scales=quants/16;
            bank=sycl::aligned_alloc_device<char>(64,quants+scales,*peer);
            GGML_ASSERT(bank);
            stream->wait_and_throw();
            peer->memcpy(bank,a+quants,quants);
            peer->memcpy(bank+quants,a+2*quants+scales,scales).wait_and_throw();
        }
        using namespace q4_split_esimd;
        auto ready=stream->ext_oneapi_submit_barrier();
        peer->memcpy(packed,q,pitch*n,ready);
        auto launch=[&](auto tag,const char *weight,const char *input,float *dst,int ld,sycl::queue *queue){
            using T=decltype(tag);
            if(n==4)xmx_mul_mat_launch_ks<T,4,32,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==8)xmx_mul_mat_launch_ks<T,8,32,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else xmx_mul_mat_launch_ks<T,16,16,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
        };
        launch(xmx_traits_q8_0<false>{},bank,packed,scratch,half,peer);
        auto back=peer->ext_oneapi_memcpy2d(out+half,hi*4,scratch,half*4,half*4,n);
        launch(PrimaryRows{},a,q,out,hi,stream);
        stream->ext_oneapi_submit_barrier({back});
        if(first){
            // Verify every layer against the unmodified dispatch on first use.
            orig(ctx,w,x,y,a,b,q,reference,lo,hi,n,padded,stream);
            std::vector<float> ref(n*hi),test(n*hi);
            stream->memcpy(ref.data(),reference,n*hi*4);
            stream->memcpy(test.data(),out,n*hi*4).wait_and_throw();
            GGML_ASSERT(!std::memcmp(ref.data(),test.data(),n*hi*4));
            std::fprintf(stderr,"q4_q8split verified %s rows=%ld width=%ld\n",w->name,hi,n);
        }
        return;
    }

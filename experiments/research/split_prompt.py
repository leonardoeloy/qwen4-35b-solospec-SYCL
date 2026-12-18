"""Distribute dense prefill over the existing verifier's expert mirrors."""
def patch(header):
    begin=header.index('    if(n>12){')
    end=header.index('    static Engine *main=',begin)
    block=header[begin:end]
    header=header[:begin]+header[end:]
    pos=header.index('    const int nt=n*8;',begin)
    init=block.index('        if(!ggml_sycl_build_mmid_schedule')
    code=block[block.index('        auto pack='):block.index('        pack(false);')]
    code=code.replace('col>=active[256]', 'col>=int(active[256])')
    body=block[:init]+'''        static const int take=std::atoi(std::getenv("Q4_PREFILL_PEER"));
        GGML_ASSERT(take>0 && take<=count);
        // Scratch is shared across layers on each in-order queue. The return
        // barrier precedes the next layer's use of any of these buffers.
        constexpr int R=512*8;
        static int *local=main->alloc<int>(R*2);
        static int *remote=peer->alloc<int>(R);
        static auto peer_map=peer->alloc<mmid_row_mapping>(R);
        static auto peer_tiles=peer->alloc<ggml_sycl_grouped_gemm_tile>(256+R/32);
        static auto peer_active=peer->alloc<uint32_t>(257);
        static auto peer_pack=peer->alloc<sycl::half>(D*(R+32));
        static auto peer_gu=peer->alloc<float>(2*H*R);
        static auto peer_x=peer->alloc<float>(D*512);
        static auto peer_y=peer->alloc<float>(D*R);
        static bool enabled=false;
        if(!enabled){
            GGML_ASSERT(q->get_device().ext_oneapi_can_access_peer(peer->q.get_device()));
            q->get_device().ext_oneapi_enable_peer_access(peer->q.get_device());
            enabled=true;
        }
        const auto input=(const float*)x->data;
        const auto raw=(const char*)id->data;
        const auto step=id->nb[1];
        const auto rank=bank.rank;
        auto left=local;
        const int cap=take;
        static bool verified[2][40]={};
        int bucket=n>256;
        bool check=!verified[bucket][layer];
        const size_t elements=size_t(routes)*D;
        const auto overlaps=[&](const ggml_tensor *t){
            auto ya=uintptr_t(y->data),ta=uintptr_t(t->data);
            return ya<ta+ggml_nbytes(t) && ta<ya+elements*4;
        };
        bool temp=check||overlaps(id)||overlaps(x);
        ggml_sycl_pool_alloc<float> tmp(pool,temp?elements:1);
        auto dst=temp?tmp.get():(float*)y->data;
        auto mark=[&](const char *label){
            if(check && layer==0)std::fprintf(stderr,"q4_prefill_stage %s n=%d\\n",label,n);
        };
        static bool watched=false;
        if(!watched){watched=true;q4_prompt_watch();}
        mark("clear");
        q->memset(dst,0,elements*sizeof(float));
        auto ready=q->parallel_for(sycl::range<1>(routes),[=](sycl::id<1> ix){
            int i=ix[0],e=((const int*)(raw+(i/8)*step))[i%8];
            int r=unsigned(e)<256?rank[e]:256;
            left[i]=r>=cap && r<256?e:-1;
            left[R+i]=r<cap?r:-1;
        });
        auto pq=&peer->q;
        pq->memcpy(remote,local+R,routes*4,ready);
        mark("transfer");
        pq->memcpy(peer_x,input,n*D*4);
        mark("schedule");
        GGML_ASSERT(ggml_sycl_build_mmid_schedule(remote,32,256,8,n,nt,peer_map,peer_tiles,peer_active,pq));
        GGML_ASSERT(ggml_sycl_build_mmid_schedule(local,32,256,8,n,nt,map,tiles,active,q));
        auto run=[&](sycl::queue *q, char **w, uint32_t *active,mmid_row_mapping *map,
                     ggml_sycl_grouped_gemm_tile *tiles,sycl::half *packed,float *gate,float *up,
                     const float *input,bool other){
'''+code+'''            pack(false);
            mark(other?"peer":"primary");
            project(0,gate,H,D);
            mark(other?"peer_gate":"primary_gate");
            project(1,up,H,D);
            mark(other?"peer_up":"primary_up");
            pack(true);
            mark(other?"peer_swigu":"primary_swigu");
            project(2,other?peer_y:dst,D,H);
        };
        mark("run");
        run(q,w,active,map,tiles,packed,gate,up,input,false);
        run(pq,copy.weights,peer_active,peer_map,peer_tiles,peer_pack,peer_gu,peer_gu+routes*H,peer_x,true);
        mark("join");
        q->ext_oneapi_submit_barrier({pq->ext_oneapi_get_last_event().value()});
        auto from=peer_y;
        q->parallel_for(sycl::range<1>(elements),[=](sycl::id<1> idx){
            int j=idx[0];
            if(left[R+j/D]>=0)dst[j]=from[j];
        });
        if(temp&&!check)q->memcpy(y->data,dst,elements*4);
        if(check){
            mark("check");
            q4_prompt_returned.store(true);
            uint32_t sizes[2]={};
            q->memcpy(sizes,active+256,4).wait_and_throw();
            pq->memcpy(sizes+1,peer_active+256,4).wait_and_throw();
            GGML_ASSERT(sizes[0]+sizes[1]<=unsigned(routes));
            std::fprintf(stderr,"q4_prompt_routes layer=%d n=%d left=%u right=%u cap=%d\\n",layer,n,sizes[0],sizes[1],take);
'''+block[block.index('            for(int j=0;j<4;j++)GGML_ASSERT'):]
    from pathlib import Path
    return Path(__file__).with_name('prompt_watch.inc').read_text()+header[:pos]+body.replace('q4_dense_prompt layer','q4_split_prompt layer')+header[pos:]

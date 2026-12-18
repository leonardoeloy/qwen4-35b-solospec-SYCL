    // Each server loads a single immutable model. Copy selected experts
    // once and keep a complete local bank for unsupported graph shapes.
    static const int count=std::atoi(std::getenv("Q4_PEER"));
    static const int percent=std::atoi(std::getenv("Q4_SHARE"));
    GGML_ASSERT(count>0 && count<=80 && percent>=1 && percent<=100);
    struct Bank {
        Mirror mirror;
        unsigned char *rank=nullptr;
    };
    static Bank banks[40];
    auto &bank=banks[layer];
    auto &copy=bank.mirror;
    static Engine *peer=nullptr;
    if(!peer){
        for(auto d:q.get_context().get_devices())if(d!=q.get_device()&&d.is_gpu()){
            peer=new Engine(sycl::queue(q.get_context(),d,sycl::property::queue::in_order{}));break;
        }
        GGML_ASSERT(peer);
    }
    if(!copy.key){
        unsigned char list[256],rank[256]={};
        bool used[256]={};
        auto f=std::fopen(std::getenv("Q4_ORDER"),"rb");
        GGML_ASSERT(f && !std::fseek(f,layer*256,SEEK_SET));
        GGML_ASSERT(std::fread(list,1,256,f)==256);
        std::fclose(f);
        for(int i=0;i<256;i++){
            GGML_ASSERT(!used[list[i]]);
            used[list[i]]=true;
            rank[list[i]]=i;
        }
        bank.rank=main->alloc<unsigned char>(256);
        q.memcpy(bank.rank,rank,256).wait_and_throw();
        for(int j=0;j<3;j++){
            copy.weights[j]=peer->alloc<char>(stride*count);
            for(int k=0;k<count;k++)
                peer->q.memcpy(copy.weights[j]+stride*k,w[j]+stride*list[k],stride);
        }
        peer->q.wait_and_throw();
        copy.key=w[0];
        std::fprintf(stderr,"q4_ffn layer=%d peer=%d ranked=%d\n",layer,count,percent);
    }
    if(copy.key!=w[0])return false;
    const int nt=n*8;
    auto a=(float*)x->data;auto b=main->input;auto raw=(char*)id->data;
    auto nb=id->nb[1];auto ids=main->ids;auto dst=(float*)y->data;
    auto rank=bank.rank;
    auto remote=(int*)(b+n*D);
    auto received=(int*)(peer->input+n*D);
    const int limit=count,quota=percent;
    // Map both schedules together. Count each expert only once even when
    // several tokens use it. Keep all its rows on the same device.
    q.submit([&](sycl::handler &cgh){
        sycl::local_accessor<unsigned,1> bits(8,cgh);
        cgh.parallel_for(sycl::nd_range<1>(128,128),[=](sycl::nd_item<1> it){
            int j=it.get_local_linear_id();
            if(j<8)bits[j]=0;
            int e=j<nt?((int*)(raw+(j/8)*nb))[j%8]:-1;
            int r=(unsigned)e<256?rank[e]:256;
            it.barrier(sycl::access::fence_space::local_space);
            if(r<256){
                sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>(bits[r>>5]).fetch_or(1u<<(r&31));
            }
            it.barrier(sycl::access::fence_space::local_space);
            if(j>=nt)return;
            int total=0,before=0;
#pragma unroll
            for(int s=0;s<8;s++){
                unsigned word=bits[s];
                int cnt=sycl::popcount(word);
                total+=cnt;
                if(s<(r>>5))before+=cnt;
                else if(s==(r>>5))before+=sycl::popcount(word&((1u<<(r&31))-1));
            }
            bool off=r<limit && before<(total*quota+50)/100;
            ids[j]=off?-1:e;
            remote[j]=off?r:-1;
        });
    });
    auto ready=q.parallel_for(sycl::range<1>(n*D),[=](sycl::id<1> j){b[j]=sycl::half(a[j]);});
    peer->q.memcpy(peer->input,b,n*D*2+nt*4,ready);
    peer->run(nt,copy.weights,peer->output,received,count);
    auto buf=main->output;
    auto back=peer->q.memcpy(buf,peer->output,nt*D*4);
    main->run(nt,w,dst,ids,256);
    q.parallel_for(sycl::range<1>(nt*D),back,[=](sycl::id<1> index){
        int j=index[0];
        if(ids[j/D]<0)dst[j]=remote[j/D]>=0?buf[j]:0.f;
    });
    return true;
}

    // Each device sees at most 96 routes. One workgroup supplies the
    // whole schedule while the others transpose the shared input.
    int *slots;
    void pack_routes(int nt,int *route,int count){
        auto t=tiles; auto r=map; auto a=input; auto p=packed; auto dest=slots;
        constexpr int columns=16, wg=128;
        GGML_ASSERT(nt<=12*8);
        q.submit([&](sycl::handler &h){
            sycl::local_accessor<int,1> ids(wg,h);
            h.parallel_for(sycl::nd_range<1>(columns*(D/2)+wg,wg),[=](sycl::nd_item<1> it){
                const int idx=int(it.get_global_linear_id())-wg;
                if(idx>=0){
                    const int lane=idx%columns,row=idx/columns;
                    for(int j=0;j<2;j++)
                        p[2*idx+j]=lane<nt/8?a[lane*D+2*row+j]:sycl::half(0.f);
                    return;
                }
                const int i=it.get_local_linear_id();
                const int e=i<nt?route[i]:-1;
                const bool valid=e>=0&&e<count;
                ids[i]=valid?e:-1;
                if(i<nt){
                    for(int j=0;j<columns;j++)dest[i*columns+j]=-1;
                }
                it.barrier(sycl::access::fence_space::global_and_local);
                if(i>=nt)return;
                if(!valid){t[i]={0,0,0};return;}
                int start=0,size=0,prior=0,first=i;
                for(int j=0;j<nt;j++){
                    const int v=ids[j];
                    start+=unsigned(v)<unsigned(e);
                    size+=v==e;
                    if(j<i&&v==e){prior++;first=sycl::min(first,j);}
                }
                // Keep the tile at its first route index. Inactive tiles
                // skip before accessing any weights. Each lane is unique.
                if(i==first)t[i]={e,start,start+size};
                else t[i]={0,0,0};
                r[start+prior]={i%8,i/8};
                dest[first*columns+i/8]=i%8;
            });
        });
    }

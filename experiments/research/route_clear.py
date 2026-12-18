"""Clear unassigned decode outputs while packing the primary down projection."""
def patch(s):
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    replace('void pack(int nt){','void pack(int nt,float *clear=nullptr,const int *local=nullptr,const int *other=nullptr){')
    replace('            auto tile=t[pos[0]];int k=pos[1]*2;', '''            auto tile=t[pos[0]];int k=pos[1]*2;
            if constexpr(dense&&down){
                int slot=pos[0];
                // A tile may be inactive because another tile owns this
                // expert. Check both route IDs, never infer from tile size.
                if(clear && local[slot]<0 && other[slot]<0){
#pragma unroll
                    for(int v=0;v<8;v++)
                        clear[slot*D+pos[1]+v*(H/2)]=0.f;
                }
            }''')
    replace('const sycl::half *source=nullptr){','const sycl::half *source=nullptr,const int *other=nullptr){')
    replace('        pack<true,true>(nt);','''        static_assert(D==8*(H/2));
        pack<true,true>(nt,other?dst:nullptr,route,other);''')
    replace('''    main->run(nt,w,dst,ids,256);
    q.parallel_for(sycl::range<1>(nt*D),back,[=](sycl::id<1> index){
        int j=index[0];
        if(ids[j/D]<0 && remote[j/D]<0)dst[j]=0.f;
    });''','''    main->run(nt,w,dst,ids,256,nullptr,remote);
    q.ext_oneapi_submit_barrier({back});''')
    replace('        checked[layer]=true;', '''        std::fprintf(stderr,"q4_route_clear verified layer=%d n=%d\\n",layer,n);
        checked[layer]=true;''')
    return s
